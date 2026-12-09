// Wave 5A fused prefill HC4 helpers (`ERALLM_CUDA_WAVE5_HC_PREFILL=0|1`, default 0): env parser,
// SM80+ BF16 MMA capability probe core, launcher argument contracts, tile geometry, XOR-swizzled
// SMEM address maps and MMA fragment index maps shared by `wave5_hc_prefill.cu` and the CPU suite.
// The portable section compiles under plain C++17 so `tests/test_wave5a_hc_prefill_ref.h` tests the
// production helpers directly.
//
// Kernels (all BF16 `mma.sync.m16n8k16` with FP32 accumulation, SM80+ only, no scalar replay path):
//   1. `k_hc_write_and_rms_norm_bf16_2d`: `hc_write_bf16_2d` + next site's `hc_rms_norm_bf16_2d` in one
//      pass (same per-thread stride-256 element order and reduction tree -> 0-ULP identical outputs).
//   2. `k_hc_prefill_down_inj_mma<BM, IS_A8>`: `normed @ w_dn^T` (affine-8b g64 dequantized in registers,
//      or BF16 weights) + `/hc` + SiLU, plus the optional `normed @ w_inj^T` + `/hc` + `2 sigmoid` on the
//      SAME staged `normed` tiles (n_blk == 0 CTAs). Replaces dequant + 2 cuBLAS + 2 elementwise launches.
//   3. `k_hc_prefill_up_mix_mma<BM, IS_A8>`: `mix @ w_up^T` for the 4 streams of a 32-wide `d` slab, gate
//      `bf16(sigmoid(bf16(up)))` staged in reused SMEM, stream mean with `normed` -> `mixed_{bf16,f32}`.
//      Replaces dequant + cuBLAS + `hc_mix_mean_bf16_2d` and removes the `up_out_bf16` round trip.
// Numerics contract: finite normal-range BF16 operands. `mma.sync` BF16 flushes subnormal operands to
// zero and does not specify its FP32 accumulation order, so the MMA kernels match the cuBLAS path to
// FP32 accumulation-order rounding (observed <= 1 BF16 ULP on the seeded normal-range CPU fixtures;
// ill-conditioned cancellation can differ across accumulation orders), not bit-exactly.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define W5_HD __host__ __device__ __forceinline__ constexpr
#else
#define W5_HD inline constexpr
#endif

namespace q4w5 {

// ---- Geometry -------------------------------------------------------------------------------------
constexpr uint32_t kBK = 64u;  // K tile == affine-8b group size (one sc/bi pair per row per tile)
constexpr uint32_t kDownBN = 64u;        // down: output columns per CTA
constexpr uint32_t kDownThreads = 128u;  // down: 4 warps x 16 columns
constexpr uint32_t kUpBD = 32u;          // up: `d` columns per CTA (x 4 streams = 128 w_up rows)
constexpr uint32_t kUpHC = 4u;           // up: streams (template-fixed)
constexpr uint32_t kUpThreads = 256u;    // up: 8 warps = 2 row halves x 4 streams
constexpr uint32_t kMaxInjHc = 8u;       // fused w_inj uses one n8 MMA tile
constexpr uint32_t kWriteRmsMaxD =
    2048u;  // fused write+norm caches 8 elements / thread (256 threads)

// Down tile rows: BM = 32 for T > 512 (256 CTAs at T = 2048, hc_lr = 256), BM = 16 otherwise.
W5_HD uint32_t down_bm(uint32_t T) {
  return (T > 512u) ? 32u : 16u;
}
// Up tile rows: BM = 64 for affine-8b w_up (32 KiB of stages), BM = 32 for BF16 w_up (40 KiB of stages).
W5_HD uint32_t up_bm(bool is_a8) {
  return is_a8 ? 64u : 32u;
}
// Overflow-safe grid row count ceil(T / bm) for T >= 1 (avoids T + bm - 1 uint32 wrap at UINT32_MAX).
W5_HD uint32_t grid_rows(uint32_t T, uint32_t bm) {
  return 1u + (T - 1u) / bm;
}

// SMEM bytes of the 2-stage pipelines (the epilogue scratch reuses the same buffer).
W5_HD uint32_t down_stage_bytes(uint32_t bm, bool is_a8) {
  return bm * 128u + kDownBN * (is_a8 ? 64u : 128u) + kMaxInjHc * 128u;
}
W5_HD uint32_t up_stage_bytes(uint32_t bm, bool is_a8) {
  return bm * 128u + kUpHC * kUpBD * (is_a8 ? 64u : 128u);
}

// ---- XOR-swizzled SMEM maps -------------------------------------------------------------------------
// 128-byte rows (A tiles, BF16 B tiles, w_inj tile): 16B chunk `c16` (0..7) lands at `c16 ^ 4 * (row & 1)`.
// lds.128 fragment reads issue in 8-lane phases covering rows {g, g+1} x chunks {4p + q}: the row-parity
// flip puts the two rows in disjoint 64B halves -> 32 distinct banks. cp.async writers fill one whole
// row per 8 threads (a chunk permutation) -> conflict-free.
W5_HD uint32_t swz128(uint32_t row, uint32_t c16) {
  return c16 ^ ((row & 1u) << 2u);
}
W5_HD uint32_t off128(uint32_t row, uint32_t c16) {
  return row * 128u + (swz128(row, c16) << 4u);
}
// 64-byte rows (affine-8b u8 B tiles): 16B chunk `c16` (0..3) lands at `c16 ^ 2 * ((row >> 1) & 1)`.
// lds.64 reads issue in 16-lane phases covering rows {n..n+3} x 8B chunks {4p + q} -> 32 distinct banks.
W5_HD uint32_t swz64(uint32_t row, uint32_t c16) {
  return c16 ^ (((row >> 1u) & 1u) << 1u);
}
W5_HD uint32_t off64_c8(uint32_t row, uint32_t c8) {
  return row * 64u + (swz64(row, c8 >> 1u) << 4u) + ((c8 & 1u) << 3u);
}
// Up epilogue gate tile `Gs[HC][BM][16 words]` (one u32 = 2 BF16 gates): word `w` of row `r` lands at
// `w ^ 4 * ((r >> 1) & 3)`. Fragment writes (8 rows x 4 words) and row-pair reads (2 rows x 16 words)
// are both conflict-free.
W5_HD uint32_t gs_word(uint32_t s, uint32_t bm, uint32_t row, uint32_t w) {
  return (s * bm + row) * 16u + (w ^ (((row >> 1u) & 3u) << 2u));
}

// ---- Permuted-K MMA fragment maps ------------------------------------------------------------------
// One 32-wide K pair `p` (two m16n8k16 MMAs j = 0, 1) gives lane `q = lane & 3` the 8 contiguous K
// values [32p + 8q, 32p + 8q + 8): MMA j consumes [32p + 8q + 4j, +4). The same K-slot bijection is
// applied to A and B (slot 2q+i -> 8q+4j+i, slot 2q+8+i -> 8q+4j+2+i), so every MMA computes the exact
// set of products of its 16 K values; one lds.128 per A row / BF16 B row and one lds.64 per u8 B row.
W5_HD uint32_t frag_k(uint32_t p, uint32_t q, uint32_t j, uint32_t slot_hi, uint32_t i) {
  return 32u * p + 8u * q + 4u * j + 2u * slot_hi + i;
}
W5_HD uint32_t frag_chunk(uint32_t p, uint32_t q) {
  return 4u * p + q;
}  // 16B (A/BF16) or 8B (u8) chunk

// ---- Env parser ---------------------------------------------------------------------------------
// `ERALLM_CUDA_WAVE5_HC_PREFILL`: unset / "" / "0" -> OFF, "1" -> ON, anything else throws. Engine init
// parses it before `cudaSetDevice`.
inline bool parse_wave5_hc_prefill_env(const char* v) {
  if (v == nullptr || v[0] == '\0') return false;
  if (v[0] == '0' && v[1] == '\0') return false;
  if (v[0] == '1' && v[1] == '\0') return true;
  throw std::runtime_error(
      std::string("ERALLM_CUDA_WAVE5_HC_PREFILL must be unset, empty, \"0\" or \"1\" (got \"") + v +
      "\")");
}

// Model dims the Wave 5A kernels accept: hc == 4 (up template), D % 32 == 0, D <= 2048 (fused norm),
// hc_lr % 64 == 0, h_dim = 4 * D. Shared by engine init and all three launchers.
inline bool wave5_hc_d_ok(uint32_t D, uint32_t hc) {
  return hc == kUpHC && D > 0u && (D % kUpBD) == 0u && D <= kWriteRmsMaxD;
}
inline bool wave5_hc_dims_ok(uint32_t D, uint32_t hc, uint32_t hc_lr) {
  return wave5_hc_d_ok(D, hc) && hc_lr > 0u && (hc_lr % kBK) == 0u && (hc_lr % kDownBN) == 0u;
}

// ---- SM80+ BF16 MMA capability probe (portable core, CPU-tested with fake queries) -------------------
constexpr int kCudaErrorUnsupportedPtxVersion = 222;
constexpr int kCudaErrorInvalidValue = 1;
#if defined(__CUDACC__)
static_assert(kCudaErrorUnsupportedPtxVersion == static_cast<int>(cudaErrorUnsupportedPtxVersion),
              "cuda enum");
static_assert(kCudaErrorInvalidValue == static_cast<int>(cudaErrorInvalidValue), "cuda enum");
#endif
enum : int { kMmaUnknown = 0, kMmaSupported = 1, kMmaNoDevice = 2, kMmaNoImage = 3 };
constexpr const char* kMmaQueryFailed = "CUDA capability query failed";
constexpr int kProbeKernels = 6;  // down <16|32, a8|bf16> + up <64 a8, 32 bf16>

inline const char* mma_unsupported_reason(int code) {
  if (code == kMmaNoDevice) return "CUDA device compute capability < sm_80";
  if (code == kMmaNoImage) {
    return "Wave 5A HC BF16 MMA kernel PTX or SASS < sm_80 (sm_75 build or sm_75 PTX JIT compiles "
           "mma.sync out)";
  }
  return nullptr;
}

// Returns 0 iff every query succeeded; then `*out_supported` is the completed (per-device cached)
// verdict and `*out_reason` is nullptr iff supported. A failing query returns its raw error (any value,
// including 222) uncached, with `*out_supported = false` and a non-null reason. `major < 8` completes
// BEFORE any `get_vers` call; out-params are read only after their query returned 0.
template <typename GetMajorFn, typename GetVersFn>
inline int probe_mma_impl(int dev, std::atomic<int> (&cache)[64], int n_kernels,
                          GetMajorFn get_major, GetVersFn get_vers, bool* out_supported,
                          const char** out_reason) {
  *out_supported = false;
  *out_reason = kMmaQueryFailed;
  const bool cacheable = dev >= 0 && dev < 64;
  int code = cacheable ? cache[dev].load(std::memory_order_acquire) : kMmaUnknown;
  if (code == kMmaUnknown) {
    int major = 0;
    const int e_major = get_major(dev, &major);
    if (e_major != 0) return e_major;
    if (major < 8) {
      code = kMmaNoDevice;
    } else {
      bool image_ok = true;
      for (int kernel = 0; kernel < n_kernels; ++kernel) {
        int ptx = 0, bin = 0;
        const int e_vers = get_vers(kernel, &ptx, &bin);
        if (e_vers != 0) return e_vers;
        image_ok = image_ok && ptx >= 80 && bin >= 80;
      }
      code = image_ok ? kMmaSupported : kMmaNoImage;
    }
    if (cacheable) cache[dev].store(code, std::memory_order_release);
  }
  *out_supported = (code == kMmaSupported);
  *out_reason = mma_unsupported_reason(code);
  return 0;
}

// Query errors pass through unchanged (no log); a completed "unsupported" maps to 222 + a log reason.
inline int mma_require_verdict(int probe_err, bool supported, const char* reason,
                               const char** out_log_reason) {
  *out_log_reason = nullptr;
  if (probe_err != 0) return probe_err;
  if (supported) return 0;
  *out_log_reason = (reason != nullptr) ? reason : "SM80+ required";
  return kCudaErrorUnsupportedPtxVersion;
}

// ---- Launcher argument contracts (checked before any CUDA call) -----------------------------------
inline bool aligned_to(const void* p, uintptr_t a) {
  return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u;
}

// Non-owning view of one `HcLinearGpu` (`[R, K]`): affine-8b u8 `w` + BF16 `sc` / `bi` `[R, K / 64]`,
// or BF16 `w` (sc / bi ignored).
struct HcLinView {
  bool is_a8 = false;
  uint32_t R = 0u;
  uint32_t K = 0u;
  const void* w = nullptr;
  const uint16_t* sc = nullptr;
  const uint16_t* bi = nullptr;
};
template <typename HcLinearT>
inline HcLinView hc_lin_view(const HcLinearT& h) {
  HcLinView v;
  v.is_a8 = h.is_a8;
  v.R = h.R;
  v.K = h.K;
  v.w = h.is_a8 ? static_cast<const void*>(h.weight_u32.ptr())
                : static_cast<const void*>(h.weight_bf16.ptr());
  v.sc = h.is_a8 ? h.scales_bf16.ptr() : nullptr;
  v.bi = h.is_a8 ? h.biases_bf16.ptr() : nullptr;
  return v;
}

inline bool lin_ok(const HcLinView& w) {
  if (w.w == nullptr || !aligned_to(w.w, 16u) || w.R == 0u || w.K == 0u || (w.K % kBK) != 0u)
    return false;
  return !w.is_a8 ||
         (w.sc != nullptr && w.bi != nullptr && aligned_to(w.sc, 2u) && aligned_to(w.bi, 2u));
}

// write + norm: shared HC4 dims (`wave5_hc_d_ok`: hc == 4, D % 32 == 0, D <= 2048), grid T * hc <= 2^31 - 1,
// every pointer non-null and naturally aligned (BF16 2B, FP32 4B).
inline bool write_rms_args_ok(const void* h, const void* branch, const void* inj,
                              const void* w_norm, const void* normed, uint32_t T, uint32_t D,
                              uint32_t hc) {
  if (T == 0u || !wave5_hc_d_ok(D, hc)) return false;
  if (static_cast<uint64_t>(T) * hc > 0x7FFFFFFFull) return false;
  return h != nullptr && branch != nullptr && inj != nullptr && w_norm != nullptr &&
         normed != nullptr && aligned_to(h, 2u) && aligned_to(branch, 4u) && aligned_to(inj, 2u) &&
         aligned_to(w_norm, 4u) && aligned_to(normed, 2u);
}

// down + inj: `w_dn [hc_lr, 4 D]` passing `wave5_hc_dims_ok`, `normed [T, K]` 16B aligned (cp.async),
// `mix [T, R]` 4B aligned (BF16 pair stores). `w_inj [hc, K]` BF16 16B aligned and `inj [T, hc]` 2B
// aligned are both set or both null. Grid y = ceil(T / BM) <= 65535 (no uint32 wrap at UINT32_MAX).
inline bool down_args_ok(const HcLinView& w_dn, const void* normed, const void* w_inj,
                         const void* mix, const void* inj, uint32_t T, uint32_t hc) {
  if (T == 0u || !lin_ok(w_dn) || (w_dn.K % kUpHC) != 0u) return false;
  if (!wave5_hc_dims_ok(w_dn.K / kUpHC, hc, w_dn.R)) return false;
  if (normed == nullptr || mix == nullptr || !aligned_to(normed, 16u) || !aligned_to(mix, 4u))
    return false;
  if ((w_inj == nullptr) != (inj == nullptr)) return false;
  if (w_inj != nullptr && (!aligned_to(w_inj, 16u) || !aligned_to(inj, 2u))) return false;
  return grid_rows(T, down_bm(T)) <= 65535u;
}

// up + mix: `w_up [4 D, hc_lr]` passing `wave5_hc_dims_ok`, `mix [T, K]` 16B aligned (cp.async),
// `normed [T, 4 D]` 4B aligned, `mixed_bf16 [T, D]` 4B aligned, `mixed_f32 [T, D]` 8B aligned.
inline bool up_args_ok(const HcLinView& w_up, const void* mix, const void* normed,
                       const void* mixed_bf16, const void* mixed_f32, uint32_t T, uint32_t D,
                       uint32_t hc) {
  if (T == 0u || !lin_ok(w_up) || !wave5_hc_dims_ok(D, hc, w_up.K)) return false;
  if (static_cast<uint64_t>(w_up.R) != static_cast<uint64_t>(kUpHC) * D) return false;
  if (mix == nullptr || normed == nullptr || mixed_bf16 == nullptr || mixed_f32 == nullptr)
    return false;
  if (!aligned_to(mix, 16u) || !aligned_to(normed, 4u) || !aligned_to(mixed_bf16, 4u) ||
      !aligned_to(mixed_f32, 8u)) {
    return false;
  }
  return grid_rows(T, up_bm(w_up.is_a8)) <= 65535u;
}

}  // namespace q4w5

#if defined(__CUDACC__) || defined(ERALLM_HAS_CUDA)
#include <cuda_runtime.h>

namespace q4w5 {
// Completed per-device SM80+ verdict over the 6 MMA kernel images (query errors returned raw, uncached).
cudaError_t probe_wave5_hc_mma(bool* out_supported, const char** out_reason);
// Fail-fast: query errors pass through; "unsupported" -> cudaErrorUnsupportedPtxVersion + stderr line.
cudaError_t require_wave5_hc_mma(const char* caller);
// Fused `hc_write_bf16_2d` + next `hc_rms_norm_bf16_2d` (0-ULP identical to the separate launches).
cudaError_t launch_hc_write_and_rms_norm_bf16_2d(uint16_t* h_bf16, const float* branch_f32,
                                                 const uint16_t* inj_bf16, const float* w_norm,
                                                 uint16_t* normed_bf16, uint32_t T, uint32_t D,
                                                 uint32_t hc, float eps, cudaStream_t stream);
// `mix = silu(bf16(bf16(normed @ w_dn^T) / hc))` (+ `inj = 2 sigmoid(bf16(bf16(normed @ w_inj^T) / hc))`).
cudaError_t launch_hc_prefill_down_inj_mma(const HcLinView& w_dn, const uint16_t* normed_bf16,
                                           const uint16_t* w_inj_bf16, uint16_t* mix_bf16,
                                           uint16_t* inj_bf16, uint32_t T, uint32_t hc,
                                           cudaStream_t stream);
// `mixed[t, d] = bf16(sum_s bf16(bf16(sigmoid(bf16(mix @ w_up^T)[t, s D + d])) * normed[t, s D + d]) / hc)`.
cudaError_t launch_hc_prefill_up_mix_mma(const HcLinView& w_up, const uint16_t* mix_bf16,
                                         const uint16_t* normed_bf16, uint16_t* mixed_bf16,
                                         float* mixed_f32, uint32_t T, uint32_t D, uint32_t hc,
                                         cudaStream_t stream);
}  // namespace q4w5

#endif
