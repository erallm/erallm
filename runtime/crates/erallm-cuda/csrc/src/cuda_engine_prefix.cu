// Hybrid Prefix Cache Snapshot/Restore in Host RAM (GDN + Conv + PLE + QSA KV + Indexer + MTP KV).
// Zero GPU VRAM overhead: stores exact prefix states in host memory and restores via async DMA.
// clang-format off
#include "cuda_engine_spec.h"

#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>
// clang-format on

using erallm::chk_cuda;

struct ErallmCudaPrefixSnapshot {
  // Originating engine identity + geometry & layer-layout fingerprint for strict restore safety
  uint64_t origin_engine_id = 0u;
  uint32_t nl = 0u, h_dim = 0u;
  uint32_t gdn_nv = 0u, gdn_dk = 0u, gdn_dv = 0u, gdn_conv_dim = 0u, gdn_ck = 0u;
  uint32_t qsa_nkv = 0u, qsa_hd = 0u, idx_hd = 0u, idx_kpool = 4u;
  uint32_t ple_hist_len = 0u;
  bool has_mtp = false;
  std::vector<uint8_t> layer_is_linear;
  std::vector<uint8_t> layer_has_ple;

  int32_t pos = 0;
  int32_t mtp_kv_len = 0;
  bool mtp_has_last_h = false;
  uint32_t last_next_token = 0u;
  size_t total_bytes = 0u;

  std::vector<std::vector<float>> gdn_states;
  std::vector<std::vector<float>> gdn_conv_states;
  std::vector<std::vector<uint16_t>> qsa_k;
  std::vector<std::vector<uint16_t>> qsa_v;
  std::vector<std::vector<float>> idx_k_raw;
  std::vector<std::vector<float>> idx_k_pool;
  std::vector<float> ple_conv_state;
  std::vector<float> h_buf;

  // Optional MTP state
  std::vector<float> mtp_last_h;
  std::vector<uint16_t> mtp_k;
  std::vector<uint16_t> mtp_v;
  std::vector<float> mtp_idx_k_raw;
  std::vector<float> mtp_idx_k_pool;
};

namespace {

std::unique_ptr<ErallmCudaPrefixSnapshot> allocate_prefix_snapshot_host(const ErallmCudaEngine* eng,
                                                                        uint32_t last_next_token) {
  const uint32_t n_pos = static_cast<uint32_t>(eng->pos);
  const uint32_t n_pools = n_pos / eng->idx_kpool;
  auto snap = std::make_unique<ErallmCudaPrefixSnapshot>();
  snap->origin_engine_id = eng->engine_instance_id;
  snap->nl = eng->nl;
  snap->h_dim = eng->h_dim;
  snap->gdn_nv = eng->gdn_nv;
  snap->gdn_dk = eng->gdn_dk;
  snap->gdn_dv = eng->gdn_dv;
  snap->gdn_conv_dim = eng->gdn_conv_dim;
  snap->gdn_ck = eng->gdn_ck;
  snap->qsa_nkv = eng->qsa_nkv;
  snap->qsa_hd = eng->qsa_hd;
  snap->idx_hd = eng->idx_hd;
  snap->idx_kpool = eng->idx_kpool;
  snap->ple_hist_len = eng->ple_hist_len;
  snap->pos = eng->pos;
  snap->last_next_token = last_next_token;
  snap->layer_is_linear.resize(eng->nl);
  snap->layer_has_ple.resize(eng->nl);
  for (uint32_t l_idx = 0u; l_idx < eng->nl; ++l_idx) {
    snap->layer_is_linear[l_idx] = eng->layers[l_idx].is_linear ? 1u : 0u;
    snap->layer_has_ple[l_idx] = eng->layers[l_idx].has_ple ? 1u : 0u;
  }
  snap->gdn_states.resize(eng->nl);
  snap->gdn_conv_states.resize(eng->nl);
  snap->qsa_k.resize(eng->nl);
  snap->qsa_v.resize(eng->nl);
  snap->idx_k_raw.resize(eng->nl);
  snap->idx_k_pool.resize(eng->nl);
  for (uint32_t l_idx = 0u; l_idx < eng->nl; ++l_idx) {
    if (eng->layers[l_idx].is_linear) {
      snap->gdn_states[l_idx].resize(eng->gdn_states[l_idx].count());
      snap->gdn_conv_states[l_idx].resize(eng->gdn_conv_states[l_idx].count());
    } else {
      const size_t kv_elems = static_cast<size_t>(n_pos) * eng->qsa_nkv * eng->qsa_hd;
      const size_t ir_elems = static_cast<size_t>(n_pos) * eng->idx_hd;
      const size_t ip_elems = static_cast<size_t>(n_pools) * eng->idx_hd;
      snap->qsa_k[l_idx].resize(kv_elems);
      snap->qsa_v[l_idx].resize(kv_elems);
      snap->idx_k_raw[l_idx].resize(ir_elems);
      snap->idx_k_pool[l_idx].resize(ip_elems);
    }
  }
  snap->ple_conv_state.resize(eng->ple_conv_state.count());
  snap->h_buf.resize(eng->h_dim);
  if (eng->spec && eng->spec->mtp.loaded) {
    const auto& sp = *eng->spec;
    snap->has_mtp = true;
    snap->mtp_kv_len = sp.mtp_kv_len;
    snap->mtp_has_last_h = sp.mtp_has_last_h;
    if (sp.mtp_has_last_h) {
      snap->mtp_last_h.resize(eng->h_dim);
    }
    if (sp.mtp_kv_len > 0) {
      const uint32_t mk = static_cast<uint32_t>(sp.mtp_kv_len);
      const uint32_t mp = mk / eng->idx_kpool;
      const size_t kv_elems = static_cast<size_t>(mk) * eng->qsa_nkv * eng->qsa_hd;
      const size_t ir_elems = static_cast<size_t>(mk) * eng->idx_hd;
      const size_t ip_elems = static_cast<size_t>(mp) * eng->idx_hd;
      snap->mtp_k.resize(kv_elems);
      snap->mtp_v.resize(kv_elems);
      snap->mtp_idx_k_raw.resize(ir_elems);
      snap->mtp_idx_k_pool.resize(ip_elems);
    }
  }
  return snap;
}

size_t copy_prefix_snapshot_d2h(ErallmCudaEngine* eng, ErallmCudaPrefixSnapshot* snap) {
  size_t bytes = 0u;
  for (uint32_t l_idx = 0u; l_idx < eng->nl; ++l_idx) {
    if (eng->layers[l_idx].is_linear) {
      const size_t sb = snap->gdn_states[l_idx].size() * sizeof(float);
      const size_t cb = snap->gdn_conv_states[l_idx].size() * sizeof(float);
      chk_cuda(cudaMemcpyAsync(snap->gdn_states[l_idx].data(), eng->gdn_states[l_idx].ptr(), sb,
                               cudaMemcpyDeviceToHost, eng->compute_stream),
               "snap_gdn");
      chk_cuda(
          cudaMemcpyAsync(snap->gdn_conv_states[l_idx].data(), eng->gdn_conv_states[l_idx].ptr(),
                          cb, cudaMemcpyDeviceToHost, eng->compute_stream),
          "snap_conv");
      bytes += sb + cb;
    } else {
      const size_t kv_elems = snap->qsa_k[l_idx].size();
      const size_t ir_elems = snap->idx_k_raw[l_idx].size();
      const size_t ip_elems = snap->idx_k_pool[l_idx].size();
      chk_cuda(
          cudaMemcpyAsync(snap->qsa_k[l_idx].data(), eng->qsa_k_caches[l_idx].ptr(),
                          kv_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, eng->compute_stream),
          "snap_k");
      chk_cuda(
          cudaMemcpyAsync(snap->qsa_v[l_idx].data(), eng->qsa_v_caches[l_idx].ptr(),
                          kv_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, eng->compute_stream),
          "snap_v");
      chk_cuda(
          cudaMemcpyAsync(snap->idx_k_raw[l_idx].data(), eng->idx_k_raw_caches[l_idx].ptr(),
                          ir_elems * sizeof(float), cudaMemcpyDeviceToHost, eng->compute_stream),
          "snap_ir");
      if (ip_elems > 0u) {
        chk_cuda(
            cudaMemcpyAsync(snap->idx_k_pool[l_idx].data(), eng->idx_k_pool_caches[l_idx].ptr(),
                            ip_elems * sizeof(float), cudaMemcpyDeviceToHost, eng->compute_stream),
            "snap_ip");
      }
      bytes += kv_elems * 4u + (ir_elems + ip_elems) * sizeof(float);
    }
  }
  const size_t pb = snap->ple_conv_state.size() * sizeof(float);
  chk_cuda(cudaMemcpyAsync(snap->ple_conv_state.data(), eng->ple_conv_state.ptr(), pb,
                           cudaMemcpyDeviceToHost, eng->compute_stream),
           "snap_ple");
  const size_t hb = static_cast<size_t>(eng->h_dim) * sizeof(float);
  chk_cuda(cudaMemcpyAsync(snap->h_buf.data(), eng->h_buf.ptr(), hb, cudaMemcpyDeviceToHost,
                           eng->compute_stream),
           "snap_h");
  bytes += pb + hb;
  if (snap->has_mtp) {
    auto& sp = *eng->spec;
    if (snap->mtp_has_last_h) {
      chk_cuda(cudaMemcpyAsync(snap->mtp_last_h.data(), sp.mtp_last_h.ptr(), hb,
                               cudaMemcpyDeviceToHost, eng->compute_stream),
               "snap_mtp_h");
      bytes += hb;
    }
    if (snap->mtp_kv_len > 0) {
      const size_t kv_elems = snap->mtp_k.size();
      const size_t ir_elems = snap->mtp_idx_k_raw.size();
      const size_t ip_elems = snap->mtp_idx_k_pool.size();
      chk_cuda(
          cudaMemcpyAsync(snap->mtp_k.data(), sp.mtp.k_cache.ptr(), kv_elems * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost, eng->compute_stream),
          "snap_mtp_k");
      chk_cuda(
          cudaMemcpyAsync(snap->mtp_v.data(), sp.mtp.v_cache.ptr(), kv_elems * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost, eng->compute_stream),
          "snap_mtp_v");
      chk_cuda(
          cudaMemcpyAsync(snap->mtp_idx_k_raw.data(), sp.mtp.idx_k_raw.ptr(),
                          ir_elems * sizeof(float), cudaMemcpyDeviceToHost, eng->compute_stream),
          "snap_mtp_ir");
      if (ip_elems > 0u) {
        chk_cuda(
            cudaMemcpyAsync(snap->mtp_idx_k_pool.data(), sp.mtp.idx_k_pool.ptr(),
                            ip_elems * sizeof(float), cudaMemcpyDeviceToHost, eng->compute_stream),
            "snap_mtp_ip");
      }
      bytes += kv_elems * 4u + (ir_elems + ip_elems) * sizeof(float);
    }
  }
  chk_cuda(cudaStreamSynchronize(eng->compute_stream), "sync(prefix_snap_done)");
  return bytes;
}

}  // namespace

extern "C" {

ErallmCudaPrefixSnapshot* erallm_cuda_prefix_snapshot_create(ErallmCudaEngine* eng,
                                                             uint32_t last_next_token,
                                                             char* err_buf, size_t err_cap) {
  erallm::clear_c_err(err_buf, err_cap);
  try {
    if (eng == nullptr) {
      erallm::write_c_err(err_buf, err_cap, "erallm_cuda_prefix_snapshot_create: eng is null");
      return nullptr;
    }
    if (eng->engine_corrupted) {
      erallm::write_c_err(err_buf, err_cap,
                          "erallm_cuda_prefix_snapshot_create: engine state corrupted");
      return nullptr;
    }
    if (eng->pos <= 0 || eng->pos > eng->max_seq) {
      erallm::write_c_err(err_buf, err_cap,
                          "erallm_cuda_prefix_snapshot_create: invalid engine pos");
      return nullptr;
    }
    erallm::EngineEntry entry(eng->device_id, eng->profiler.get(),
                              "erallm_cuda_prefix_snapshot_create");
    eng->flush_dc_gdn_commit();
    chk_cuda(cudaStreamSynchronize(eng->compute_stream), "sync(prefix_snap_create)");

    // Phase 1: allocate all host buffers before queuing any D2H DMA so `std::bad_alloc` skips
    // the optional snapshot cleanly without freeing in-flight DMA targets or invalidating state.
    std::unique_ptr<ErallmCudaPrefixSnapshot> snap;
    try {
      snap = allocate_prefix_snapshot_host(eng, last_next_token);
    } catch (const std::bad_alloc&) {
      erallm::write_c_err(
          err_buf, err_cap,
          "HOST_ALLOC_FAILED: erallm_cuda_prefix_snapshot_create: host allocation failed");
      entry.finish();  // a failed device restore replaces this skippable error with a fatal one
      return nullptr;
    }

    // Phase 2: copy into pre-allocated buffers; drain stream on error before freeing `snap`.
    try {
      snap->total_bytes = copy_prefix_snapshot_d2h(eng, snap.get());
    } catch (...) {
      (void)cudaStreamSynchronize(eng->compute_stream);
      throw;
    }
    entry.finish();
    return snap.release();
  } catch (const std::bad_alloc&) {
    erallm::write_c_err(
        err_buf, err_cap,
        "erallm_cuda_prefix_snapshot_create: fatal host allocation failure during CUDA error path");
    return nullptr;
  } catch (const std::exception& e) {
    erallm::write_c_err(err_buf, err_cap, e.what());
    return nullptr;
  } catch (...) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_prefix_snapshot_create: unknown exception");
    return nullptr;
  }
}

int32_t erallm_cuda_prefix_snapshot_restore(ErallmCudaEngine* eng,
                                            const ErallmCudaPrefixSnapshot* snap,
                                            uint32_t* out_last_next_token, char* err_buf,
                                            size_t err_cap) {
  erallm::clear_c_err(err_buf, err_cap);
  try {
    if (eng == nullptr || snap == nullptr) {
      erallm::write_c_err(err_buf, err_cap,
                          "erallm_cuda_prefix_snapshot_restore: null pointer argument");
      return -1;
    }
    if (eng->engine_corrupted) {  // only a full reset() clears the latch; restore never does
      erallm::write_c_err(
          err_buf, err_cap,
          "erallm_cuda_prefix_snapshot_restore: engine state corrupted; reset() required");
      return -1;
    }
    if (snap->origin_engine_id == 0u || snap->origin_engine_id != eng->engine_instance_id ||
        snap->nl != eng->nl || snap->h_dim != eng->h_dim || snap->gdn_nv != eng->gdn_nv ||
        snap->gdn_dk != eng->gdn_dk || snap->gdn_dv != eng->gdn_dv ||
        snap->gdn_conv_dim != eng->gdn_conv_dim || snap->gdn_ck != eng->gdn_ck ||
        snap->qsa_nkv != eng->qsa_nkv || snap->qsa_hd != eng->qsa_hd ||
        snap->idx_hd != eng->idx_hd || snap->idx_kpool != eng->idx_kpool ||
        snap->ple_hist_len != eng->ple_hist_len || snap->pos <= 0 || snap->pos > eng->max_seq ||
        snap->layer_is_linear.size() != eng->nl || snap->layer_has_ple.size() != eng->nl) {
      erallm::write_c_err(err_buf, err_cap,
                          "erallm_cuda_prefix_snapshot_restore: origin or geometry mismatch");
      return -1;
    }
    for (uint32_t l_idx = 0u; l_idx < eng->nl; ++l_idx) {
      if ((snap->layer_is_linear[l_idx] != 0u) != eng->layers[l_idx].is_linear ||
          (snap->layer_has_ple[l_idx] != 0u) != eng->layers[l_idx].has_ple) {
        erallm::write_c_err(err_buf, err_cap,
                            "erallm_cuda_prefix_snapshot_restore: layer layout mismatch");
        return -1;
      }
    }

    // From the first slot / spec reset until the restored state is synchronized AND the caller's device was
    // restored (`run_latched_entry`), any exit latches corruption.
    erallm::run_latched_entry(
        eng->engine_corrupted, eng->device_id, eng->profiler.get(),
        "erallm_cuda_prefix_snapshot_restore", [&](w6guard::CorruptOnUnwind& restore_latch) {
          chk_cuda(cudaStreamSynchronize(eng->compute_stream), "sync(pre_prefix_restore)");
          restore_latch.arm();
          if (eng->has_ple_l1) eng->ple_streamer.sync_and_reset_slots();
          eng->reset_spec_state();

          for (uint32_t l_idx = 0u; l_idx < eng->nl; ++l_idx) {
            if (eng->layers[l_idx].is_linear) {
              chk_cuda(cudaMemcpyAsync(eng->gdn_states[l_idx].ptr(), snap->gdn_states[l_idx].data(),
                                       snap->gdn_states[l_idx].size() * sizeof(float),
                                       cudaMemcpyHostToDevice, eng->compute_stream),
                       "rest_gdn");
              chk_cuda(cudaMemcpyAsync(eng->gdn_conv_states[l_idx].ptr(),
                                       snap->gdn_conv_states[l_idx].data(),
                                       snap->gdn_conv_states[l_idx].size() * sizeof(float),
                                       cudaMemcpyHostToDevice, eng->compute_stream),
                       "rest_conv");
            } else {
              chk_cuda(cudaMemcpyAsync(eng->qsa_k_caches[l_idx].ptr(), snap->qsa_k[l_idx].data(),
                                       snap->qsa_k[l_idx].size() * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, eng->compute_stream),
                       "rest_k");
              chk_cuda(cudaMemcpyAsync(eng->qsa_v_caches[l_idx].ptr(), snap->qsa_v[l_idx].data(),
                                       snap->qsa_v[l_idx].size() * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, eng->compute_stream),
                       "rest_v");
              chk_cuda(
                  cudaMemcpyAsync(eng->idx_k_raw_caches[l_idx].ptr(), snap->idx_k_raw[l_idx].data(),
                                  snap->idx_k_raw[l_idx].size() * sizeof(float),
                                  cudaMemcpyHostToDevice, eng->compute_stream),
                  "rest_ir");
              if (!snap->idx_k_pool[l_idx].empty()) {
                chk_cuda(cudaMemcpyAsync(eng->idx_k_pool_caches[l_idx].ptr(),
                                         snap->idx_k_pool[l_idx].data(),
                                         snap->idx_k_pool[l_idx].size() * sizeof(float),
                                         cudaMemcpyHostToDevice, eng->compute_stream),
                         "rest_ip");
              }
            }
          }

          chk_cuda(cudaMemcpyAsync(eng->ple_conv_state.ptr(), snap->ple_conv_state.data(),
                                   snap->ple_conv_state.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, eng->compute_stream),
                   "rest_ple");
          chk_cuda(cudaMemcpyAsync(eng->h_buf.ptr(), snap->h_buf.data(),
                                   snap->h_buf.size() * sizeof(float), cudaMemcpyHostToDevice,
                                   eng->compute_stream),
                   "rest_h");

          if (eng->spec && eng->spec->mtp.loaded && snap->has_mtp &&
              snap->mtp_kv_len <= eng->max_seq) {
            auto& sp = *eng->spec;
            sp.mtp_kv_len = snap->mtp_kv_len;
            sp.mtp_has_last_h = snap->mtp_has_last_h;
            if (snap->mtp_has_last_h && !snap->mtp_last_h.empty()) {
              chk_cuda(cudaMemcpyAsync(sp.mtp_last_h.ptr(), snap->mtp_last_h.data(),
                                       snap->mtp_last_h.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, eng->compute_stream),
                       "rest_mtp_h");
            }
            if (!snap->mtp_k.empty()) {
              chk_cuda(cudaMemcpyAsync(sp.mtp.k_cache.ptr(), snap->mtp_k.data(),
                                       snap->mtp_k.size() * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, eng->compute_stream),
                       "rest_mtp_k");
              chk_cuda(cudaMemcpyAsync(sp.mtp.v_cache.ptr(), snap->mtp_v.data(),
                                       snap->mtp_v.size() * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, eng->compute_stream),
                       "rest_mtp_v");
              chk_cuda(cudaMemcpyAsync(sp.mtp.idx_k_raw.ptr(), snap->mtp_idx_k_raw.data(),
                                       snap->mtp_idx_k_raw.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, eng->compute_stream),
                       "rest_mtp_ir");
              if (!snap->mtp_idx_k_pool.empty()) {
                chk_cuda(cudaMemcpyAsync(sp.mtp.idx_k_pool.ptr(), snap->mtp_idx_k_pool.data(),
                                         snap->mtp_idx_k_pool.size() * sizeof(float),
                                         cudaMemcpyHostToDevice, eng->compute_stream),
                         "rest_mtp_ip");
              }
            }
          }

          eng->dense_ctrs.zero_async(eng->compute_stream);
          eng->counters_gu.zero_async(eng->compute_stream);
          eng->counters_dn.zero_async(eng->compute_stream);
          chk_cuda(cudaStreamSynchronize(eng->compute_stream), "sync(prefix_restore_done)");
          eng->pos = snap->pos;
          eng->tok_ready_pending = false;
          if (out_last_next_token != nullptr) *out_last_next_token = snap->last_next_token;
        });
    return 0;
  } catch (const std::exception& e) {
    erallm::write_c_err(err_buf, err_cap, e.what());
    return -1;
  } catch (...) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_prefix_snapshot_restore: unknown exception");
    return -1;
  }
}

size_t erallm_cuda_prefix_snapshot_bytes(const ErallmCudaPrefixSnapshot* snap) {
  return (snap != nullptr) ? snap->total_bytes : 0u;
}

void erallm_cuda_prefix_snapshot_destroy(ErallmCudaPrefixSnapshot* snap) {
  try {
    delete snap;
  } catch (...) {
  }
}

}  // extern "C"
