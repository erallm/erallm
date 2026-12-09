//! Safe Objective-C FFI over Apple's `MetalPerformanceShaders.framework` for Wave 6I-1
//! (`MPSMatrixDescriptor`, `MPSMatrix`, `MPSMatrixMultiplication`: FP16 x FP16 -> FP32,
//! `transposeLeft = NO`, `transposeRight = YES`, `alpha = 1.0`, `beta = 0.0`).
//!
//! Lifetime & ownership rules:
//! - Class factory `+[MPSMatrixDescriptor matrixDescriptorWithRows:...]` returns an autoreleased
//!   object; every call runs inside `metal::objc::rc::autoreleasepool` and never releases it.
//! - `[[MPSMatrix alloc] initWithBuffer:offset:descriptor:]` and
//!   `[[MPSMatrixMultiplication alloc] initWithDevice:...]` return +1 retained objects wrapped in
//!   RAII structs whose `Drop` calls `release`.
//! - `extern "C" fn MPSSupportsMTLDevice` forces `MetalPerformanceShaders.framework` to stay
//!   linked in `LC_LOAD_DYLIB` and provides Apple's official runtime device capability probe.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Mutex;

use metal::foreign_types::{ForeignType, ForeignTypeRef};
use metal::objc::rc::autoreleasepool;
use metal::objc::runtime::{Class, Object, BOOL, NO, YES};
use metal::objc::{msg_send, sel, sel_impl};
use metal::{Buffer, BufferRef, CommandBufferRef, DeviceRef, MTLResourceOptions, NSUInteger};

/// `MPSDataTypeFloat16 = MPSDataTypeFloatBit | 16` (`MPSCoreTypes.h`).
pub const MPS_DATA_TYPE_FLOAT16: u32 = 0x1000_0010;
/// `MPSDataTypeFloat32 = MPSDataTypeFloatBit | 32` (`MPSCoreTypes.h`).
pub const MPS_DATA_TYPE_FLOAT32: u32 = 0x1000_0020;
/// Required byte alignment for MPS matrix row strides and buffer offsets.
pub const MPS_ROW_BYTES_ALIGN: usize = 16;
/// Upper bound on cached `(M, N, K)` kernels so long-running variable-length sessions stay bounded.
const MAX_CACHE_ENTRIES: usize = 64;

extern "C" {
    fn MPSSupportsMTLDevice(device: *const c_void) -> BOOL;
}

/// 0-GPU probe: verify required `MetalPerformanceShaders` Objective-C classes are loaded.
pub fn mps_classes_available() -> bool {
    Class::get("MPSMatrixDescriptor").is_some()
        && Class::get("MPSMatrix").is_some()
        && Class::get("MPSMatrixMultiplication").is_some()
}

/// Fallible GPU-private Metal buffer allocation: checks `newBufferWithLength:options:` for `nil`
/// before constructing a `metal::Buffer` (avoids UB on allocation failure).
pub fn try_new_private_buffer(dev: &DeviceRef, len: u64, what: &str) -> Result<Buffer, String> {
    if len == 0 {
        return Err(format!("Metal buffer `{what}` length must be > 0"));
    }
    let opts = MTLResourceOptions::StorageModePrivate.bits();
    // SAFETY: `dev.as_ptr()` is a valid `id<MTLDevice>`; `newBufferWithLength:options:` returns
    // a +1 retained `id<MTLBuffer>` or `nil` on OOM/size failure, checked before `Buffer::from_ptr`.
    let raw: *mut Object = unsafe {
        msg_send![
            dev.as_ptr().cast::<Object>(),
            newBufferWithLength: len as NSUInteger
            options: opts
        ]
    };
    if raw.is_null() {
        return Err(format!(
            "Metal newBufferWithLength({len} B, Private) returned nil for `{what}`"
        ));
    }
    // SAFETY: `raw` is a non-null +1 retained `id<MTLBuffer>`; `Buffer::from_ptr` assumes ownership.
    Ok(unsafe { Buffer::from_ptr(raw.cast::<metal::MTLBuffer>()) })
}

/// Runtime device capability probe (checks both Objective-C classes and `MPSSupportsMTLDevice`).
pub fn mps_supports_device(dev: &DeviceRef) -> bool {
    if !mps_classes_available() {
        return false;
    }
    // SAFETY: `dev.as_ptr()` is a valid `id<MTLDevice>`; `MPSSupportsMTLDevice` is a C ABI query.
    let ok = unsafe { MPSSupportsMTLDevice(dev.as_ptr().cast::<c_void>()) };
    ok != NO
}

/// Owned +1 retained `MPSMatrix` wrapper; `Drop` balances `alloc/init` with `release`.
struct MpsMatrix(NonNull<Object>);

impl MpsMatrix {
    /// Wrap `(buf, offset)` with a descriptor for `(rows, cols, row_bytes, data_type)`.
    /// Must be called inside an active `autoreleasepool`.
    fn new(
        buf: &BufferRef,
        offset: u64,
        rows: usize,
        cols: usize,
        row_bytes: usize,
        data_type: u32,
    ) -> Result<Self, String> {
        let desc_cls = Class::get("MPSMatrixDescriptor")
            .ok_or_else(|| "MPSMatrixDescriptor Objective-C class unavailable".to_string())?;
        let mat_cls = Class::get("MPSMatrix")
            .ok_or_else(|| "MPSMatrix Objective-C class unavailable".to_string())?;
        // SAFETY: selectors and argument types match Apple `MPSCore/MPSMatrix.h`.
        // `matrixDescriptorWithRows:...` is autoreleased; `alloc/initWithBuffer:...` is +1 owned.
        unsafe {
            let desc: *mut Object = msg_send![
                desc_cls,
                matrixDescriptorWithRows: rows as NSUInteger
                columns: cols as NSUInteger
                rowBytes: row_bytes as NSUInteger
                dataType: data_type
            ];
            if desc.is_null() {
                return Err(format!(
                    "MPSMatrixDescriptor returned nil for rows={rows} cols={cols} rowBytes={row_bytes} dtype=0x{data_type:x}"
                ));
            }
            let alloc: *mut Object = msg_send![mat_cls, alloc];
            if alloc.is_null() {
                return Err("MPSMatrix alloc returned nil".to_string());
            }
            let mat: *mut Object = msg_send![
                alloc,
                initWithBuffer: buf.as_ptr().cast::<Object>()
                offset: offset as NSUInteger
                descriptor: desc
            ];
            NonNull::new(mat).map(Self).ok_or_else(|| {
                format!(
                    "MPSMatrix initWithBuffer returned nil (rows={rows} cols={cols} rowBytes={row_bytes} off={offset})"
                )
            })
        }
    }
}

impl Drop for MpsMatrix {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a +1 retained `MPSMatrix` created by `alloc/initWithBuffer:...`.
        unsafe {
            let _: () = msg_send![self.0.as_ptr(), release];
        }
    }
}

/// Owned +1 retained `MPSMatrixMultiplication` (`transposeLeft=NO, transposeRight=YES, alpha=1, beta=0`).
pub struct MpsGemm {
    ptr: NonNull<Object>,
}

// SAFETY: `MpsGemm` is exclusively accessed under `MpsGemmCache`'s `Mutex` (serializing any
// `encodeToCommandBuffer:` calls) and `MPSKernel` / Objective-C `release` is safe from any thread.
unsafe impl Send for MpsGemm {}

impl MpsGemm {
    /// Construct a new `MPSMatrixMultiplication` for `C[m, n] = A[m, k] * B[n, k]^T`.
    pub fn new_nt(dev: &DeviceRef, m: usize, n: usize, k: usize) -> Result<Self, String> {
        if m == 0 || n == 0 || k == 0 {
            return Err(format!(
                "MPSMatrixMultiplication requires positive dims, got M={m} N={n} K={k}"
            ));
        }
        let cls = Class::get("MPSMatrixMultiplication")
            .ok_or_else(|| "MPSMatrixMultiplication Objective-C class unavailable".to_string())?;
        autoreleasepool(|| {
            // SAFETY: selector and types match Apple `MPSMatrix/MPSMatrixMultiplication.h`.
            // `alloc/initWithDevice:...` returns a +1 retained object balanced in `Drop`.
            unsafe {
                let alloc: *mut Object = msg_send![cls, alloc];
                if alloc.is_null() {
                    return Err("MPSMatrixMultiplication alloc returned nil".to_string());
                }
                let raw: *mut Object = msg_send![
                    alloc,
                    initWithDevice: dev.as_ptr().cast::<Object>()
                    transposeLeft: NO
                    transposeRight: YES
                    resultRows: m as NSUInteger
                    resultColumns: n as NSUInteger
                    interiorColumns: k as NSUInteger
                    alpha: 1.0f64
                    beta: 0.0f64
                ];
                NonNull::new(raw).map(|ptr| Self { ptr }).ok_or_else(|| {
                    format!(
                        "MPSMatrixMultiplication initWithDevice returned nil for M={m} N={n} K={k}"
                    )
                })
            }
        })
    }

    fn encode(
        &self,
        cb: &CommandBufferRef,
        left: &MpsMatrix,
        right: &MpsMatrix,
        result: &MpsMatrix,
    ) {
        // SAFETY: `self.ptr` is a valid `MPSMatrixMultiplication`, `cb` has no active compute
        // encoder (enforced by caller), and all three `MPSMatrix` wrappers outlive this call.
        unsafe {
            let _: () = msg_send![
                self.ptr.as_ptr(),
                encodeToCommandBuffer: cb.as_ptr().cast::<Object>()
                leftMatrix: left.0.as_ptr()
                rightMatrix: right.0.as_ptr()
                resultMatrix: result.0.as_ptr()
            ];
        }
    }
}

impl Drop for MpsGemm {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` is a +1 retained `MPSMatrixMultiplication`.
        unsafe {
            let _: () = msg_send![self.ptr.as_ptr(), release];
        }
    }
}

/// Checked byte-stride and buffer-extent validation for `C[m, n] = A[m, k] (FP16) * B[n, k]^T (FP16)`
/// with result element width `c_elem_bytes` (`2` for FP16, `4` for FP32).
pub fn validate_gemm_nt_f16_args(
    (m, n, k): (usize, usize, usize),
    (a_off, a_len): (u64, u64),
    (b_off, b_len): (u64, u64),
    (c_off, c_len): (u64, u64),
    c_elem_bytes: usize,
) -> Result<(usize, usize, usize), String> {
    if m == 0 || n == 0 || k == 0 {
        return Err(format!(
            "MPS GEMM requires positive dims (M={m}, N={n}, K={k})"
        ));
    }
    if c_elem_bytes != 2 && c_elem_bytes != 4 {
        return Err(format!(
            "MPS GEMM unsupported result elem bytes {c_elem_bytes} (expected 2 or 4)"
        ));
    }
    let a_rb = k
        .checked_mul(2)
        .ok_or_else(|| format!("MPS GEMM left rowBytes overflow (K={k})"))?;
    let b_rb = a_rb;
    let c_rb = n
        .checked_mul(c_elem_bytes)
        .ok_or_else(|| format!("MPS GEMM result rowBytes overflow (N={n})"))?;
    if a_rb % MPS_ROW_BYTES_ALIGN != 0 || c_rb % MPS_ROW_BYTES_ALIGN != 0 {
        return Err(format!(
            "MPS GEMM rowBytes must be {MPS_ROW_BYTES_ALIGN}-byte aligned (a_rb={a_rb}, c_rb={c_rb}, K={k}, N={n})"
        ));
    }
    if a_off % MPS_ROW_BYTES_ALIGN as u64 != 0
        || b_off % MPS_ROW_BYTES_ALIGN as u64 != 0
        || c_off % MPS_ROW_BYTES_ALIGN as u64 != 0
    {
        return Err(format!(
            "MPS GEMM buffer offsets must be {MPS_ROW_BYTES_ALIGN}-byte aligned (a={a_off}, b={b_off}, c={c_off})"
        ));
    }
    let check_buf = |label: &str,
                     off: u64,
                     len: u64,
                     rows: usize,
                     rb: usize|
     -> Result<(), String> {
        let need = (rows as u64)
            .checked_mul(rb as u64)
            .and_then(|bytes| off.checked_add(bytes))
            .ok_or_else(|| {
                format!("MPS GEMM {label} extent overflow (off={off}, rows={rows}, rb={rb})")
            })?;
        if need > len {
            return Err(format!(
                "MPS GEMM {label} buffer too small: need {need} B (off={off} + {rows}*{rb}) > {len} B"
            ));
        }
        Ok(())
    };
    check_buf("left A", a_off, a_len, m, a_rb)?;
    check_buf("right B", b_off, b_len, n, b_rb)?;
    check_buf("result C", c_off, c_len, m, c_rb)?;
    Ok((a_rb, b_rb, c_rb))
}

/// Checked validation for FP32 result `C[m, n] = A[m, k] (FP16) * B[n, k]^T (FP16)`.
pub fn validate_gemm_nt_f16_f32_args(
    dims: (usize, usize, usize),
    a: (u64, u64),
    b: (u64, u64),
    c: (u64, u64),
) -> Result<(usize, usize, usize), String> {
    validate_gemm_nt_f16_args(dims, a, b, c, 4)
}

/// Checked validation for FP16 result `C[m, n] = A[m, k] (FP16) * B[n, k]^T (FP16)`.
pub fn validate_gemm_nt_f16_f16_args(
    dims: (usize, usize, usize),
    a: (u64, u64),
    b: (u64, u64),
    c: (u64, u64),
) -> Result<(usize, usize, usize), String> {
    validate_gemm_nt_f16_args(dims, a, b, c, 2)
}

/// Thread-safe bounded cache of `MPSMatrixMultiplication` kernels keyed by `(M, N, K, c_dtype)`.
#[derive(Default)]
pub struct MpsGemmCache {
    entries: Mutex<HashMap<(usize, usize, usize, u32), MpsGemm>>,
}

impl MpsGemmCache {
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemm_nt_f16_typed(
        &self,
        dev: &DeviceRef,
        cb: &CommandBufferRef,
        (m, n, k): (usize, usize, usize),
        (a_buf, a_off): (&BufferRef, u64),
        (b_buf, b_off): (&BufferRef, u64),
        (c_buf, c_off): (&BufferRef, u64),
        c_dtype: u32,
        c_elem_bytes: usize,
    ) -> Result<(), String> {
        let (a_rb, b_rb, c_rb) = validate_gemm_nt_f16_args(
            (m, n, k),
            (a_off, a_buf.length()),
            (b_off, b_buf.length()),
            (c_off, c_buf.length()),
            c_elem_bytes,
        )?;
        let mut map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let key = (m, n, k, c_dtype);
        if !map.contains_key(&key) {
            if map.len() >= MAX_CACHE_ENTRIES {
                map.clear();
            }
            map.insert(key, MpsGemm::new_nt(dev, m, n, k)?);
        }
        let gemm = map.get(&key).expect("inserted above");
        autoreleasepool(|| {
            let ma = MpsMatrix::new(a_buf, a_off, m, k, a_rb, MPS_DATA_TYPE_FLOAT16)?;
            let mb = MpsMatrix::new(b_buf, b_off, n, k, b_rb, MPS_DATA_TYPE_FLOAT16)?;
            let mc = MpsMatrix::new(c_buf, c_off, m, n, c_rb, c_dtype)?;
            gemm.encode(cb, &ma, &mb, &mc);
            Ok(())
        })
    }

    /// Encode `C[m, n] (FP32) = A[m, k] (FP16) * B[n, k]^T (FP16)` onto `cb` (without committing or waiting).
    /// Caller must ensure no `MTLComputeCommandEncoder` is active on `cb`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemm_nt_f16_f32(
        &self,
        dev: &DeviceRef,
        cb: &CommandBufferRef,
        dims: (usize, usize, usize),
        a: (&BufferRef, u64),
        b: (&BufferRef, u64),
        c: (&BufferRef, u64),
    ) -> Result<(), String> {
        self.encode_gemm_nt_f16_typed(dev, cb, dims, a, b, c, MPS_DATA_TYPE_FLOAT32, 4)
    }

    /// Encode `C[m, n] (FP16) = A[m, k] (FP16) * B[n, k]^T (FP16)` onto `cb` (without committing or waiting).
    /// Caller must ensure no `MTLComputeCommandEncoder` is active on `cb`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemm_nt_f16_f16(
        &self,
        dev: &DeviceRef,
        cb: &CommandBufferRef,
        dims: (usize, usize, usize),
        a: (&BufferRef, u64),
        b: (&BufferRef, u64),
        c: (&BufferRef, u64),
    ) -> Result<(), String> {
        self.encode_gemm_nt_f16_typed(dev, cb, dims, a, b, c, MPS_DATA_TYPE_FLOAT16, 2)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// Pure layout & buffer-extent validator for `k_a8_h16_pf_w6i` (enforces `K % gs == 0`, strides, alignments, extents).
pub(crate) fn check_a8_h16_pf_args(
    m: &crate::eng::M,
    (a_len, x_len, y_len): (u64, u64, u64),
    (x_off, y_off): (u64, u64),
    (x_stride, y_stride, y_col_off): (usize, usize, usize),
    mt: usize,
) -> std::result::Result<(), String> {
    if m.bits != 8 || (m.gs != 64 && m.gs != 128) || m.fr || m.n == 0 || m.k == 0 || mt == 0 {
        return Err(format!(
            "a8_h16_pf invalid mat/mt: bits={} gs={} fr={} n={} k={} mt={mt}",
            m.bits, m.gs, m.fr, m.n, m.k
        ));
    }
    if m.k % m.gs != 0
        || m.q % 8 != 0
        || m.sb % 4 != 0
        || x_stride < m.k
        || x_stride % 4 != 0
        || x_off % 16 != 0
        || y_off % 4 != 0
    {
        return Err(format!(
            "a8_h16_pf invalid align/stride: k={} gs={} q={} sb={} x_stride={x_stride} x_off={x_off} y_off={y_off}",
            m.k, m.gs, m.q, m.sb
        ));
    }
    if y_col_off.checked_add(m.n).is_none_or(|end| end > y_stride) {
        return Err(format!(
            "a8_h16_pf y_col_off={y_col_off}+n={} > y_stride={y_stride}",
            m.n
        ));
    }
    for v in [m.n, m.k, mt, x_stride, y_stride, y_col_off] {
        if u32::try_from(v).is_err() {
            return Err(format!("a8_h16_pf dim {v} exceeds u32::MAX"));
        }
    }
    let chk =
        |base: u64, bytes: Option<u64>, cap: u64, tag: &str| -> std::result::Result<(), String> {
            let end = bytes
                .and_then(|b| base.checked_add(b))
                .ok_or_else(|| format!("a8_h16_pf {tag} overflow"))?;
            (end <= cap)
                .then_some(())
                .ok_or_else(|| format!("a8_h16_pf {tag} end {end} > buf {cap}"))
        };
    let (n64, k64, ng64, m64) = (m.n as u64, m.k as u64, (m.k / m.gs) as u64, mt as u64);
    chk(m.q, n64.checked_mul(k64), a_len, "qs")?;
    chk(
        m.sb,
        n64.checked_mul(ng64).and_then(|v| v.checked_mul(4)),
        a_len,
        "sb",
    )?;
    let x_end = (m64 - 1)
        .checked_mul(x_stride as u64)
        .and_then(|v| v.checked_add(k64))
        .and_then(|v| v.checked_mul(4));
    chk(x_off, x_end, x_len, "x")?;
    let y_end = (m64 - 1)
        .checked_mul(y_stride as u64)
        .and_then(|v| v.checked_add((y_col_off + m.n) as u64))
        .and_then(|v| v.checked_mul(4));
    chk(y_off, y_end, y_len, "y")
}
