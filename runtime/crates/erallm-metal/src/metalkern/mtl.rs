//! Minimal Metal binding through the Objective-C runtime (no crates). Only what the kernels/benches need.
#![allow(non_upper_case_globals)]
use std::ffi::{c_char, c_void, CStr, CString};

pub type Id = *mut c_void;
type Sel = *const c_void;

#[link(name = "Metal", kind = "framework")]
extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}
#[link(name = "Foundation", kind = "framework")]
extern "C" {}
#[link(name = "objc")]
extern "C" {
    fn objc_msgSend();
    fn sel_registerName(n: *const c_char) -> Sel;
    fn objc_getClass(n: *const c_char) -> Id;
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(p: *mut c_void);
}

fn sel(name: &str) -> Sel {
    let c = CString::new(name).unwrap();
    unsafe { sel_registerName(c.as_ptr()) }
}
macro_rules! msg {
    ($obj:expr, $sel:expr $(, $a:expr => $t:ty)* ; $r:ty) => {{
        let f: unsafe extern "C" fn(Id, Sel $(, $t)*) -> $r = unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f($obj, sel($sel) $(, $a)*) }
    }};
}

pub fn autorelease<R>(f: impl FnOnce() -> R) -> R {
    let p = unsafe { objc_autoreleasePoolPush() };
    let r = f();
    unsafe { objc_autoreleasePoolPop(p) };
    r
}

fn nsstring(s: &str) -> Id {
    let c = CString::new(s).unwrap();
    let cls = unsafe { objc_getClass(c"NSString".as_ptr()) };
    msg!(cls, "stringWithUTF8String:", c.as_ptr() => *const c_char; Id)
}
fn to_string(ns: Id) -> String {
    if ns.is_null() {
        return "(null)".into();
    }
    let p: *const c_char = msg!(ns, "UTF8String"; *const c_char);
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}
fn release(o: Id) {
    if !o.is_null() {
        msg!(o, "release"; ())
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MTLSize {
    pub w: u64,
    pub h: u64,
    pub d: u64,
}
pub fn sz(w: usize, h: usize, d: usize) -> MTLSize {
    MTLSize {
        w: w as u64,
        h: h as u64,
        d: d as u64,
    }
}

pub struct Device {
    pub dev: Id,
    pub queue: Id,
}
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

pub struct Buffer {
    pub id: Id,
    pub len: usize,
    ptr: *mut u8,
}
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}
impl Buffer {
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    pub fn as_slice<T: Copy>(&self) -> &[T] {
        unsafe {
            std::slice::from_raw_parts(self.ptr as *const T, self.len / std::mem::size_of::<T>())
        }
    }
    pub fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr as *mut T, self.len / std::mem::size_of::<T>())
        }
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        release(self.id)
    }
}

pub struct Pipeline {
    pub id: Id,
    pub name: String,
}
unsafe impl Send for Pipeline {}
unsafe impl Sync for Pipeline {}
impl Pipeline {
    pub fn max_threads(&self) -> usize {
        msg!(self.id, "maxTotalThreadsPerThreadgroup"; u64) as usize
    }
    pub fn simd_width(&self) -> usize {
        msg!(self.id, "threadExecutionWidth"; u64) as usize
    }
}
impl Drop for Pipeline {
    fn drop(&mut self) {
        release(self.id)
    }
}

pub struct Library {
    id: Id,
}
impl Drop for Library {
    fn drop(&mut self) {
        release(self.id)
    }
}

impl Device {
    pub fn new() -> Device {
        let dev = unsafe { MTLCreateSystemDefaultDevice() };
        assert!(!dev.is_null(), "no Metal device");
        let queue = msg!(dev, "newCommandQueue"; Id);
        Device { dev, queue }
    }
    pub fn name(&self) -> String {
        autorelease(|| to_string(msg!(self.dev, "name"; Id)))
    }
    /// shared (CPU-visible, unified memory) buffer, zero-filled
    pub fn buffer(&self, len: usize) -> Buffer {
        let len = len.max(16);
        let id = msg!(self.dev, "newBufferWithLength:options:", len as u64 => u64, 0u64 => u64; Id);
        assert!(!id.is_null(), "buffer alloc {len}");
        let ptr = msg!(id, "contents"; *mut c_void) as *mut u8;
        unsafe { std::ptr::write_bytes(ptr, 0, len) };
        Buffer { id, len, ptr }
    }
    /// GPU-private buffer (not CPU-visible); filled by `blit_copy` from a shared one
    pub fn buffer_private(&self, len: usize) -> Buffer {
        let id =
            msg!(self.dev, "newBufferWithLength:options:", len as u64 => u64, 2u64 << 4 => u64; Id);
        assert!(!id.is_null());
        Buffer {
            id,
            len,
            ptr: std::ptr::null_mut(),
        }
    }
    pub fn buffer_from<T: Copy>(&self, data: &[T]) -> Buffer {
        let n = std::mem::size_of_val(data);
        let b = self.buffer(n);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, b.ptr, n) };
        b
    }
    pub fn library(&self, src: &str) -> Result<Library, String> {
        autorelease(|| {
            let mut err: Id = std::ptr::null_mut();
            let opts_cls = unsafe { objc_getClass(c"MTLCompileOptions".as_ptr()) };
            let opts = msg!(opts_cls, "new"; Id);
            msg!(opts, "setFastMathEnabled:", false => bool; ()); // keep IEEE semantics (no reassociation)
            let lib = msg!(self.dev, "newLibraryWithSource:options:error:", nsstring(src) => Id, opts => Id, &mut err as *mut Id => *mut Id; Id);
            release(opts);
            if lib.is_null() {
                return Err(to_string(msg!(err, "localizedDescription"; Id)));
            }
            Ok(Library { id: lib })
        })
    }
    pub fn pipeline(&self, lib: &Library, name: &str) -> Result<Pipeline, String> {
        autorelease(|| {
            let f = msg!(lib.id, "newFunctionWithName:", nsstring(name) => Id; Id);
            if f.is_null() {
                return Err(format!("no function {name}"));
            }
            let mut err: Id = std::ptr::null_mut();
            let p = msg!(self.dev, "newComputePipelineStateWithFunction:error:", f => Id, &mut err as *mut Id => *mut Id; Id);
            release(f);
            if p.is_null() {
                return Err(to_string(msg!(err, "localizedDescription"; Id)));
            }
            Ok(Pipeline {
                id: p,
                name: name.into(),
            })
        })
    }
    /// build a command buffer with `f`, commit, wait; returns GPU execution time in seconds (GPUEnd - GPUStart)
    pub fn run(&self, f: impl FnOnce(&mut Cmd)) -> f64 {
        autorelease(|| {
            let cb = msg!(self.queue, "commandBuffer"; Id);
            let mut c = Cmd {
                cb,
                enc: std::ptr::null_mut(),
            };
            f(&mut c);
            c.end_encoder();
            msg!(cb, "commit"; ());
            msg!(cb, "waitUntilCompleted"; ());
            let st: u64 = msg!(cb, "status"; u64);
            if st != 4 {
                let e = msg!(cb, "error"; Id);
                panic!(
                    "command buffer failed (status {st}): {}",
                    if e.is_null() {
                        "?".into()
                    } else {
                        to_string(msg!(e, "localizedDescription"; Id))
                    }
                );
            }
            let t0: f64 = msg!(cb, "GPUStartTime"; f64);
            let t1: f64 = msg!(cb, "GPUEndTime"; f64);
            t1 - t0
        })
    }
}

/// one command buffer under construction
pub struct Cmd {
    cb: Id,
    enc: Id,
}
impl Cmd {
    /// open a compute encoder (concurrent = MTLDispatchTypeConcurrent: no implicit ordering, use `barrier`)
    pub fn compute(&mut self, concurrent: bool) -> &mut Self {
        self.end_encoder();
        self.enc =
            msg!(self.cb, "computeCommandEncoderWithDispatchType:", concurrent as u64 => u64; Id);
        self
    }
    fn ensure(&mut self) {
        if self.enc.is_null() {
            self.compute(false);
        }
    }
    pub fn pipeline(&mut self, p: &Pipeline) -> &mut Self {
        self.ensure();
        msg!(self.enc, "setComputePipelineState:", p.id => Id; ());
        self
    }
    pub fn buf(&mut self, idx: usize, b: &Buffer, off: usize) -> &mut Self {
        self.ensure();
        msg!(self.enc, "setBuffer:offset:atIndex:", b.id => Id, off as u64 => u64, idx as u64 => u64; ());
        self
    }
    pub fn bytes<T: Copy>(&mut self, idx: usize, v: &T) -> &mut Self {
        self.ensure();
        msg!(self.enc, "setBytes:length:atIndex:", v as *const T as *const c_void => *const c_void, std::mem::size_of::<T>() as u64 => u64, idx as u64 => u64; ());
        self
    }
    pub fn tg_mem(&mut self, idx: usize, len: usize) -> &mut Self {
        self.ensure();
        msg!(self.enc, "setThreadgroupMemoryLength:atIndex:", len as u64 => u64, idx as u64 => u64; ());
        self
    }
    pub fn dispatch(&mut self, groups: MTLSize, threads: MTLSize) -> &mut Self {
        self.ensure();
        msg!(self.enc, "dispatchThreadgroups:threadsPerThreadgroup:", groups => MTLSize, threads => MTLSize; ());
        self
    }
    /// memoryBarrierWithScope:MTLBarrierScopeBuffers (concurrent encoders)
    pub fn barrier(&mut self) -> &mut Self {
        self.ensure();
        msg!(self.enc, "memoryBarrierWithScope:", 1u64 => u64; ());
        self
    }
    pub fn blit_copy(&mut self, src: &Buffer, dst: &Buffer, len: usize) -> &mut Self {
        self.end_encoder();
        let e = msg!(self.cb, "blitCommandEncoder"; Id);
        msg!(e, "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:", src.id => Id, 0u64 => u64, dst.id => Id, 0u64 => u64, len as u64 => u64; ());
        msg!(e, "endEncoding"; ());
        self
    }
    pub fn end_encoder(&mut self) {
        if !self.enc.is_null() {
            msg!(self.enc, "endEncoding"; ());
            self.enc = std::ptr::null_mut();
        }
    }
}
