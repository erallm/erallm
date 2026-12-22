//! Isolated `unsafe` memory-mapping wrapper and OS page-cache hints (`POSIX_FADV_DONTNEED` on
//! Linux, `FILE_FLAG_RANDOM_ACCESS` on Windows NTFS for large random-access PLE tables).
#![allow(unsafe_code)]

use std::fs::{File, OpenOptions};
use std::io;
use std::ops::Deref;
use std::path::Path;

#[cfg(unix)]
use memmap2::Advice;
use memmap2::Mmap;

/// Win32 `FILE_FLAG_RANDOM_ACCESS` (`0x1000_0000`) suppresses speculative Cache Manager read-ahead
/// on multi-gigabyte NTFS `ple_table.bin` mappings.
#[cfg(windows)]
const WIN32_FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;

/// Read-only memory-mapped file with explicit OS page-cache advisory helpers.
#[derive(Debug)]
pub struct MmapFile {
    mmap: Mmap,
    file: File,
}

impl MmapFile {
    /// Open and read-only memory-map `path`.
    ///
    /// # Safety
    ///
    /// The returned value exposes the file contents as `&[u8]`. The caller must guarantee that,
    /// for the whole lifetime of the returned [`MmapFile`] (and every slice borrowed from it):
    ///
    /// - no process truncates the file (a shrink turns later reads into `SIGBUS`), and
    /// - no process writes to the mapped range (Rust assumes `&[u8]` contents never change).
    ///
    /// EraLLM upholds this by mapping only immutable, manifest-pinned **Checkpoint** shards and
    /// `Q4PLES1` tables that are treated as read-only artifacts while a Backend is loaded.
    pub unsafe fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: forwarded to the caller by this function's `# Safety` contract.
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(Self { mmap, file })
    }

    /// Open and read-only memory-map `path` optimized for random page lookups.
    ///
    /// On Windows NTFS, sets `FILE_FLAG_RANDOM_ACCESS` at open time to suppress sequential
    /// Cache Manager read-ahead on multi-gigabyte `ple_table.bin` tables. On Unix, maps the file
    /// and applies `MADV_RANDOM`.
    ///
    /// # Safety
    ///
    /// Identical to [`Self::open`]: no process may truncate or mutate the mapped file while this
    /// mapping (or any slice borrowed from it) remains alive.
    pub unsafe fn open_random(path: &Path) -> io::Result<Self> {
        let file = open_file_random(path)?;
        // SAFETY: forwarded to the caller by this function's `# Safety` contract.
        let mmap = unsafe { Mmap::map(&file)? };
        let mapped = Self { mmap, file };
        let _ = mapped.advise_random();
        Ok(mapped)
    }

    /// Borrow the underlying mapped byte slice.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap
    }

    /// Borrow the underlying [`File`] descriptor.
    #[inline]
    pub fn file(&self) -> &File {
        &self.file
    }

    /// Hint the OS to prefetch the entire mapping into RAM (used for RAM-resident `Q4PLES1\0`
    /// tables): `MADV_WILLNEED` on Unix, `PrefetchVirtualMemory` on Windows.
    pub fn advise_willneed(&self) -> io::Result<()> {
        #[cfg(unix)]
        self.mmap.advise(Advice::WillNeed)?;
        #[cfg(windows)]
        prefetch_virtual_memory(&self.mmap)?;
        Ok(())
    }

    /// Hint random-access page pattern to suppress speculative OS read-ahead.
    pub fn advise_random(&self) -> io::Result<()> {
        #[cfg(unix)]
        self.mmap.advise(Advice::Random)?;
        Ok(())
    }

    /// Fault every page in, then resume random lookups. Linux re-enables kernel read-ahead for
    /// the linear pass. Windows issues one `PrefetchVirtualMemory` call first, because a file
    /// opened with `FILE_FLAG_RANDOM_ACCESS` otherwise faults in small clusters. A rejected
    /// prefetch only loses speed: the touch pass still faults every page.
    pub(crate) fn warm_random_access(&self) {
        #[cfg(target_os = "linux")]
        let _ = self.mmap.advise(Advice::Normal);
        #[cfg(windows)]
        let _ = prefetch_virtual_memory(&self.mmap);
        touch_pages(&self.mmap);
        let _ = self.advise_random();
    }

    pub(crate) fn release(self) {
        let len = self.mmap.len();
        drop(self.mmap);
        // Mapped pages can survive DONTNEED. Keep only the descriptor during eviction.
        let _ = advise_dontneed(&self.file, 0, len as u64);
    }

    /// Release pages in `[offset, offset + len)` from the Linux page cache after uploading
    /// shards to VRAM so host RAM stays below budget on 62 GiB Linux RTX 4090 hosts.
    pub fn advise_dontneed_range(&self, offset: u64, len: u64) -> io::Result<()> {
        advise_dontneed(&self.file, offset, len)
    }
}

impl Deref for MmapFile {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.mmap
    }
}

/// Issue `posix_fadvise(fd, offset, len, POSIX_FADV_DONTNEED)` on Linux to evict streamed
/// weight shards from the host page cache after H2D upload.
#[cfg(target_os = "linux")]
pub fn advise_dontneed(file: &File, offset: u64, len: u64) -> io::Result<()> {
    use std::os::unix::io::AsRawFd;

    let off = libc::off_t::try_from(offset)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "offset overflows off_t"))?;
    let ln = libc::off_t::try_from(len)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "len overflows off_t"))?;
    // SAFETY: `file.as_raw_fd()` is a valid open descriptor for the duration of this call.
    let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), off, ln, libc::POSIX_FADV_DONTNEED) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::from_raw_os_error(rc))
    }
}

/// Portable no-op on non-Linux targets (macOS uses unified memory / `F_NOCACHE`; Windows
/// releases section views when [`MmapFile`] drops).
#[cfg(not(target_os = "linux"))]
pub fn advise_dontneed(_file: &File, _offset: u64, _len: u64) -> io::Result<()> {
    Ok(())
}

/// Read one byte per 4 KiB page so every page of `bytes` is resident afterwards.
fn touch_pages(bytes: &[u8]) {
    let mut acc = 0u64;
    for page in bytes.chunks(4096) {
        acc = acc.wrapping_add(u64::from(page[0]));
    }
    std::hint::black_box(acc);
}

/// Ask Windows to read `bytes` into RAM with large concurrent I/O (Windows 8+ `kernel32`).
#[cfg(windows)]
fn prefetch_virtual_memory(bytes: &[u8]) -> io::Result<()> {
    use std::ffi::c_void;

    #[repr(C)]
    struct Win32MemoryRangeEntry {
        virtual_address: *mut c_void,
        number_of_bytes: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn PrefetchVirtualMemory(
            process: *mut c_void,
            number_of_entries: usize,
            entries: *const Win32MemoryRangeEntry,
            flags: u32,
        ) -> i32;
    }

    if bytes.is_empty() {
        return Ok(());
    }
    let entry = Win32MemoryRangeEntry {
        virtual_address: bytes.as_ptr().cast_mut().cast(),
        number_of_bytes: bytes.len(),
    };
    // SAFETY: `entry` describes the live mapping borrowed by `bytes` for the whole call, the
    // pseudo-handle from `GetCurrentProcess` needs no close, and the call only reads `entry`.
    let ok = unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0) };
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(windows)]
fn open_file_random(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;

    OpenOptions::new()
        .read(true)
        .custom_flags(WIN32_FILE_FLAG_RANDOM_ACCESS)
        .open(path)
}

#[cfg(not(windows))]
fn open_file_random(path: &Path) -> io::Result<File> {
    OpenOptions::new().read(true).open(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn scratch_file(tag: &str) -> std::path::PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../target/ref_audit/mmap_tests");
        fs::create_dir_all(&dir).expect("create mmap test dir");
        dir.join(format!(
            "{tag}_{}_{}.bin",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ))
    }

    #[test]
    fn open_and_open_random_map_multi_page_file() {
        let path = scratch_file("random_hint");
        let payload: Vec<u8> = (0..(16 * 4096)).map(|i| (i % 251) as u8).collect();
        fs::write(&path, &payload).expect("write test payload");

        {
            // SAFETY: file is immutable for the lifetime of both mappings below.
            let regular = unsafe { MmapFile::open(&path) }.expect("open mmap");
            assert_eq!(regular.as_bytes(), payload.as_slice());
            let random = unsafe { MmapFile::open_random(&path) }.expect("open_random mmap");
            assert_eq!(random.as_bytes(), payload.as_slice());
            random.warm_random_access();
            random.release();
        }

        let _ = fs::remove_file(&path);
    }

    #[cfg(windows)]
    #[test]
    fn prefetch_virtual_memory_accepts_live_mapping() {
        let path = scratch_file("prefetch");
        let payload: Vec<u8> = (0..(64 * 4096)).map(|i| (i % 253) as u8).collect();
        fs::write(&path, &payload).expect("write test payload");
        {
            // SAFETY: file is immutable for the lifetime of the mapping below.
            let map = unsafe { MmapFile::open_random(&path) }.expect("open_random mmap");
            prefetch_virtual_memory(map.as_bytes()).expect("PrefetchVirtualMemory");
            map.advise_willneed().expect("advise_willneed");
            assert_eq!(map.as_bytes(), payload.as_slice());
        }
        let _ = fs::remove_file(&path);
    }

    /// Write `len` bytes with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH` so none of the
    /// file sits in the standby list and the first mapping faults from disk.
    #[cfg(windows)]
    fn write_cold_file(tag: &str, len: usize) -> std::path::PathBuf {
        use std::io::Write;
        use std::os::windows::fs::OpenOptionsExt;

        const CHUNK: usize = 8 << 20;
        let path = scratch_file(tag);
        let mut raw = vec![0u8; CHUNK + 4096];
        let skew = raw.as_ptr().align_offset(4096);
        let buf = &mut raw[skew..skew + CHUNK];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i % 251) as u8 | 1;
        }
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(0x2000_0000 | 0x8000_0000)
            .open(&path)
            .expect("open unbuffered test file");
        for _ in 0..len / CHUNK {
            file.write_all(buf).expect("unbuffered write");
        }
        path
    }

    /// Cold-cache warm-up comparison for Windows CI; run with `--ignored --nocapture`.
    #[cfg(windows)]
    #[test]
    #[ignore = "writes and reads 6 GiB; manual Windows benchmark"]
    fn bench_cold_warm_windows() {
        use std::time::Instant;

        const LEN: usize = 1 << 30;
        type Warm = fn(&Path) -> MmapFile;
        let variants: [(&str, Warm); 3] = [
            ("open+touch", |p| {
                // SAFETY: the benchmark file is immutable while mapped.
                let m = unsafe { MmapFile::open(p) }.expect("open");
                touch_pages(m.as_bytes());
                m
            }),
            ("open_random+touch", |p| {
                // SAFETY: the benchmark file is immutable while mapped.
                let m = unsafe { MmapFile::open_random(p) }.expect("open_random");
                touch_pages(m.as_bytes());
                m
            }),
            ("open_random+prefetch+touch", |p| {
                // SAFETY: the benchmark file is immutable while mapped.
                let m = unsafe { MmapFile::open_random(p) }.expect("open_random");
                m.warm_random_access();
                m
            }),
        ];
        for round in 0..2 {
            for k in 0..variants.len() {
                let (name, warm) = variants[(k + round) % variants.len()];
                let path = write_cold_file("cold_bench", LEN);
                let t0 = Instant::now();
                let map = warm(&path);
                let secs = t0.elapsed().as_secs_f64();
                drop(map);
                let _ = fs::remove_file(&path);
                println!(
                    "[mmap-bench] round={round} variant={name} bytes={LEN} ms={:.1} gib_s={:.2}",
                    secs * 1e3,
                    LEN as f64 / f64::from(1u32 << 30) / secs
                );
            }
        }
    }
}
