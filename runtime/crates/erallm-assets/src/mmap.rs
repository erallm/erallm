//! Isolated `unsafe` memory-mapping wrapper and OS page-cache hints (`POSIX_FADV_DONTNEED` on Linux).
#![allow(unsafe_code)]

use std::fs::File;
use std::io;
use std::ops::Deref;
use std::path::Path;

#[cfg(unix)]
use memmap2::Advice;
use memmap2::Mmap;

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

    /// Hint the kernel to prefetch the entire mapping into RAM (used for RAM-resident `Q4PLES1\0` tables).
    pub fn advise_willneed(&self) -> io::Result<()> {
        #[cfg(unix)]
        self.mmap.advise(Advice::WillNeed)?;
        Ok(())
    }

    /// Hint random-access page pattern to suppress speculative OS read-ahead.
    pub fn advise_random(&self) -> io::Result<()> {
        #[cfg(unix)]
        self.mmap.advise(Advice::Random)?;
        Ok(())
    }

    /// Let the Linux kernel read ahead during the linear pass, then resume random lookups.
    pub(crate) fn warm_random_access(&self) {
        #[cfg(target_os = "linux")]
        let _ = self.mmap.advise(Advice::Normal);
        let mut acc = 0u64;
        for page in self.mmap.chunks(4096) {
            acc = acc.wrapping_add(u64::from(page[0]));
        }
        std::hint::black_box(acc);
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

/// Portable no-op on non-Linux targets (macOS uses unified memory / `F_NOCACHE`).
#[cfg(not(target_os = "linux"))]
pub fn advise_dontneed(_file: &File, _offset: u64, _len: u64) -> io::Result<()> {
    Ok(())
}
