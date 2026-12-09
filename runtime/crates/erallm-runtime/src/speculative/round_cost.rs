//! Online per-width speculative round-cost calibration (`sushi 1.9.2` `round_cost.zig` +
//! `qwen4_cost_profile.zig`): 6 KV buckets, `epoch_moved` filter, and zero-dep JSON persistence.

use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static ATOMIC_SAVE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Number of KV-length buckets.
pub const ROUND_COST_BUCKETS: usize = 6;
/// Upper KV-length edges of the first `ROUND_COST_BUCKETS - 1` buckets.
pub const ROUND_COST_BUCKET_EDGES: [usize; ROUND_COST_BUCKETS - 1] =
    [2_048, 4_096, 8_192, 16_384, 32_768];
/// Bucket labels.
pub const ROUND_COST_BUCKET_NAMES: [&str; ROUND_COST_BUCKETS] =
    ["<2k", "2-4k", "4-8k", "8-16k", "16-32k", ">=32k"];

/// Qwen4 CUDA prior per verify width.
pub const QWEN4_CUDA_PRIOR: [f64; 6] = [1.00, 1.18, 1.32, 1.46, 1.60, 1.72];
/// Qwen4 Metal SIMD prior per verify width.
pub const QWEN4_METAL_SIMD_PRIOR: [f64; 6] = [1.00, 1.205, 1.410, 1.615, 1.820, 2.085];
/// Qwen4 Metal NAX prior per verify width.
pub const QWEN4_METAL_NAX_PRIOR: [f64; 6] = [1.00, 1.18, 1.36, 1.54, 1.72, 1.90];

use super::round_cost_json::parse_json_payload;

const MIN_SAMPLES: u32 = 3;
const EMA_BETA: f64 = 0.10;
const RESEED_GAP: u32 = 64;
const RESEED_WEIGHT: f64 = 0.50;
const IMPLAUSIBLE_STEP: f64 = 1.50;
const IMPLAUSIBLE_WIDER: f64 = 1.25;
const SELF_SPIKE: f64 = 3.00;
const JSON_SCHEMA_VERSION: u32 = 1;

/// One measured `(width, bucket)` cell.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RoundCostCell {
    /// Smoothed round time in ms.
    pub ms: f64,
    /// Smoothed tokens per round.
    pub tok: f64,
    /// Sample count.
    pub n: u32,
    /// Fold counter value at the last update.
    pub last_seen: u32,
}

impl RoundCostCell {
    /// Milliseconds per committed token, when measured.
    pub fn ms_per_tok(&self) -> Option<f64> {
        (self.n > 0 && self.tok > 0.0 && self.ms.is_finite()).then(|| self.ms / self.tok)
    }
    /// Whether the cell has enough samples to trust.
    pub fn is_trusted(&self) -> bool {
        self.n >= MIN_SAMPLES
    }
}

/// Outcome of one observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundCostVerdict {
    /// Folded into the cell.
    Folded,
    /// Reseeded the cell.
    Reseeded,
    /// Dropped: device contention.
    Contended,
    /// Dropped: width or bucket transition.
    Transition,
    /// Dropped: non-finite sample.
    BadSample,
    /// Dropped: width or bucket out of range.
    OutOfRange,
    /// Dropped: implausible versus the prior.
    Implausible,
}

/// Online per-width, per-KV-bucket round cost table.
#[derive(Clone, Debug)]
pub struct RoundCostTable {
    prior: [f64; 6],
    cells: [[RoundCostCell; ROUND_COST_BUCKETS]; 6],
    seq: u32,
    folded: u32,
    dropped_contended: u32,
    dropped_implausible: u32,
}

impl Default for RoundCostTable {
    fn default() -> Self {
        Self::new(QWEN4_CUDA_PRIOR)
    }
}

impl RoundCostTable {
    /// Table seeded with a per-width prior.
    pub fn new(mut prior: [f64; 6]) -> Self {
        for (i, s) in prior.iter_mut().enumerate() {
            if !s.is_finite() || *s <= 0.0 {
                *s = QWEN4_CUDA_PRIOR[i];
            }
        }
        Self {
            prior,
            cells: [[RoundCostCell::default(); ROUND_COST_BUCKETS]; 6],
            seq: 0,
            folded: 0,
            dropped_contended: 0,
            dropped_implausible: 0,
        }
    }
    /// Bucket index for a KV length.
    pub fn bucket_for(kv_len: usize) -> usize {
        ROUND_COST_BUCKET_EDGES
            .iter()
            .position(|&edge| kv_len < edge)
            .unwrap_or(ROUND_COST_BUCKETS - 1)
    }
    /// Per-width prior.
    pub fn prior(&self) -> [f64; 6] {
        self.prior
    }
    /// Measured cell for `(width, bucket)`.
    pub fn cell(&self, width: usize, bucket: usize) -> Option<RoundCostCell> {
        let wi = width.checked_sub(1)?;
        (wi < 6 && bucket < ROUND_COST_BUCKETS).then(|| self.cells[wi][bucket])
    }
    /// Number of folded observations.
    pub fn folded_count(&self) -> u32 {
        self.folded
    }
    /// Observations dropped for contention.
    pub fn dropped_contended(&self) -> u32 {
        self.dropped_contended
    }
    /// Observations dropped as implausible.
    pub fn dropped_implausible(&self) -> u32 {
        self.dropped_implausible
    }
    /// Record one round observation.
    pub fn observe(
        &mut self,
        width: usize,
        kv_len: usize,
        wall_ms: f64,
        accepted_tokens: usize,
        epoch_moved: bool,
        transition: bool,
    ) -> RoundCostVerdict {
        self.seq = self.seq.wrapping_add(1);
        if !(1..=6).contains(&width) {
            return RoundCostVerdict::OutOfRange;
        }
        if !wall_ms.is_finite() || wall_ms <= 0.0 || accepted_tokens == 0 {
            return RoundCostVerdict::BadSample;
        }
        if epoch_moved {
            self.dropped_contended = self.dropped_contended.saturating_add(1);
            return RoundCostVerdict::Contended;
        }
        if transition {
            return RoundCostVerdict::Transition;
        }
        let (b, wi) = (Self::bucket_for(kv_len), width - 1);
        let c = self.cells[wi][b];
        let spike = c.is_trusted()
            && self.seq.wrapping_sub(c.last_seen) <= RESEED_GAP
            && wall_ms > c.ms * SELF_SPIKE;
        if self.step_implausible(wi, b, wall_ms) || spike {
            self.dropped_implausible = self.dropped_implausible.saturating_add(1);
            return RoundCostVerdict::Implausible;
        }
        self.folded = self.folded.saturating_add(1);
        let v = fold_cell(
            &mut self.cells[wi][b],
            wall_ms,
            accepted_tokens as f64,
            self.seq,
        );
        if self.cells[wi][b].n == MIN_SAMPLES {
            for j in (wi + 1)..6 {
                if self.cells[j][b].n > 0 && self.step_implausible(j, b, self.cells[j][b].ms) {
                    self.cells[j][b] = RoundCostCell::default();
                    self.dropped_implausible = self.dropped_implausible.saturating_add(1);
                }
            }
        }
        v
    }

    /// Relative per-width costs for a KV length.
    pub fn costs_for_kv(&self, kv_len: usize) -> [f64; 6] {
        let Some(b) = self.bucket_to_read(kv_len) else {
            return self.prior;
        };
        let Some(lo_w) = (0..6).find(|&wi| self.cells[wi][b].is_trusted()) else {
            return self.prior;
        };
        let hi_w = (0..6)
            .rev()
            .find(|&wi| self.cells[wi][b].is_trusted())
            .unwrap_or(lo_w);
        let scale = self.cells[lo_w][b].ms / self.prior[lo_w].max(1e-6);
        let slope = (0..hi_w)
            .rev()
            .find(|&wi| self.cells[wi][b].is_trusted())
            .map(|p| (self.cells[hi_w][b].ms - self.cells[p][b].ms) / ((hi_w - p) as f64));
        let mut out = self.prior;
        for (wi, slot) in out.iter_mut().enumerate() {
            *slot = if let Some(m) = self.measured_or_lerp_ms(wi, b) {
                m
            } else if wi < lo_w {
                (self.prior[wi] * scale).max(1e-6)
            } else {
                let pd = (self.prior[wi] - self.prior[hi_w]).max(0.0) * scale;
                let sd = slope.map_or(0.0, |s| s.max(0.0) * ((wi - hi_w) as f64));
                (self.cells[hi_w][b].ms + pd.max(sd)).max(1e-6)
            };
        }
        out
    }

    /// Measured ms for `(width, kv_len)`, when trusted.
    pub fn measured_ms(&self, width: usize, kv_len: usize) -> Option<f64> {
        self.cell(width, Self::bucket_for(kv_len))
            .filter(RoundCostCell::is_trusted)
            .map(|c| c.ms)
    }
    /// Serialize to JSON.
    pub fn to_json(&self) -> String {
        let p = &self.prior;
        let mut s = format!(
            "{{\"version\":{JSON_SCHEMA_VERSION},\"prior\":[{},{},{},{},{},{}],\"cells\":[",
            p[0], p[1], p[2], p[3], p[4], p[5]
        );
        let mut first = true;
        for (wi, row) in self.cells.iter().enumerate() {
            for (b, &c) in row.iter().enumerate() {
                if c.n > 0 && c.ms.is_finite() && c.tok.is_finite() {
                    if !first {
                        s.push(',');
                    }
                    first = false;
                    let _ = write!(s, "[{},{},{},{},{}]", wi + 1, b, c.ms, c.tok, c.n);
                }
            }
        }
        s.push_str("]}");
        s
    }
    /// Parse from JSON.
    pub fn from_json(text: &str) -> Option<Self> {
        let (prior, cells) = parse_json_payload(text)?;
        let mut t = Self::new(prior);
        for (w, b, ms, tok, n) in cells {
            if !(1..=6).contains(&w)
                || b >= ROUND_COST_BUCKETS
                || n == 0
                || !ms.is_finite()
                || ms <= 0.0
                || !tok.is_finite()
                || tok <= 0.0
            {
                return None;
            }
            t.cells[w - 1][b] = RoundCostCell {
                ms,
                tok,
                n,
                last_seen: 0,
            };
        }
        t.sweep_implausible();
        t.seq = RESEED_GAP + 1;
        Some(t)
    }
    /// Persist to `path` atomically.
    pub fn save_to_path(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let payload = self.to_json();
        let pid = std::process::id();
        let fname = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("round_cost");
        let parent = path.parent().unwrap_or_else(|| Path::new(""));
        let mut created: Option<(PathBuf, std::fs::File)> = None;
        for _ in 0..32 {
            let seq = ATOMIC_SAVE_SEQ.fetch_add(1, Ordering::Relaxed);
            let cand = parent.join(format!("{fname}.{pid}.{seq}.tmp"));
            match OpenOptions::new().write(true).create_new(true).open(&cand) {
                Ok(f) => {
                    created = Some((cand, f));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        let (tmp_path, mut file) = created.ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "failed to allocate unique sibling file for atomic round_cost save",
            )
        })?;
        let res = (|| -> std::io::Result<()> {
            file.write_all(payload.as_bytes())?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&tmp_path, path)
        })();
        if res.is_err() {
            let _ = std::fs::remove_file(&tmp_path);
        }
        res
    }
    /// Load from `path`.
    pub fn load_from_path(path: &Path) -> Option<Self> {
        Self::from_json(&std::fs::read_to_string(path).ok()?)
    }
    fn bucket_to_read(&self, kv_len: usize) -> Option<usize> {
        let active = |b: usize| (0..6).any(|wi| self.cells[wi][b].is_trusted());
        let own = Self::bucket_for(kv_len);
        if active(own) {
            return Some(own);
        }
        (1..ROUND_COST_BUCKETS).find_map(|d| {
            own.checked_sub(d)
                .filter(|&b| active(b))
                .or_else(|| (own + d < ROUND_COST_BUCKETS && active(own + d)).then_some(own + d))
        })
    }
    fn measured_or_lerp_ms(&self, wi: usize, b: usize) -> Option<f64> {
        if self.cells[wi][b].is_trusted() {
            return Some(self.cells[wi][b].ms);
        }
        let lo = (0..wi).rev().find(|&j| self.cells[j][b].is_trusted())?;
        let hi = ((wi + 1)..6).find(|&j| self.cells[j][b].is_trusted())?;
        Some(
            self.cells[lo][b].ms
                + ((wi - lo) as f64 / (hi - lo) as f64)
                    * (self.cells[hi][b].ms - self.cells[lo][b].ms),
        )
    }
    fn step_implausible(&self, wi: usize, b: usize, ms: f64) -> bool {
        (0..wi)
            .rev()
            .find(|&j| self.cells[j][b].is_trusted())
            .is_some_and(|j| ms > self.cells[j][b].ms * IMPLAUSIBLE_STEP.powi((wi - j) as i32))
    }
    fn sweep_implausible(&mut self) {
        for b in 0..ROUND_COST_BUCKETS {
            for wi in 0..6 {
                let c = self.cells[wi][b];
                let wider_bad = ((wi + 1)..6)
                    .find(|&j| self.cells[j][b].is_trusted())
                    .is_some_and(|j| c.ms > self.cells[j][b].ms * IMPLAUSIBLE_WIDER);
                if c.n > 0 && (self.step_implausible(wi, b, c.ms) || wider_bad) {
                    self.cells[wi][b] = RoundCostCell::default();
                }
            }
        }
    }
}

fn fold_cell(c: &mut RoundCostCell, ms: f64, tok: f64, clock: u32) -> RoundCostVerdict {
    if c.n == 0 {
        *c = RoundCostCell {
            ms,
            tok,
            n: 1,
            last_seen: clock,
        };
        return RoundCostVerdict::Reseeded;
    }
    let stale = clock.wrapping_sub(c.last_seen) > RESEED_GAP;
    let beta = if stale {
        RESEED_WEIGHT
    } else if c.n < MIN_SAMPLES {
        1.0 / ((c.n + 1) as f64)
    } else {
        EMA_BETA
    };
    c.ms += beta * (ms - c.ms);
    c.tok += beta * (tok - c.tok);
    c.n = c.n.saturating_add(1);
    c.last_seen = clock;
    if stale {
        RoundCostVerdict::Reseeded
    } else {
        RoundCostVerdict::Folded
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_saturate_at_u32_max_without_wrapping() {
        let mut tbl = RoundCostTable::default();
        for _ in 0..3 {
            tbl.observe(1, 512, 10.0, 1, false, false);
        }
        tbl.folded = u32::MAX;
        tbl.dropped_contended = u32::MAX;
        tbl.dropped_implausible = u32::MAX;

        assert_eq!(
            tbl.observe(1, 512, 10.0, 1, true, false),
            RoundCostVerdict::Contended
        );
        assert_eq!(tbl.dropped_contended(), u32::MAX);

        assert_eq!(
            tbl.observe(1, 512, 99.0, 1, false, false),
            RoundCostVerdict::Implausible
        );
        assert_eq!(tbl.dropped_implausible(), u32::MAX);

        assert_eq!(
            tbl.observe(1, 512, 10.5, 1, false, false),
            RoundCostVerdict::Folded
        );
        assert_eq!(tbl.folded_count(), u32::MAX);
    }
}
