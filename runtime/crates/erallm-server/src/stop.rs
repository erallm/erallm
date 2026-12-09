//! Stop-string ring buffer preventing partial stop sequences from leaking across SSE chunks.

/// Incremental text stop-sequence matcher.
pub struct StopFilter {
    stops: Vec<String>,
    max_stop_len: usize,
    buf: String,
    stopped: bool,
}

impl StopFilter {
    /// Create a stop filter over non-empty stop strings.
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_stop_len = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops,
            max_stop_len,
            buf: String::new(),
            stopped: false,
        }
    }

    /// Feed a newly decoded string piece and return `(safe_text_to_emit, hit_stop)`.
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (piece.to_string(), false);
        }
        self.buf.push_str(piece);
        let mut earliest: Option<usize> = None;
        for s in &self.stops {
            if let Some(pos) = self.buf.find(s.as_str()) {
                earliest = Some(earliest.map_or(pos, |cur| cur.min(pos)));
            }
        }
        if let Some(pos) = earliest {
            let emit = self.buf[..pos].to_string();
            self.buf.clear();
            self.stopped = true;
            return (emit, true);
        }
        let mut hold = 0usize;
        let cap = self.buf.len().min(self.max_stop_len.saturating_sub(1));
        for k in (1..=cap).rev() {
            if !self.buf.is_char_boundary(self.buf.len() - k) {
                continue;
            }
            let suffix = &self.buf[self.buf.len() - k..];
            if self.stops.iter().any(|s| s.starts_with(suffix)) {
                hold = k;
                break;
            }
        }
        let emit_len = self.buf.len() - hold;
        let emit = self.buf[..emit_len].to_string();
        self.buf.drain(..emit_len);
        (emit, false)
    }

    /// Flush buffered text if no stop string matched.
    pub fn finish(&mut self) -> String {
        if self.stopped {
            self.buf.clear();
            return String::new();
        }
        std::mem::take(&mut self.buf)
    }
}
