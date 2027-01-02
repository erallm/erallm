//! Incremental close-tag scanner for streaming `<tool_call>...</tool_call>` parsing.

/// Incremental scanner state for locating the closing `</tool_call>` delimiter in `buf`
/// (content after `<tool_call>`) in O(N) total time across arbitrary streaming chunk splits.
///
/// For JSON payloads (`{...}`), literal `</tool_call>` substrings inside quoted JSON strings are
/// ignored until the root JSON object closes (or an illegal `<` closes a malformed non-string gap).
#[derive(Debug, Clone, Copy)]
pub(crate) enum CloseScanState {
    LeadingWs { scan_pos: usize },
    Plain { min_pos: usize, search_from: usize },
    Json(JsonScanState),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct JsonScanState {
    scan_pos: usize,
    depth: usize,
    in_string: bool,
    escape: bool,
}

enum JsonStep {
    Found(usize),
    NeedMore,
    SwitchPlain(usize),
}

impl CloseScanState {
    pub(crate) fn new() -> Self {
        Self::LeadingWs { scan_pos: 0 }
    }

    pub(crate) fn advance(
        &mut self,
        buf: &str,
        close_tag: &str,
        #[cfg(test)] scanned_bytes: &mut usize,
    ) -> Option<usize> {
        let close_bytes = close_tag.as_bytes();
        loop {
            match self {
                Self::LeadingWs { scan_pos } => {
                    let trimmed = buf[*scan_pos..].trim_start();
                    let trimmed_off = buf.len() - trimmed.len();
                    #[cfg(test)]
                    {
                        *scanned_bytes += trimmed_off - *scan_pos;
                    }
                    if trimmed.is_empty() {
                        *scan_pos = trimmed_off;
                        return None;
                    }
                    *self = if trimmed.starts_with('{') {
                        Self::Json(JsonScanState {
                            scan_pos: trimmed_off,
                            depth: 0,
                            in_string: false,
                            escape: false,
                        })
                    } else {
                        Self::Plain {
                            min_pos: trimmed_off,
                            search_from: trimmed_off,
                        }
                    };
                }
                Self::Plain {
                    min_pos,
                    search_from,
                } => {
                    let start = *search_from;
                    #[cfg(test)]
                    {
                        *scanned_bytes += buf.len() - start;
                    }
                    if let Some(rel) = buf[start..].find(close_tag) {
                        return Some(start + rel);
                    }
                    let mut next = buf
                        .len()
                        .saturating_sub(close_bytes.len().saturating_sub(1))
                        .max(*min_pos);
                    while next < buf.len() && !buf.is_char_boundary(next) {
                        next += 1;
                    }
                    *search_from = next;
                    return None;
                }
                Self::Json(state) => {
                    let step = state.advance(
                        buf.as_bytes(),
                        close_bytes,
                        #[cfg(test)]
                        scanned_bytes,
                    );
                    match step {
                        JsonStep::Found(pos) => return Some(pos),
                        JsonStep::SwitchPlain(after) => {
                            *self = Self::Plain {
                                min_pos: after,
                                search_from: after,
                            };
                        }
                        JsonStep::NeedMore => return None,
                    }
                }
            }
        }
    }
}

impl JsonScanState {
    fn advance(
        &mut self,
        bytes: &[u8],
        close_bytes: &[u8],
        #[cfg(test)] scanned_bytes: &mut usize,
    ) -> JsonStep {
        while self.scan_pos < bytes.len() {
            #[cfg(test)]
            {
                *scanned_bytes += 1;
            }
            let b = bytes[self.scan_pos];
            if self.in_string {
                if self.escape {
                    self.escape = false;
                } else if b == b'\\' {
                    self.escape = true;
                } else if b == b'"' {
                    self.in_string = false;
                }
                self.scan_pos += 1;
                continue;
            }
            match b {
                b'"' => self.in_string = true,
                b'{' => self.depth += 1,
                b'}' => {
                    self.depth = self.depth.saturating_sub(1);
                    if self.depth == 0 {
                        return JsonStep::SwitchPlain(self.scan_pos + 1);
                    }
                }
                b'<' => {
                    let tail = &bytes[self.scan_pos..];
                    if tail.starts_with(close_bytes) {
                        return JsonStep::Found(self.scan_pos);
                    }
                    if tail.len() < close_bytes.len() && close_bytes.starts_with(tail) {
                        return JsonStep::NeedMore;
                    }
                }
                _ => {}
            }
            self.scan_pos += 1;
        }
        JsonStep::NeedMore
    }
}
