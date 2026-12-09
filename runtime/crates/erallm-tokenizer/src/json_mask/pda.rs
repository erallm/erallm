//! Bounded-depth RFC 8259 JSON object pushdown automaton (`Copy`, zero heap allocation).

/// Maximum JSON container nesting depth (`{...}` / `[...]`) permitted by the PDA.
pub const MAX_JSON_DEPTH: usize = 32;

pub(super) const MAX_INT_DIGITS: u8 = 20;
pub(super) const MAX_FRAC_DIGITS: u8 = 20;
pub(super) const MAX_EXP_DIGITS: u8 = 2;
pub(super) const LITERALS: [&[u8]; 3] = [b"true", b"false", b"null"];

#[inline]
pub(super) fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

#[inline]
fn is_hex(b: u8) -> bool {
    b.is_ascii_hexdigit()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Container {
    Object,
    Array,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Utf8Next {
    None,
    Cont(u8),
    E0,
    ED,
    F0,
    F4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NumPhase {
    AfterMinus,
    LeadingZero,
    IntDigits(u8),
    AfterDot,
    FracDigits(u8),
    AfterExp,
    AfterExpSign,
    ExpDigits(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UnicodeKind {
    Any,
    High,
    Low,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum JsonState {
    ExpectRootOpen,
    ObjKeyOrClose,
    ObjKey,
    ObjColon,
    ExpectValue,
    ArrValueOrClose,
    InString {
        is_key: bool,
        utf8: Utf8Next,
    },
    StrEscape {
        is_key: bool,
    },
    StrUnicodeHex {
        is_key: bool,
        rem: u8,
        first_is_d: bool,
        kind: UnicodeKind,
    },
    StrSurrogateSlash {
        is_key: bool,
    },
    StrSurrogateU {
        is_key: bool,
    },
    InNumber(NumPhase),
    InLiteral {
        lit: u8,
        pos: u8,
    },
    AfterValue,
    Done,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PdaState {
    pub(super) state: JsonState,
    stack: [Container; MAX_JSON_DEPTH],
    pub(super) depth: u8,
}

impl PdaState {
    pub(super) fn new() -> Self {
        Self {
            state: JsonState::ExpectRootOpen,
            stack: [Container::Object; MAX_JSON_DEPTH],
            depth: 0,
        }
    }

    #[inline]
    pub(super) fn top(&self) -> Option<Container> {
        if self.depth == 0 {
            None
        } else {
            Some(self.stack[usize::from(self.depth - 1)])
        }
    }

    #[inline]
    fn push_container(&mut self, c: Container) -> bool {
        if usize::from(self.depth) >= MAX_JSON_DEPTH {
            return false;
        }
        self.stack[usize::from(self.depth)] = c;
        self.depth += 1;
        true
    }

    #[inline]
    fn pop_container(&mut self, expected: Container) -> bool {
        if self.top() != Some(expected) {
            return false;
        }
        self.depth -= 1;
        self.state = if self.depth == 0 {
            JsonState::Done
        } else {
            JsonState::AfterValue
        };
        true
    }

    #[inline]
    pub(super) fn step_bytes(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.step_byte(b) {
                return false;
            }
        }
        true
    }

    fn step_value_start(&mut self, b: u8) -> bool {
        match b {
            b'{' => {
                if !self.push_container(Container::Object) {
                    return false;
                }
                self.state = JsonState::ObjKeyOrClose;
                true
            }
            b'[' => {
                if !self.push_container(Container::Array) {
                    return false;
                }
                self.state = JsonState::ArrValueOrClose;
                true
            }
            b'"' => {
                self.state = JsonState::InString {
                    is_key: false,
                    utf8: Utf8Next::None,
                };
                true
            }
            b'-' => {
                self.state = JsonState::InNumber(NumPhase::AfterMinus);
                true
            }
            b'0' => {
                self.state = JsonState::InNumber(NumPhase::LeadingZero);
                true
            }
            b'1'..=b'9' => {
                self.state = JsonState::InNumber(NumPhase::IntDigits(1));
                true
            }
            b't' => {
                self.state = JsonState::InLiteral { lit: 0, pos: 1 };
                true
            }
            b'f' => {
                self.state = JsonState::InLiteral { lit: 1, pos: 1 };
                true
            }
            b'n' => {
                self.state = JsonState::InLiteral { lit: 2, pos: 1 };
                true
            }
            _ => false,
        }
    }

    fn step_utf8_lead(b: u8) -> Option<Utf8Next> {
        match b {
            0xC2..=0xDF => Some(Utf8Next::Cont(1)),
            0xE0 => Some(Utf8Next::E0),
            0xE1..=0xEC | 0xEE..=0xEF => Some(Utf8Next::Cont(2)),
            0xED => Some(Utf8Next::ED),
            0xF0 => Some(Utf8Next::F0),
            0xF1..=0xF3 => Some(Utf8Next::Cont(3)),
            0xF4 => Some(Utf8Next::F4),
            _ => None,
        }
    }

    fn step_utf8_cont(utf8: Utf8Next, b: u8) -> Option<Utf8Next> {
        match utf8 {
            Utf8Next::Cont(rem) if (0x80..=0xBF).contains(&b) => Some(if rem <= 1 {
                Utf8Next::None
            } else {
                Utf8Next::Cont(rem - 1)
            }),
            Utf8Next::E0 if (0xA0..=0xBF).contains(&b) => Some(Utf8Next::Cont(1)),
            Utf8Next::ED if (0x80..=0x9F).contains(&b) => Some(Utf8Next::Cont(1)),
            Utf8Next::F0 if (0x90..=0xBF).contains(&b) => Some(Utf8Next::Cont(2)),
            Utf8Next::F4 if (0x80..=0x8F).contains(&b) => Some(Utf8Next::Cont(2)),
            _ => None,
        }
    }

    fn step_string_byte(&mut self, is_key: bool, utf8: Utf8Next, b: u8) -> bool {
        if utf8 != Utf8Next::None {
            let Some(next) = Self::step_utf8_cont(utf8, b) else {
                return false;
            };
            self.state = JsonState::InString { is_key, utf8: next };
            return true;
        }
        match b {
            b'"' => {
                self.state = if is_key {
                    JsonState::ObjColon
                } else {
                    JsonState::AfterValue
                };
                true
            }
            b'\\' => {
                self.state = JsonState::StrEscape { is_key };
                true
            }
            0x20..=0x7F => true,
            _ => {
                let Some(next) = Self::step_utf8_lead(b) else {
                    return false;
                };
                self.state = JsonState::InString { is_key, utf8: next };
                true
            }
        }
    }

    fn step_number_byte(&mut self, phase: NumPhase, b: u8) -> bool {
        match phase {
            NumPhase::AfterMinus => match b {
                b'0' => {
                    self.state = JsonState::InNumber(NumPhase::LeadingZero);
                    true
                }
                b'1'..=b'9' => {
                    self.state = JsonState::InNumber(NumPhase::IntDigits(1));
                    true
                }
                _ => false,
            },
            NumPhase::LeadingZero => match b {
                b'.' => {
                    self.state = JsonState::InNumber(NumPhase::AfterDot);
                    true
                }
                b'e' | b'E' => {
                    self.state = JsonState::InNumber(NumPhase::AfterExp);
                    true
                }
                _ => {
                    self.state = JsonState::AfterValue;
                    self.step_after_value(b)
                }
            },
            NumPhase::IntDigits(n) => match b {
                b'0'..=b'9' if n < MAX_INT_DIGITS => {
                    self.state = JsonState::InNumber(NumPhase::IntDigits(n + 1));
                    true
                }
                b'.' => {
                    self.state = JsonState::InNumber(NumPhase::AfterDot);
                    true
                }
                b'e' | b'E' => {
                    self.state = JsonState::InNumber(NumPhase::AfterExp);
                    true
                }
                _ => {
                    self.state = JsonState::AfterValue;
                    self.step_after_value(b)
                }
            },
            NumPhase::AfterDot => {
                if b.is_ascii_digit() {
                    self.state = JsonState::InNumber(NumPhase::FracDigits(1));
                    true
                } else {
                    false
                }
            }
            NumPhase::FracDigits(n) => match b {
                b'0'..=b'9' if n < MAX_FRAC_DIGITS => {
                    self.state = JsonState::InNumber(NumPhase::FracDigits(n + 1));
                    true
                }
                b'e' | b'E' => {
                    self.state = JsonState::InNumber(NumPhase::AfterExp);
                    true
                }
                _ => {
                    self.state = JsonState::AfterValue;
                    self.step_after_value(b)
                }
            },
            NumPhase::AfterExp => match b {
                b'+' | b'-' => {
                    self.state = JsonState::InNumber(NumPhase::AfterExpSign);
                    true
                }
                b'0'..=b'9' => {
                    self.state = JsonState::InNumber(NumPhase::ExpDigits(1));
                    true
                }
                _ => false,
            },
            NumPhase::AfterExpSign => {
                if b.is_ascii_digit() {
                    self.state = JsonState::InNumber(NumPhase::ExpDigits(1));
                    true
                } else {
                    false
                }
            }
            NumPhase::ExpDigits(n) => match b {
                b'0'..=b'9' if n < MAX_EXP_DIGITS => {
                    self.state = JsonState::InNumber(NumPhase::ExpDigits(n + 1));
                    true
                }
                _ => {
                    self.state = JsonState::AfterValue;
                    self.step_after_value(b)
                }
            },
        }
    }

    fn step_after_value(&mut self, b: u8) -> bool {
        if is_json_ws(b) {
            return true;
        }
        match b {
            b',' => match self.top() {
                Some(Container::Object) => {
                    self.state = JsonState::ObjKey;
                    true
                }
                Some(Container::Array) => {
                    self.state = JsonState::ExpectValue;
                    true
                }
                None => false,
            },
            b'}' => self.pop_container(Container::Object),
            b']' => self.pop_container(Container::Array),
            _ => false,
        }
    }

    fn step_unicode_hex(
        &mut self,
        is_key: bool,
        rem: u8,
        first_is_d: bool,
        kind: UnicodeKind,
        b: u8,
    ) -> bool {
        if !is_hex(b) {
            return false;
        }
        let mut next_kind = kind;
        let mut next_d = first_is_d;
        match kind {
            UnicodeKind::Low => {
                if rem == 4 {
                    if !matches!(b, b'd' | b'D') {
                        return false;
                    }
                    next_d = true;
                } else if rem == 3 && !matches!(b, b'c'..=b'f' | b'C'..=b'F') {
                    return false;
                }
            }
            UnicodeKind::Any => {
                if rem == 4 {
                    next_d = matches!(b, b'd' | b'D');
                } else if rem == 3 && first_is_d {
                    if matches!(b, b'8' | b'9' | b'a' | b'A' | b'b' | b'B') {
                        next_kind = UnicodeKind::High;
                    } else if matches!(b, b'c'..=b'f' | b'C'..=b'F') {
                        // Reject lone UTF-16 low surrogate U+DC00..U+DFFF.
                        return false;
                    }
                }
            }
            UnicodeKind::High => {}
        }
        if rem <= 1 {
            self.state = if next_kind == UnicodeKind::High {
                JsonState::StrSurrogateSlash { is_key }
            } else {
                JsonState::InString {
                    is_key,
                    utf8: Utf8Next::None,
                }
            };
        } else {
            self.state = JsonState::StrUnicodeHex {
                is_key,
                rem: rem - 1,
                first_is_d: next_d,
                kind: next_kind,
            };
        }
        true
    }

    fn step_escape_byte(&mut self, is_key: bool, b: u8) -> bool {
        match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                self.state = JsonState::InString {
                    is_key,
                    utf8: Utf8Next::None,
                };
                true
            }
            b'u' => {
                self.state = JsonState::StrUnicodeHex {
                    is_key,
                    rem: 4,
                    first_is_d: false,
                    kind: UnicodeKind::Any,
                };
                true
            }
            _ => false,
        }
    }

    fn step_byte(&mut self, b: u8) -> bool {
        match self.state {
            JsonState::ExpectRootOpen => {
                is_json_ws(b)
                    || (b == b'{' && self.push_container(Container::Object) && {
                        self.state = JsonState::ObjKeyOrClose;
                        true
                    })
            }
            JsonState::ObjKeyOrClose => {
                if is_json_ws(b) {
                    true
                } else if b == b'"' {
                    self.state = JsonState::InString {
                        is_key: true,
                        utf8: Utf8Next::None,
                    };
                    true
                } else if b == b'}' {
                    self.pop_container(Container::Object)
                } else {
                    false
                }
            }
            JsonState::ObjKey => {
                if is_json_ws(b) {
                    true
                } else if b == b'"' {
                    self.state = JsonState::InString {
                        is_key: true,
                        utf8: Utf8Next::None,
                    };
                    true
                } else {
                    false
                }
            }
            JsonState::ObjColon => {
                if is_json_ws(b) {
                    true
                } else if b == b':' {
                    self.state = JsonState::ExpectValue;
                    true
                } else {
                    false
                }
            }
            JsonState::ExpectValue => is_json_ws(b) || self.step_value_start(b),
            JsonState::ArrValueOrClose => {
                if is_json_ws(b) {
                    true
                } else if b == b']' {
                    self.pop_container(Container::Array)
                } else {
                    self.step_value_start(b)
                }
            }
            JsonState::InString { is_key, utf8 } => self.step_string_byte(is_key, utf8, b),
            JsonState::StrEscape { is_key } => self.step_escape_byte(is_key, b),
            JsonState::StrUnicodeHex {
                is_key,
                rem,
                first_is_d,
                kind,
            } => self.step_unicode_hex(is_key, rem, first_is_d, kind, b),
            JsonState::StrSurrogateSlash { is_key } => {
                if b == b'\\' {
                    self.state = JsonState::StrSurrogateU { is_key };
                    true
                } else {
                    false
                }
            }
            JsonState::StrSurrogateU { is_key } => {
                if b == b'u' {
                    self.state = JsonState::StrUnicodeHex {
                        is_key,
                        rem: 4,
                        first_is_d: false,
                        kind: UnicodeKind::Low,
                    };
                    true
                } else {
                    false
                }
            }
            JsonState::InNumber(phase) => self.step_number_byte(phase, b),
            JsonState::InLiteral { lit, pos } => {
                let target = LITERALS[usize::from(lit)];
                if usize::from(pos) >= target.len() || b != target[usize::from(pos)] {
                    return false;
                }
                self.state = if usize::from(pos + 1) == target.len() {
                    JsonState::AfterValue
                } else {
                    JsonState::InLiteral { lit, pos: pos + 1 }
                };
                true
            }
            JsonState::AfterValue => self.step_after_value(b),
            JsonState::Done => is_json_ws(b),
        }
    }
}
