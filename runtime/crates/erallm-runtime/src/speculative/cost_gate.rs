//! Wall-clock cost-per-token speculative decoding gate (`sushi` algorithm).

/// Operating mode of [`SpecCostGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecGateMode {
    /// Active speculative decoding.
    Spec,
    /// Temporary 3-tick serial `M=1` probe (discards transition tick 0, averages ticks 1..2).
    SerialProbe,
    /// Sustained serial `M=1` fallback until `reprobe_tokens` elapse.
    Serial,
    /// Short speculative trial after a serial backoff period.
    Trial,
}

/// Tunable parameters for [`SpecCostGate`].
#[derive(Clone, Copy, Debug)]
pub struct SpecGateConfig {
    /// Per-round EMA decay (`0.95`).
    pub decay: f64,
    /// Minimum speculative rounds before first probe (`8`).
    pub min_spec_rounds: usize,
    /// Number of ticks in a serial baseline probe (`3`: tick 0 discarded as transition).
    pub serial_probe_ticks: usize,
    /// Relative margin over serial cost before triggering a strike (`0.05` = 5%).
    pub margin: f64,
    /// Consecutive slow probes before entering sustained serial fallback (`2`).
    pub max_strikes: usize,
    /// Initial serial backoff length in tokens (`64`, doubles up to `max_reprobe_tokens`).
    pub initial_reprobe_tokens: usize,
    /// Maximum serial backoff cap in tokens (`512`).
    pub max_reprobe_tokens: usize,
    /// Speculative trial duration in rounds after backoff (`4`).
    pub trial_rounds: usize,
}

impl Default for SpecGateConfig {
    fn default() -> Self {
        Self {
            decay: 0.95,
            min_spec_rounds: 8,
            serial_probe_ticks: 3,
            margin: 0.05,
            max_strikes: 2,
            initial_reprobe_tokens: 64,
            max_reprobe_tokens: 512,
            trial_rounds: 4,
        }
    }
}

/// Wall-clock cost-per-token speculative decoding gate (`sushi` algorithm).
///
/// Tracks EMA of `spec_ms / accepted_tokens` vs a measured `M=1` serial baseline. Automatically
/// drops to pure serial `M=1` whenever speculation loses to serial by `> margin` for `max_strikes`
/// consecutive windows, and periodically re-probes with exponential backoff (`64 -> 128 -> 256 -> 512`).
#[derive(Clone, Debug)]
pub struct SpecCostGate {
    cfg: SpecGateConfig,
    mode: SpecGateMode,
    ema_spec_ms_per_tok: f64,
    ema_serial_ms_per_tok: f64,
    has_serial_baseline: bool,
    spec_rounds_since_check: usize,
    probe_tick: usize,
    probe_sum_ms: f64,
    probe_samples: usize,
    strikes: usize,
    serial_tokens_left: usize,
    reprobe_tokens: usize,
    trial_rounds_left: usize,
    trial_ms: f64,
    trial_toks: usize,
}

impl SpecCostGate {
    /// Construct a new gate starting in [`SpecGateMode::Spec`].
    pub fn new(cfg: SpecGateConfig) -> Self {
        Self {
            cfg,
            mode: SpecGateMode::Spec,
            ema_spec_ms_per_tok: 0.0,
            ema_serial_ms_per_tok: 0.0,
            has_serial_baseline: false,
            spec_rounds_since_check: 0,
            probe_tick: 0,
            probe_sum_ms: 0.0,
            probe_samples: 0,
            strikes: 0,
            serial_tokens_left: 0,
            reprobe_tokens: cfg.initial_reprobe_tokens.max(1),
            trial_rounds_left: 0,
            trial_ms: 0.0,
            trial_toks: 0,
        }
    }

    /// Reset per-request counters while preserving learned serial baseline if desired.
    pub fn reset(&mut self) {
        self.mode = SpecGateMode::Spec;
        self.ema_spec_ms_per_tok = 0.0;
        self.spec_rounds_since_check = 0;
        self.probe_tick = 0;
        self.probe_sum_ms = 0.0;
        self.probe_samples = 0;
        self.strikes = 0;
        self.serial_tokens_left = 0;
        self.reprobe_tokens = self.cfg.initial_reprobe_tokens.max(1);
        self.trial_rounds_left = 0;
        self.trial_ms = 0.0;
        self.trial_toks = 0;
    }

    /// Current operating mode.
    pub fn mode(&self) -> SpecGateMode {
        self.mode
    }

    /// Whether the next decode step should attempt speculative verify (`M >= 2`).
    pub fn should_speculate(&self) -> bool {
        matches!(self.mode, SpecGateMode::Spec | SpecGateMode::Trial)
    }

    /// Measured serial `M=1` cost in ms/token (0.0 until first probe completes).
    pub fn serial_ms_per_tok(&self) -> f64 {
        self.ema_serial_ms_per_tok
    }

    /// Measured speculative cost in ms/token.
    pub fn spec_ms_per_tok(&self) -> f64 {
        self.ema_spec_ms_per_tok
    }

    /// Record a completed speculative round (`elapsed_ms`, `accepted_tokens >= 1`).
    pub fn record_spec_round(&mut self, elapsed_ms: f64, accepted_tokens: usize) {
        if accepted_tokens == 0 || !elapsed_ms.is_finite() || elapsed_ms < 0.0 {
            return;
        }
        let ms_per_tok = elapsed_ms / (accepted_tokens as f64);
        if self.ema_spec_ms_per_tok <= 0.0 {
            self.ema_spec_ms_per_tok = ms_per_tok;
        } else {
            self.ema_spec_ms_per_tok =
                self.cfg.decay * self.ema_spec_ms_per_tok + (1.0 - self.cfg.decay) * ms_per_tok;
        }

        match self.mode {
            SpecGateMode::Spec => self.advance_spec_window(),
            SpecGateMode::Trial => self.advance_trial_window(elapsed_ms, accepted_tokens),
            SpecGateMode::SerialProbe | SpecGateMode::Serial => {}
        }
    }

    /// Record a completed serial `M=1` decode tick (`elapsed_ms`).
    pub fn record_serial_tick(&mut self, elapsed_ms: f64) {
        if !elapsed_ms.is_finite() || elapsed_ms < 0.0 {
            return;
        }
        match self.mode {
            SpecGateMode::SerialProbe => self.advance_serial_probe(elapsed_ms),
            SpecGateMode::Serial => self.advance_serial_backoff(elapsed_ms),
            SpecGateMode::Spec | SpecGateMode::Trial => {}
        }
    }

    fn advance_spec_window(&mut self) {
        self.spec_rounds_since_check += 1;
        if self.spec_rounds_since_check < self.cfg.min_spec_rounds {
            return;
        }
        self.spec_rounds_since_check = 0;
        if !self.has_serial_baseline {
            self.enter_serial_probe();
            return;
        }
        if self.ema_spec_ms_per_tok > self.ema_serial_ms_per_tok * (1.0 + self.cfg.margin) {
            self.strikes += 1;
            if self.strikes >= self.cfg.max_strikes {
                self.enter_serial_backoff();
            } else {
                self.enter_serial_probe();
            }
        } else {
            self.strikes = 0;
            self.reprobe_tokens = self.cfg.initial_reprobe_tokens.max(1);
        }
    }

    fn advance_trial_window(&mut self, elapsed_ms: f64, accepted_tokens: usize) {
        self.trial_ms += elapsed_ms;
        self.trial_toks += accepted_tokens;
        if self.trial_rounds_left > 0 {
            self.trial_rounds_left -= 1;
        }
        if self.trial_rounds_left == 0 {
            let trial_cost = self.trial_ms / (self.trial_toks.max(1) as f64);
            if !self.has_serial_baseline
                || trial_cost <= self.ema_serial_ms_per_tok * (1.0 + self.cfg.margin)
            {
                self.mode = SpecGateMode::Spec;
                self.ema_spec_ms_per_tok = trial_cost;
                self.strikes = 0;
                self.spec_rounds_since_check = 0;
                self.reprobe_tokens = self.cfg.initial_reprobe_tokens.max(1);
            } else {
                self.reprobe_tokens =
                    (self.reprobe_tokens.saturating_mul(2)).min(self.cfg.max_reprobe_tokens);
                self.enter_serial_backoff();
            }
        }
    }

    fn advance_serial_probe(&mut self, elapsed_ms: f64) {
        // Discard tick 0 as transition noise (matches `sushi/src/spec_cost_gate.zig`).
        if self.probe_tick > 0 {
            self.probe_sum_ms += elapsed_ms;
            self.probe_samples += 1;
        }
        self.probe_tick += 1;
        if self.probe_tick >= self.cfg.serial_probe_ticks.max(2) {
            let avg = self.probe_sum_ms / (self.probe_samples.max(1) as f64);
            self.ema_serial_ms_per_tok = if self.has_serial_baseline {
                0.5 * self.ema_serial_ms_per_tok + 0.5 * avg
            } else {
                avg
            };
            self.has_serial_baseline = true;
            if self.ema_spec_ms_per_tok > self.ema_serial_ms_per_tok * (1.0 + self.cfg.margin) {
                self.strikes += 1;
                if self.strikes >= self.cfg.max_strikes {
                    self.enter_serial_backoff();
                    return;
                }
            } else {
                self.strikes = 0;
            }
            self.mode = SpecGateMode::Spec;
            self.spec_rounds_since_check = 0;
        }
    }

    fn advance_serial_backoff(&mut self, elapsed_ms: f64) {
        if self.has_serial_baseline {
            self.ema_serial_ms_per_tok =
                self.cfg.decay * self.ema_serial_ms_per_tok + (1.0 - self.cfg.decay) * elapsed_ms;
        } else {
            self.ema_serial_ms_per_tok = elapsed_ms;
            self.has_serial_baseline = true;
        }
        if self.serial_tokens_left > 0 {
            self.serial_tokens_left -= 1;
        }
        if self.serial_tokens_left == 0 {
            self.mode = SpecGateMode::Trial;
            self.trial_rounds_left = self.cfg.trial_rounds.max(1);
            self.trial_ms = 0.0;
            self.trial_toks = 0;
        }
    }

    fn enter_serial_probe(&mut self) {
        self.mode = SpecGateMode::SerialProbe;
        self.probe_tick = 0;
        self.probe_sum_ms = 0.0;
        self.probe_samples = 0;
    }

    fn enter_serial_backoff(&mut self) {
        self.mode = SpecGateMode::Serial;
        self.serial_tokens_left = self.reprobe_tokens.max(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_cost_gate_stays_spec_when_faster_and_falls_back_when_slower() {
        let mut gate = SpecCostGate::new(SpecGateConfig::default());
        assert!(gate.should_speculate());
        for _ in 0..8 {
            gate.record_spec_round(6.0, 2); // 3.0 ms/tok
        }
        assert_eq!(gate.mode(), SpecGateMode::SerialProbe);
        gate.record_serial_tick(20.0); // tick 0 transition noise discarded
        gate.record_serial_tick(4.5);
        gate.record_serial_tick(4.5);
        assert_eq!(gate.mode(), SpecGateMode::Spec);
        assert!((gate.serial_ms_per_tok() - 4.5).abs() < 1e-6);

        for _ in 0..40 {
            gate.record_spec_round(7.0, 1);
            if gate.mode() == SpecGateMode::SerialProbe {
                gate.record_serial_tick(4.5);
                gate.record_serial_tick(4.5);
                gate.record_serial_tick(4.5);
            }
            if gate.mode() == SpecGateMode::Serial {
                break;
            }
        }
        assert_eq!(gate.mode(), SpecGateMode::Serial);
        assert!(!gate.should_speculate());

        for _ in 0..64 {
            gate.record_serial_tick(4.5);
        }
        assert_eq!(gate.mode(), SpecGateMode::Trial);
        for _ in 0..4 {
            gate.record_spec_round(5.0, 2);
        }
        assert_eq!(gate.mode(), SpecGateMode::Spec);
    }
}
