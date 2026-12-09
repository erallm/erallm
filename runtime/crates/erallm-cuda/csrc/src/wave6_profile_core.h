// Backend-generic core of the opt-in bucket profiler (plain C++, CPU-testable with a fake event backend).
// `Backend` provides: `using Stream`, `bool capturing(Stream)`, `void spin(Stream, uint32_t us)`,
// `void record(size_t i, Stream)` (event slot i, grows on demand), `void sync(size_t i)`,
// `float elapsed_ms(size_t a, size_t b)`. Every backend error throws.
// Binding: the active profiler is a per-thread slot set only by `ScopedBind` / `StepScope` for the duration of one
// engine invocation, so concurrent engines on different threads never record into each other's event pool, and a
// destroyed profiler can only ever be unbound from its own thread's slot.
// Failures: every exception escaping `step_begin` / `mark` / `gap` / `step_end` is a `ProfilerError`, so commit-time
// MTP maintenance isolation (`mtpc::isolate_mtp_maintenance`) can always propagate it instead of masking it.
#pragma once

#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace w6prof {

// Strictly non-allocating: the message (up to four C-string parts, e.g. a literal prefix plus a caught exception's
// `what()`) is copied into a fixed inline buffer by a `noexcept` constructor and `what()` is `noexcept`, so raising a
// `ProfilerError` under active allocation failure can never turn into a nested `std::bad_alloc`.
class ProfilerError : public std::exception {
 public:
  explicit ProfilerError(const char* a, const char* b = nullptr, const char* c = nullptr,
                         const char* d = nullptr) noexcept {
    const char* const parts[] = {a, b, c, d};
    size_t n = 0u;
    for (const char* part : parts) {
      for (; part != nullptr && *part != '\0' && n + 1u < sizeof(msg_); ++part) msg_[n++] = *part;
    }
    msg_[n] = '\0';
  }
  const char* what() const noexcept override { return msg_; }

 private:
  char msg_[256];
};

template <class P>
inline P*& tl_active_slot() {
  thread_local P* p = nullptr;
  return p;
}

// Binds `p` (may be null) as this thread's active profiler; restores the previous binding on scope exit.
template <class P>
class ScopedBind {
 public:
  explicit ScopedBind(P* p) : prev_(tl_active_slot<P>()) { tl_active_slot<P>() = p; }
  ~ScopedBind() { tl_active_slot<P>() = prev_; }
  ScopedBind(const ScopedBind&) = delete;
  ScopedBind& operator=(const ScopedBind&) = delete;

 private:
  P* prev_;
};

template <class Backend>
class StepProfiler {
 public:
  using Stream = typename Backend::Stream;

  StepProfiler() = default;
  StepProfiler(const StepProfiler&) = delete;
  StepProfiler& operator=(const StepProfiler&) = delete;

  // Nested steps fold into the outermost one (depth counter); marks outside a step are ignored. Returns false
  // (depth unchanged) while `s` is capturing, so a `StepScope` never ends or cancels a step it did not open.
  bool step_begin(const std::string& phase, Stream s, uint32_t spin_us) {
    bool opened = false;
    as_profiler_error([&] {
      if (be_.capturing(s)) return;
      opened = true;
      if (depth_++ > 0) return;
      try {
        phase_ = phase;
        names_.clear();
        if (spin_us > 0u) be_.spin(s, spin_us);
        push_record("", "_begin", s);
      } catch (...) {
        depth_ = 0;
        names_.clear();
        throw;
      }
    });
    return opened;
  }

  void mark(const char* bucket, Stream s) {
    as_profiler_error([&] { mark_raw(bucket, s); });
  }

  // Mid-step host round trip: charges the idle interval to "~host_gap" (wall, not GPU), then re-spins so the
  // following marks again measure GPU execution only ("_spin" is dropped).
  void gap(Stream s, uint32_t spin_us) {
    as_profiler_error([&] {
      if (depth_ <= 0) return;
      mark_raw("~host_gap", s);
      if (spin_us > 0u) be_.spin(s, spin_us);
      mark_raw("_spin", s);
    });
  }

  // Outermost end: the trailing "untracked" mark is recorded while the step is still active (depth 1), then the
  // depth drops to 0 and the step is synchronized and accumulated. Event slots are recycled on every exit.
  void step_end(Stream s) {
    if (depth_ <= 0) return;
    if (depth_ > 1) {
      --depth_;
      return;
    }
    struct Close {
      StepProfiler* p;
      ~Close() {
        p->depth_ = 0;
        p->names_.clear();
      }
    } close{this};
    as_profiler_error([&] {
      mark_raw("untracked", s);
      be_.sync(names_.size() - 1u);
      accumulate();
    });
  }

  // Unwind of an incomplete step (exception / early return): undo exactly one begin; the outermost cancel
  // discards the partial step's events without accumulating them.
  void cancel_step() {
    if (depth_ <= 0) return;
    if (--depth_ == 0) names_.clear();
  }

  void count(const std::string& key, double v) { counters_[key] += v; }
  void set_prefix(const char* prefix) {
    prefix_ = (prefix != nullptr) ? prefix : "";
  }  // e.g. "mtp." (literal)
  const char* prefix() const { return prefix_; }
  int depth() const { return depth_; }

  // Accumulated per-step ms of `phase.bucket` (0 when absent) and step count of `phase`.
  double bucket_ms(const std::string& phase, const std::string& bucket) const {
    for (const auto& p : phases_) {
      if (p.first != phase) continue;
      for (const auto& b : p.second.buckets) {
        if (b.first == bucket) return b.second.ms;
      }
    }
    return 0.0;
  }
  uint64_t phase_steps(const std::string& phase) const {
    for (const auto& p : phases_) {
      if (p.first == phase) return p.second.steps;
    }
    return 0u;
  }

  void report(const char* tag) {  // prints to stderr, then clears all accumulators
    for (const auto& p : phases_) {
      const Phase& ph = p.second;
      const double steps = static_cast<double>(ph.steps);
      std::fprintf(stderr,
                   "PROFILE[%s] phase=%s steps=%llu gpu_ms_per_step=%.4f gpu_ms_total=%.3f "
                   "host_gap_ms_per_step=%.4f\n",
                   tag, p.first.c_str(), static_cast<unsigned long long>(ph.steps),
                   ph.gpu_ms / steps, ph.gpu_ms, ph.host_ms / steps);
      for (const auto& b : ph.buckets) {
        std::fprintf(stderr, "PROFILE[%s]   %s.%s ms_per_step=%.4f pct=%.1f calls_per_step=%.1f\n",
                     tag, p.first.c_str(), b.first.c_str(), b.second.ms / steps,
                     ph.gpu_ms > 0.0 ? 100.0 * b.second.ms / ph.gpu_ms : 0.0,
                     static_cast<double>(b.second.n) / steps);
      }
    }
    for (const auto& c : counters_)
      std::fprintf(stderr, "PROFILE[%s] counter %s=%.0f\n", tag, c.first.c_str(), c.second);
    phases_.clear();
    counters_.clear();
  }

 protected:
  Backend& backend() { return be_; }

 private:
  struct Acc {
    double ms = 0.0;
    uint64_t n = 0;
  };
  struct Phase {
    uint64_t steps = 0;
    double gpu_ms = 0.0;
    double host_ms = 0.0;                              // "~" buckets: host-side gaps inside a step
    std::vector<std::pair<std::string, Acc>> buckets;  // first-seen order
  };

  // Re-throws any failure of `f` as a `ProfilerError` (a `ProfilerError` passes through unchanged).
  template <class F>
  static void as_profiler_error(F&& f) {
    try {
      f();
    } catch (const ProfilerError&) {
      throw;
    } catch (const std::exception&
                 e) {  // incl. std::bad_alloc: composing the ProfilerError never allocates
      throw ProfilerError("ERALLM_CUDA_PROFILE: ", e.what());
    } catch (...) {
      throw ProfilerError("ERALLM_CUDA_PROFILE: unknown profiler failure");
    }
  }

  void mark_raw(const char* bucket, Stream s) {
    if (depth_ <= 0 || be_.capturing(s)) return;
    push_record(prefix_, bucket, s);
  }

  void push_record(const char* prefix, const char* bucket, Stream s) {
    names_.emplace_back(prefix, bucket);
    try {
      be_.record(names_.size() - 1u, s);
    } catch (...) {
      names_.pop_back();
      throw;
    }
  }

  // Strong guarantee per step: every interval query and every allocation (staged phase copy, bucket names, the new
  // phase entry and its slot) happens on temporaries first; the result is published by non-throwing moves only, so
  // a throwing `elapsed_ms` or `std::bad_alloc` leaves `steps` and every bucket total unchanged.
  void accumulate() {
    std::vector<float> ms_of(names_.size(), 0.0f);
    for (size_t i = 1u; i < names_.size(); ++i) ms_of[i] = be_.elapsed_ms(i - 1u, i);
    Phase* live = nullptr;
    for (auto& p : phases_) {
      if (p.first == phase_) live = &p.second;
    }
    Phase staged = (live != nullptr) ? *live : Phase{};
    staged.steps += 1u;
    for (size_t i = 1u; i < names_.size(); ++i) {
      const float ms = ms_of[i];
      const char* raw = names_[i].second;
      if (raw[0] == '_') continue;
      if (raw[0] == '~')
        staged.host_ms += ms;
      else
        staged.gpu_ms += ms;
      std::string name = std::string(names_[i].first) + raw;
      Acc* acc = nullptr;
      for (auto& b : staged.buckets) {
        if (b.first == name) acc = &b.second;
      }
      if (acc == nullptr) {
        staged.buckets.emplace_back(std::move(name), Acc{});
        acc = &staged.buckets.back().second;
      }
      acc->ms += ms;
      acc->n += 1u;
    }
    if (live != nullptr) {
      *live = std::move(staged);  // noexcept member-wise move
      return;
    }
    std::pair<std::string, Phase> entry(phase_, std::move(staged));
    phases_.reserve(phases_.size() + 1u);
    phases_.push_back(std::move(entry));  // capacity reserved: noexcept move, no reallocation
  }

  Backend be_;
  std::vector<std::pair<const char*, const char*>>
      names_;  // (prefix, bucket) charged at event i (i >= 1)
  const char* prefix_ = "";
  int depth_ = 0;
  std::string phase_;
  std::vector<std::pair<std::string, Phase>> phases_;
  std::map<std::string, double> counters_;
};

// One profiled engine invocation: binds `p` as this thread's active profiler and opens a step. `commit()` ends the
// step on the success path; any other exit cancels the incomplete step (depth restored) and unbinds. A null `p`
// (profiling OFF) only binds null, so a W6M inside never reaches another engine's profiler.
template <class P>
class StepScope {
 public:
  StepScope(P* p, const std::string& phase, typename P::Stream s, uint32_t spin_us)
      : bind_(p), p_(p) {
    if (p_ != nullptr) opened_ = p_->step_begin(phase, s, spin_us);
  }
  ~StepScope() {
    if (opened_) p_->cancel_step();
  }
  StepScope(const StepScope&) = delete;
  StepScope& operator=(const StepScope&) = delete;
  void commit(typename P::Stream s) {
    if (!opened_) return;
    opened_ = false;
    p_->step_end(s);
  }

 private:
  ScopedBind<P> bind_;
  P* p_;
  bool opened_ = false;
};

}  // namespace w6prof
