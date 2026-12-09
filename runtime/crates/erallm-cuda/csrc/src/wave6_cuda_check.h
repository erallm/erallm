// CUDA call checking shared by `erallm::chk_cuda` / `DeviceBuf` and the 0-GPU tests (plain C++, no CUDA headers; the
// runtime is injected as an `Api`, `erallm::CudaRtApi` in production, a fake in the CPU fault-injection tests).
//   ErrPolicy::Clear (default): a failed call consumes the calling thread's non-sticky last error (R14-M1) before the
//                               throw, so a same-thread retry never reads the stale error via `cudaGetLastError()`.
//   ErrPolicy::Preserve:        the failure throws WITHOUT any `clear_last_error()` call, so the calling thread's CUDA
//                               error stays set (explicit `ERALLM_CUDA_FRT1_DRAFT=1` init: the failure fails create).
// `CallError` is strictly non-allocating (fixed inline message, `noexcept` constructor and `what()`), so raising it
// under host allocation failure never turns into a nested `std::bad_alloc` that would replace the CUDA error code.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <vector>

namespace w6chk {

enum class ErrPolicy : uint8_t { Clear, Preserve };

template <class Code>
class CallError : public std::exception {
 public:
  CallError(const char* where, const char* what, Code c) noexcept : code(c) {
    const char* const parts[] = {where, ": ", what};
    size_t n = 0u;
    for (const char* part : parts) {
      for (; part != nullptr && *part != '\0' && n + 1u < sizeof(msg_); ++part) msg_[n++] = *part;
    }
    msg_[n] = '\0';
  }
  const char* what() const noexcept override { return msg_; }

  Code code;

 private:
  char msg_[256];
};

// `Api`: `static constexpr Code kOk`; `Code clear_last_error() const`; `[[noreturn]] void fail(Code, const char*)
// const` (throws a `CallError<Code>`); `dev_malloc(void**, size_t)`, `dev_upload(void*, const void*, size_t)` (host
// to device) and `dev_zero(void*, size_t)`, each returning a `Code`; `reset_consuming` also needs a non-consuming
// `Code peek_last_error() const`.
template <class Api, class Code>
inline void check(const Api& api, Code err, const char* where, ErrPolicy policy) {
  if (err == Api::kOk) return;
  if (policy == ErrPolicy::Clear) (void)api.clear_last_error();
  api.fail(err, where);
}

// Saturating thread-lifetime token allocator over `counter` (starts at 1; 0 is reserved for "exhausted"): a CAS
// returns the current value and advances it, `UINT64_MAX` advances to 0, and once the counter holds 0 every call runs
// `on_exhausted()` and returns 0 (never a valid token) instead of issuing 0 or wrapping to an already issued value.
template <class OnExhausted>
inline uint64_t next_thread_token(std::atomic<uint64_t>& counter,
                                  OnExhausted&& on_exhausted) noexcept {
  uint64_t cur = counter.load(std::memory_order_relaxed);
  for (;;) {
    if (cur == 0u) {
      on_exhausted();
      return 0u;
    }
    const uint64_t next = (cur == UINT64_MAX) ? 0u : cur + 1u;
    if (counter.compare_exchange_weak(cur, next, std::memory_order_relaxed)) return cur;
  }
}

// A strictly monotonic, never-reused id of the calling thread's lifetime (1, 2, ...; `noexcept`, no heap): unlike
// `std::thread::id`, a thread started after another exited never receives the exited thread's value. Exhaustion
// (2^64 - 1 thread lifetimes) terminates before any duplicate is issued.
inline uint64_t current_thread_token() noexcept {
  static std::atomic<uint64_t> next{1u};
  thread_local const uint64_t tok = next_thread_token(next, []() noexcept { std::terminate(); });
  return tok;
}

// A thread lifetime as a preserved-error owner: its never-reused `token` and `alive`, a weak reference to that thread's
// `thread_local` sentinel (destroyed at thread exit, so `alive.expired()` means the owner thread has exited).
struct ThreadLifetime {
  uint64_t token;
  std::weak_ptr<const int> alive;
};

namespace detail {
struct ThreadSentinel {
  std::shared_ptr<const int> owner;  // created lazily by `current_thread_lifetime()`
  ThreadLifetime life{0u, {}};
};
inline ThreadSentinel& thread_sentinel() noexcept {
  thread_local ThreadSentinel s;
  return s;
}
}  // namespace detail

// The calling thread's lifetime. Its FIRST call on a thread creates the sentinel (one `std::make_shared`, may throw
// `std::bad_alloc`); only slot provisioning (`provision_slot`, before any CUDA op) calls it. Later calls never allocate.
inline const ThreadLifetime& current_thread_lifetime() {
  detail::ThreadSentinel& s = detail::thread_sentinel();
  if (!s.owner) {
    s.owner = std::make_shared<const int>(0);
    s.life = ThreadLifetime{current_thread_token(), s.owner};
  }
  return s.life;
}
// The calling thread's lifetime when `current_thread_lifetime()` already ran on it, else null (`noexcept`, no heap).
inline const ThreadLifetime* provisioned_thread_lifetime() noexcept {
  const detail::ThreadSentinel& s = detail::thread_sentinel();
  return s.owner ? &s.life : nullptr;
}

// The CUDA errors `ErrPolicy::Preserve` failures left pending (`ErallmCudaEngine::preserved_cuda`): at most ONE
// outstanding `{owner_token, code, alive}` record per thread lifetime, so a failure on one thread never overwrites
// another thread's record (a newer failure on the SAME thread replaces that thread's record). `ensure_slot(life)`
// provisions host storage BEFORE the fallible Preserve CUDA op: a no-op when `life` already owns a record; otherwise it
// first reclaims every record whose owner thread exited (`alive.expired()`: nobody can consume it any more), then grows
// only when no free slot remains (may throw `std::bad_alloc`, before any CUDA call). `record` is `noexcept` and never
// allocates (it copies the already constructed `alive`; false only when the caller skipped `ensure_slot`). Lookup and
// erase compare `owner_token` only. Not atomic: all accesses go through one engine, whose calls the owner serializes
// (Rust: `&mut` under the session mutex).
template <class Code>
class PreservedCudaTable {
 public:
  struct Entry {
    uint64_t owner_token;
    Code code;
    std::weak_ptr<const int> alive;
  };
  static constexpr size_t kInitialSlots = 4u;

  void ensure_slot(const ThreadLifetime& life) {
    if (lookup(life.token) != nullptr) return;
    prune_exited();
    if (entries_.capacity() < kInitialSlots) {
      entries_.reserve(kInitialSlots);
    } else if (entries_.size() == entries_.capacity()) {
      entries_.reserve(2u * entries_.size());
    }
  }
  // `token` can record without allocating: it owns a record or a free slot remains.
  bool slot_ready(uint64_t token) const noexcept {
    return lookup(token) != nullptr || entries_.size() < entries_.capacity();
  }
  [[nodiscard]] bool record(const ThreadLifetime& life, Code code) noexcept {
    for (Entry& e : entries_) {
      if (e.owner_token == life.token) {
        e.code = code;
        return true;
      }
    }
    if (entries_.size() == entries_.capacity()) return false;
    entries_.push_back(
        Entry{life.token, code, life.alive});  // within capacity: no reallocation, cannot throw
    return true;
  }
  const Entry* lookup(uint64_t token) const noexcept {
    for (const Entry& e : entries_) {
      if (e.owner_token == token) return &e;
    }
    return nullptr;
  }
  void erase(uint64_t token) noexcept {  // retires only `token`'s record; capacity is kept
    for (size_t i = 0u; i < entries_.size(); ++i) {
      if (entries_[i].owner_token == token) {
        remove_at(i);
        return;
      }
    }
  }
  void prune_exited() noexcept {  // drops the records of exited owner threads; capacity is kept
    for (size_t i = 0u; i < entries_.size();) {
      if (entries_[i].alive.expired()) {
        remove_at(i);
      } else {
        ++i;
      }
    }
  }
  size_t size() const noexcept { return entries_.size(); }
  size_t capacity() const noexcept { return entries_.capacity(); }
  const Entry* data() const noexcept { return entries_.data(); }

 private:
  void remove_at(size_t i) noexcept {
    if (i + 1u != entries_.size()) entries_[i] = std::move(entries_.back());
    entries_.pop_back();
  }
  std::vector<Entry> entries_;
};

// Slot provisioning of the calling thread lifetime (`erallm::provision_preserved_cuda` at the public MTP draft entries,
// before their device entry): may throw `std::bad_alloc`; afterwards every Preserve record of this thread is heap-free.
template <class Code>
inline void provision_slot(PreservedCudaTable<Code>& pe) {
  pe.ensure_slot(current_thread_lifetime());
}
// Inner Preserve sites: the calling thread's slot MUST already be provisioned (`provision_slot` at the public entry).
// `noexcept`, never allocates; a missing slot is a programming error and terminates (fail-fast, like `check_rec`).
template <class Code>
inline void require_slot(const PreservedCudaTable<Code>& pe) noexcept {
  const ThreadLifetime* life = provisioned_thread_lifetime();
  if (life == nullptr || !pe.slot_ready(life->token)) std::terminate();
}

// `check` that also records a failed Preserve check in `pe` before the throw (production: `erallm::chk_cuda_rec`, after
// `provision_slot` provisioned the calling thread's slot ahead of the CUDA op). The owner is `*life` (injectable for
// tests), by default the calling thread's provisioned lifetime, looked up only on a failed Preserve check. The record
// never allocates; a skipped provisioning is a programming error and terminates (fail-fast) instead of dropping it.
template <class Api, class Code>
inline void check_rec(const Api& api, Code err, const char* where, ErrPolicy policy,
                      PreservedCudaTable<Code>& pe, const ThreadLifetime* life = nullptr) {
  if (err != Api::kOk && policy == ErrPolicy::Preserve) {
    if (life == nullptr) life = provisioned_thread_lifetime();
    if (life == nullptr || !pe.record(*life, err)) std::terminate();
  }
  check(api, err, where, policy);
}

// Explicit reset (`ErallmCudaEngine::reset`): BEFORE any reset CUDA call, only the calling thread lifetime's own
// record (`token`) is looked up; its pending error is consumed ONLY when `api.peek_last_error()` still equals it (one
// `clear_last_error()`), then only that record is erased. A caller that already consumed it (peek == kOk) or a
// different pending error is left untouched, a later reset failure is checked on its own code (never masked), and
// every other thread's record stays intact for that thread's own reset. The lookup compares `owner_token` only (no
// heap, never touches the thread sentinel). `body()` is the reset proper (a failed body leaves the engine latched).
template <class Api, class Code, class Body>
inline void reset_consuming(const Api& api, PreservedCudaTable<Code>& pe, Body&& body,
                            uint64_t token = current_thread_token()) {
  if (const auto* rec = pe.lookup(token)) {
    if (api.peek_last_error() == rec->code) (void)api.clear_last_error();
    pe.erase(token);
  }
  body();
}

// The device steps of `DeviceBuf::alloc` / `upload` / `alloc_zero`.
template <class Api>
inline void* device_alloc(const Api& api, size_t nbytes, ErrPolicy policy) {
  void* p = nullptr;
  check(api, api.dev_malloc(&p, nbytes), "cudaMalloc", policy);
  return p;
}

template <class Api>
inline void device_upload(const Api& api, void* dst, const void* src, size_t nbytes,
                          ErrPolicy policy) {
  check(api, api.dev_upload(dst, src, nbytes), "cudaMemcpy(upload)", policy);
}

template <class Api>
inline void device_zero(const Api& api, void* dst, size_t nbytes, ErrPolicy policy) {
  check(api, api.dev_zero(dst, nbytes), "cudaMemset(alloc_zero)", policy);
}

}  // namespace w6chk
