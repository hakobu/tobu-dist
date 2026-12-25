// Dual-GPU split: what happens after a sync timeout (a wait kernel gave up after 5 s and set the error flag).
// The other GPU may still be working on shared buffers and the slot states are half written, so nothing is repaired here:
// no result leaves the process any more, the client gets status -4, and the process ends. The server restarts it.
#pragma once

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>

namespace tobu::nemo {

inline constexpr int32_t kErrSplitTimeout  = -4;  // IPC status: this request failed and the engine is ending
inline constexpr int     kExitSplitTimeout = 86;

class SplitFence {
 public:
  ~SplitFence() { Disarm(); }

  // The flag is never cleared. The watchdog is for a host thread that hangs in a GPU sync and never gets to Check().
  void Arm(const uint64_t* err_flag, std::chrono::milliseconds grace = std::chrono::seconds(10)) {
    Disarm();
    stop_ = false;
    flag_ = err_flag;
    watchdog_ = std::thread([this, grace] {
      auto left = grace;
      constexpr auto kTick = std::chrono::milliseconds(100);
      while (!stop_.load()) {
        std::this_thread::sleep_for(kTick);
        if (TimedOut() && (left -= kTick).count() <= 0) End("watchdog, the host thread hangs");
      }
    });
  }
  void Disarm() {
    stop_ = true;
    if (watchdog_.joinable()) watchdog_.join();
    flag_ = nullptr;
  }

  // Before every forward pass and before every reply.
  void Check(const char* where) const {
    if (TimedOut()) End(where);
  }

  void (*on_timeout)() = nullptr;  // tells the server, from the main or the watchdog thread; must not block

 private:
  bool TimedOut() const { return flag_ != nullptr && __atomic_load_n(flag_, __ATOMIC_ACQUIRE) != 0; }
  [[noreturn]] void End(const char* where) const {
    if (on_timeout) on_timeout();  // first of all: with a stuck GPU the kernel may hold up the exit, and the pipe stays open until then
    std::fprintf(stderr, "[SPLIT_TIMEOUT] a GPU did not answer for 5 s (seq %llu, seen at: %s), engine ends\n",
                 static_cast<unsigned long long>(__atomic_load_n(flag_, __ATOMIC_ACQUIRE)), where);
    std::fflush(stderr);
    _exit(kExitSplitTimeout);  // no destructors: they would wait for the GPUs
  }

  const uint64_t*   flag_{nullptr};
  std::atomic<bool> stop_{false};
  std::thread       watchdog_;
};

}  // namespace tobu::nemo
