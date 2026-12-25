// Reply frames to the server on stdout: {status, n, n * int32}.
#pragma once

#include <poll.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>

namespace tobu::nemo {

class IpcOut {
 public:
  void Write(int32_t status, const int32_t* data, int32_t n) {
    while (busy_.exchange(true)) pause();  // Last() was first: the process is ending
    const int32_t hdr[2] = {status, n};
    std::fwrite(hdr, sizeof(int32_t), 2, stdout);
    if (n > 0 && data) std::fwrite(data, sizeof(int32_t), static_cast<size_t>(n), stdout);
    std::fflush(stdout);
    busy_ = false;
  }

  // The last frame of the process, from any thread and without blocking. Not sent into a frame that another thread has begun
  // or into a full pipe; then the server finds out by its own time limit.
  void Last(int32_t status) {
    if (busy_.exchange(true)) return;
    const int32_t hdr[2] = {status, 0};
    pollfd p{STDOUT_FILENO, POLLOUT, 0};
    if (poll(&p, 1, 0) == 1 && (p.revents & POLLOUT)) (void)!write(STDOUT_FILENO, hdr, sizeof(hdr));  // 8 bytes are atomic on a pipe
  }

 private:
  std::atomic<bool> busy_{false};
};

}  // namespace tobu::nemo
