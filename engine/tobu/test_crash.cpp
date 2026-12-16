// TOB-75: welcher HIP-Fehler beendet tobu-fnx (Exit 71)? Ohne GPU, HIP-Attrappe:
//   c++ -std=c++20 -I tobu -I tobu/test_hip tobu/test_crash.cpp -o t -ldl -pthread; läuft in server/agent/test_tob75.py mit.
// Aufruf t <Fall>: Exit 71 = Engine hätte geendet, 0 = Befehl antwortet wie bisher -2. Mit TOBU_FNX_HIP_FATAL=1/ungesetzt.
#include <thread>

#include "crash.hpp"

namespace c = tobu::crash;

int main(int, char** argv) {
  const std::string f = argv[1];
  c::BeginCommand(2, 0, 8);
  if (f == "echt") c::Note("hipMemcpyAsync", 64, hipErrorLaunchFailure);
  if (f == "alloc") c::Note("hipMalloc", 64, hipErrorOutOfMemory), c::Note("hipMallocManaged", 64, hipErrorOutOfMemory);
  if (f == "rueckfall") c::Note("hipMalloc", 64, hipErrorOutOfMemory), c::Recovered(64);
  if (f == "abgefangen") c::Note("hipMemcpyAsync", 64, hipErrorLaunchFailure);
  if (f == "thread") std::thread([] { c::Note("hipMemcpyAsync", 64, hipErrorLaunchFailure); }).join();
  if (f == "vorher") c::Note("hipMemcpyAsync", 64, hipErrorLaunchFailure), c::BeginCommand(3, 0, 8);
  c::FatalIfHip(f == "abgefangen" ? "generation cancelled" : f == "alloc" || f == "rueckfall" ? "state: out of memory"
                                                                                              : "copy: launch failure");
  return 0;
}
