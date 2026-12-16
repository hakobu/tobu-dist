// tobu-fnx: Ende mit Grund (TOB-75). Copyright (c) 2026 hakobu, Apache-2.0 (tobu). Nur von tobu_fnx.cpp einbinden.
//
//  * Signale (SEGV/BUS/ILL/FPE/ABRT): eine Zeile mit Signal, Adresse, laufendem Befehl/Slot und der Aufrufstapel auf
//    stderr, danach das Signal mit Standardwirkung (Exit-Status und Speicherabzug bleiben wie ohne Handler).
//  * HIP-Aufrufe, die Speicher holen oder kopieren: gleichnamige Funktionen hier fangen die Aufrufe des ganzen Programms
//    (auch der Bibliotheken) ab, rufen das Original (dlsym RTLD_NEXT) und merken sich Fehler mit Größe und freiem
//    Speicher. Das Ergebnis geht unverändert zurück: Rückfälle (hipMalloc -> managed, Snapshot passt nicht) bleiben.
//  * Scheitert ein Rechenbefehl an einem HIP-Fehler, beendet FatalIfHip() den Prozess mit Meldung (Exit 71) – nur mit
//    TOBU_FNX_HIP_FATAL=1 (Standard aus: Status -2 wie bisher). Es zählen nur Fehler des Befehls-Threads, die niemand
//    abgefangen hat: hipMalloc -> managed streicht den Eintrag (Recovered), sonst muss der Fehlertext des Befehls den
//    HIP-Fehler nennen. Fehler anderer Threads (SSD-Schreiben, Laden) und anderer Befehle (LOAD/LOADFILE) beenden nie.
//
// Bewusst hier statt in src/ und gufo/src/core/hip/: die gehen in die state_id ein (cmake/state_id.cmake), eine Änderung
// dort verwürfe die SSD-Präfix-Speicher.
#pragma once

#include <dlfcn.h>
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>

#include <hip/hip_runtime.h>

namespace tobu::crash {

constexpr int kExitHip = 71;   // server/agent/crash_report.py EXIT_ENGINE_FATAL

inline std::atomic<int> g_cmd{-1}, g_slot{-1}, g_words{0};
inline std::atomic<std::uint64_t> g_hip_errors{0};   // gemerkte HIP-Fehler (alle Threads)

/// Offene (nicht abgefangene) HIP-Fehler des eigenen Threads im laufenden Befehl, jüngster zuletzt.
struct Open {
  hipError_t code;
  bool device_malloc;   // hipMalloc: darf noch auf managed zurückfallen
  std::size_t bytes;
  char text[320];
};
constexpr int kOpen = 4;
inline thread_local Open t_open[kOpen];
inline thread_local int t_n = 0;

// Nur für zusammenhängende Zeilen auf stderr.
inline std::mutex& Mu() {
  static auto* m = new std::mutex;   // nie zerstört: Aufrufe aus Bibliotheks-Destruktoren
  return *m;
}

inline void Note(const char* call, std::size_t bytes, hipError_t e) noexcept {
  static thread_local bool inside = false;   // hipMemGetInfo könnte selbst scheitern
  if (inside) return;
  inside = true;
  std::size_t free_b = 0, total_b = 0;
  const bool have = hipMemGetInfo(&free_b, &total_b) == hipSuccess;
  if (t_n == kOpen) std::memmove(t_open, t_open + 1, sizeof(Open) * (kOpen - 1));
  else ++t_n;
  Open& o = t_open[t_n - 1];
  o.code = e;
  o.device_malloc = std::strcmp(call, "hipMalloc") == 0;
  o.bytes = bytes;
  {
    std::lock_guard<std::mutex> g(Mu());
    std::snprintf(o.text, sizeof o.text, "%s über %zu Bytes (%.1f MiB): %s (%d), GPU frei %s%zu von %zu MiB", call, bytes,
                  static_cast<double>(bytes) / 1048576.0, hipGetErrorString(e), static_cast<int>(e), have ? "" : "? ",
                  free_b >> 20, total_b >> 20);
    const std::uint64_t n = g_hip_errors.fetch_add(1) + 1;
    if (n <= 20 || n % 1000 == 0)
      std::fprintf(stderr, "tobu-fnx: HIP-Fehler %llu: %s; Befehl %d, Slot %d\n", static_cast<unsigned long long>(n),
                   o.text, g_cmd.load(), g_slot.load());
  }
  inside = false;
}

/// hipMallocManaged gelang: der hipMalloc-Fehler gleicher Größe davor war abgefangen.
inline void Recovered(std::size_t bytes) noexcept {
  if (t_n > 0 && t_open[t_n - 1].device_malloc && t_open[t_n - 1].bytes == bytes) --t_n;
}

/// Original einer abgefangenen Funktion (einmal je Funktion gesucht).
template <class F>
F Original(const char* name) noexcept {
  void* p = dlsym(RTLD_NEXT, name);
  if (!p) {
    std::fprintf(stderr, "tobu-fnx: FATAL: %s fehlt in der HIP-Bibliothek\n", name);
    _exit(kExitHip);
  }
  return reinterpret_cast<F>(p);
}

inline void BeginCommand(int cmd, int slot, int words) noexcept {
  g_cmd = cmd;
  g_slot = slot;
  g_words = words;
  t_n = 0;
}

inline bool FatalEnabled() noexcept {
  static const bool on = [] {
    const char* v = std::getenv("TOBU_FNX_HIP_FATAL");
    return v && std::strcmp(v, "1") == 0;
  }();
  return on;
}

/// Offener HIP-Fehler dieses Threads, den der Fehlertext des Befehls nennt (nullptr: keiner -> lag nicht an HIP).
inline const Open* Cause(const char* what) noexcept {
  for (int i = t_n; i-- > 0;) {
    const char* s = hipGetErrorString(t_open[i].code);
    if (s && *s && std::strstr(what, s)) return &t_open[i];
  }
  return nullptr;
}

/// Rechenbefehl gescheitert: lag es an HIP, mit klarer Meldung enden statt mit kaputtem Zustand weiterzurechnen.
inline void FatalIfHip(const char* what) noexcept {
  const Open* o = Cause(what);
  if (!o || !FatalEnabled()) return;
  {
    std::lock_guard<std::mutex> g(Mu());
    std::fprintf(stderr, "tobu-fnx: FATAL: Befehl %d (Slot %d, %d Worte) gescheitert: %s; HIP: %s\n", g_cmd.load(),
                 g_slot.load(), g_words.load(), what, o->text);
  }
  std::fflush(stderr);
  _exit(kExitHip);
}

// ---- Signale (nur async-signal-sichere Aufrufe)
inline void Put(const char* s) noexcept { (void)!write(2, s, std::strlen(s)); }
inline void PutNum(std::uint64_t v, unsigned base) noexcept {
  char b[24];
  int i = sizeof b;
  b[--i] = 0;
  do {
    b[--i] = "0123456789abcdef"[v % base];
    v /= base;
  } while (v && i > 0);
  Put(b + i);
}

inline void OnSignal(int sig, siginfo_t* si, void*) noexcept {
  Put("tobu-fnx: FATAL: Signal ");
  PutNum(static_cast<std::uint64_t>(sig), 10);
  Put(", Adresse 0x");
  PutNum(si->si_code <= 0 ? 0 : reinterpret_cast<std::uint64_t>(si->si_addr), 16);
  Put(si->si_code <= 0 ? " (von außen/raise)" : " (Fehlzugriff)");
  if (g_cmd.load() >= 0) {
    Put(", Befehl ");
    PutNum(static_cast<std::uint64_t>(g_cmd.load()), 10);
    Put(", Slot ");
    PutNum(static_cast<std::uint64_t>(g_slot.load()), 10);
    Put(", Worte ");
    PutNum(static_cast<std::uint64_t>(g_words.load()), 10);
  }
  Put("\n");
  // SA_RESETHAND: Standardwirkung gilt schon. Zuerst das Signal vormerken (nach dem Handler zugestellt) – stirbt
  // backtrace() selbst, endet der Prozess trotzdem.
  raise(sig);
  void* frames[48];
  const int n = backtrace(frames, 48);
  backtrace_symbols_fd(frames, n, 2);
}

[[noreturn]] inline void OnTerminate() noexcept {
  if (const auto e = std::current_exception()) {
    try {
      std::rethrow_exception(e);
    } catch (const std::exception& x) {
      std::fprintf(stderr, "tobu-fnx: FATAL: unbehandelte Ausnahme in Befehl %d (Slot %d): %s\n", g_cmd.load(),
                   g_slot.load(), x.what());
    } catch (...) {
      std::fprintf(stderr, "tobu-fnx: FATAL: unbehandelte Ausnahme in Befehl %d (Slot %d)\n", g_cmd.load(), g_slot.load());
    }
  }
  if (t_n > 0) {
    std::lock_guard<std::mutex> g(Mu());
    std::fprintf(stderr, "tobu-fnx: FATAL: letzter HIP-Fehler: %s\n", t_open[t_n - 1].text);
  }
  std::fflush(stderr);
  std::abort();
}

inline void Install() noexcept {
  void* warm[2];
  (void)backtrace(warm, 2);   // lädt libgcc jetzt (nicht im Handler)
  static char stack[65536];
  stack_t ss{};
  ss.ss_sp = stack;
  ss.ss_size = sizeof stack;
  (void)sigaltstack(&ss, nullptr);
  struct sigaction sa{};
  sa.sa_sigaction = OnSignal;
  sa.sa_flags = SA_SIGINFO | SA_ONSTACK | static_cast<int>(SA_RESETHAND);
  sigemptyset(&sa.sa_mask);
  for (int s : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT}) (void)sigaction(s, &sa, nullptr);
  std::set_terminate(OnTerminate);
  // Speicherabzug (systemd-coredump, Grenze: ulimit core in run-fnx.sh): nur private anonyme Seiten und ELF-Köpfe, keine
  // Modell-Dateien und kein geteilter Speicher
  if (FILE* f = std::fopen("/proc/self/coredump_filter", "w")) {
    std::fputs("0x11", f);
    std::fclose(f);
  }
}

}  // namespace tobu::crash

// ---- abgefangene HIP-Aufrufe (gleiche Signatur wie hip_runtime_api.h)
#define TOBU_HIP_WRAP(name, params, args, bytes)                                     \
  extern "C" hipError_t name params {                                                \
    using F = hipError_t(*) params;                                                  \
    static const F original = tobu::crash::Original<F>(#name);                       \
    const hipError_t e = original args;                                              \
    if (e != hipSuccess) tobu::crash::Note(#name, static_cast<std::size_t>(bytes), e); \
    return e;                                                                        \
  }

TOBU_HIP_WRAP(hipMalloc, (void** p, size_t n), (p, n), n)
extern "C" hipError_t hipMallocManaged(void** p, size_t n, unsigned int f) {
  static const auto original = tobu::crash::Original<hipError_t (*)(void**, size_t, unsigned int)>("hipMallocManaged");
  const hipError_t e = original(p, n, f);
  if (e != hipSuccess) tobu::crash::Note("hipMallocManaged", n, e);
  else tobu::crash::Recovered(n);
  return e;
}
TOBU_HIP_WRAP(hipHostMalloc, (void** p, size_t n, unsigned int f), (p, n, f), n)
TOBU_HIP_WRAP(hipMallocFromPoolAsync, (void** p, size_t n, hipMemPool_t m, hipStream_t s), (p, n, m, s), n)
TOBU_HIP_WRAP(hipMemcpy, (void* d, const void* s, size_t n, hipMemcpyKind k), (d, s, n, k), n)
TOBU_HIP_WRAP(hipMemcpyAsync, (void* d, const void* s, size_t n, hipMemcpyKind k, hipStream_t t), (d, s, n, k, t), n)
TOBU_HIP_WRAP(hipMemcpy2D, (void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, hipMemcpyKind k),
              (d, dp, s, sp, w, h, k), w* h)
TOBU_HIP_WRAP(hipMemcpy2DAsync,
              (void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, hipMemcpyKind k, hipStream_t t),
              (d, dp, s, sp, w, h, k, t), w* h)
TOBU_HIP_WRAP(hipMemset, (void* d, int v, size_t n), (d, v, n), n)
TOBU_HIP_WRAP(hipMemsetAsync, (void* d, int v, size_t n, hipStream_t s), (d, v, n, s), n)
// Gerätefehler aus Kernels werden erst beim Warten sichtbar
TOBU_HIP_WRAP(hipStreamSynchronize, (hipStream_t s), (s), 0)
#undef TOBU_HIP_WRAP
