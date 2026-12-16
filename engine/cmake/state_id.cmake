# tobu (Fingerabdruck nach Zustand): Hash über die Quellen, die den Inhalt eines Session-Snapshots bestimmen
# (Kerne, Modellrechnung, Prefill-Ablauf, Snapshot-Kopf mit Lookup-/MTP-Zustand). Nicht dabei: tobu/ (Protokoll, Server-
# Anbindung), Sampling/JSON/Logging/Plattform. Gleicher Hash -> Snapshots eines anderen Baus sind gültig.
# Aufruf: cmake -DROOT=<engine> -DOUT=<state_id.h> -DEXTRA=<Compiler/Ziel> -P state_id.cmake
set(PATTERNS
  src/engine.cpp src/engine.hpp src/config.cpp src/config.hpp src/weights.cpp src/weights.hpp
  src/rope_scaling.cpp src/rope_scaling.hpp src/ggml_q2_0.hpp src/ngram.cpp src/ngram.hpp
  src/mtp_policy.hpp src/mtp_costs.hpp src/continuation_hooks.hpp
  src/kernels/* src/qwen/* gufo/src/core/hip/* gufo/src/core/quant/* gufo/src/core/speculative/*
  gufo/src/core/gguf_reader.cpp gufo/src/core/gguf_reader.hpp gufo/src/core/model_config.hpp
  CMakeLists.txt cmake/state_id.cmake)
set(FILES)
foreach(p ${PATTERNS})
  file(GLOB_RECURSE f RELATIVE ${ROOT} ${ROOT}/${p})
  list(APPEND FILES ${f})
endforeach()
list(REMOVE_DUPLICATES FILES)
list(SORT FILES)
list(FILTER FILES EXCLUDE REGEX "[.]md$")   # Doku (z. B. VENDOR.md) bestimmt keinen Zustand
set(ALL "toolchain:${EXTRA}\n")   # Compiler/Version/GPU-Ziel: andere Kerne -> anderer Zustand
# Gehasht wird der normalisierte Inhalt: Kommentare raus, Leerraum auf ein Leerzeichen (TOB-61). Reine Kommentar-/
# Formatänderungen behalten so die state_id (und die SSD-Präfix-Caches); jede Code-/Zahlenänderung ändert sie.
# Zeichenketten bleiben erhalten (die erste Alternative fängt sie vor "//" bzw. "#" ab), sonst Datei roh hashen.
set(RE_STR "(\"([^\"\\\\\n]|\\\\.)*\"|'([^'\\\\\n]|\\\\.)*')")
set(RE_C "${RE_STR}|//[^\n]*|/[*]([^*]|[*]+[^*/])*[*]+/")
set(RE_CMAKE "(\"([^\"\\\\]|\\\\.)*\")|#[[]=*[[]([^]]|][^]])*]=*]|#[^\n]*")
foreach(f ${FILES})
  get_filename_component(name ${f} NAME)
  string(REGEX MATCH "[.][^.]*$" ext "${name}")
  set(re "")
  if(ext MATCHES "^[.](c|cc|cpp|cxx|h|hh|hpp|hxx|hip|cu|cuh|inc)$")
    set(re "${RE_C}")
  elseif(name STREQUAL "CMakeLists.txt" OR ext STREQUAL ".cmake")
    set(re "${RE_CMAKE}")
  endif()
  if(re)
    file(READ ${ROOT}/${f} c)
    # Ohne Rückverweis "\\1" (TOB-62): CMake < 3.29 bricht bei "\\1" ab, wenn die Gruppe nicht mitgetroffen hat
    # (Kommentar-Treffer: "out-of-range escape"). Daher Treffer für Treffer: Zeichenketten behalten, Kommentare streichen.
    # Gleiches Ergebnis wie REGEX REPLACE in CMake >= 3.29, also gleiche state_id.
    set(rest "${c}")
    set(c "")
    while(1)
      string(REGEX MATCH "${re}" m "${rest}")
      if(m STREQUAL "")
        break()
      endif()
      string(FIND "${rest}" "${m}" pos)   # erste Fundstelle des Texts = Fundstelle des Treffers (am weitesten links)
      string(SUBSTRING "${rest}" 0 ${pos} vor)
      string(APPEND c "${vor}")
      string(SUBSTRING "${m}" 0 1 m0)
      if(m0 STREQUAL "\"" OR m0 STREQUAL "'")
        string(APPEND c "${m}")
      endif()
      string(LENGTH "${m}" n)
      math(EXPR pos "${pos} + ${n}")
      string(SUBSTRING "${rest}" ${pos} -1 rest)
    endwhile()
    string(APPEND c "${rest}")
    string(REGEX REPLACE "[ \t\r\n]+" " " c "${c}")
    string(STRIP "${c}" c)
    string(SHA256 h "${c}")
  else()
    file(SHA256 ${ROOT}/${f} h)
  endif()
  string(APPEND ALL "${f}:${h}\n")
endforeach()
string(SHA256 H "${ALL}")
string(SUBSTRING ${H} 0 32 H16)
set(BYTES "")
foreach(i RANGE 0 30 2)
  string(SUBSTRING ${H16} ${i} 2 b)
  string(APPEND BYTES "0x${b}, ")
endforeach()
list(LENGTH FILES N)
set(CONTENT "// erzeugt von cmake/state_id.cmake (${N} Dateien) – nicht von Hand ändern\n#pragma once\nstatic constexpr unsigned char kTobuStateId[16] = {${BYTES}};\n#define TOBU_STATE_ID_HEX \"${H16}\"\n")
if(EXISTS ${OUT})
  file(READ ${OUT} OLD)
endif()
if(NOT "${OLD}" STREQUAL "${CONTENT}")
  file(WRITE ${OUT} "${CONTENT}")
endif()
