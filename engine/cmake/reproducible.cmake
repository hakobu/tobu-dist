# tobu (TOB-63): bitgleicher Bau von tobu-fnx, unabhängig von Bau- und Quellordner (Prüfsumme über Rechner hinweg).
# Eingebunden von build.sh über -DCMAKE_PROJECT_INCLUDE (läuft direkt nach project()). Bewusst nicht in CMakeLists.txt:
# die gehört zur state_id, und diese Flags ändern keinen Kern, nur Pfade in Debug-Info/__FILE__ und den CUID-Namen.
#
# Ursachen der Abweichung zwischen zwei Bauordnern (b1/b2, gleicher Baum, gleiche Größe, ~1,1 MB andere Bytes):
#  1. DWARF (Wirt und Gerätecode im HIP-Offload-Bündel): DW_AT_comp_dir = Bauordner, Dateipfade absolut.
#     -> -ffile-prefix-map (Debug-Info und __FILE__) auf feste Namen; der Clang-Treiber reicht sie an Host- und
#        Geräte-Übersetzung weiter. Ist das Bündel komprimiert, ändert ein anderer Pfad das ganze Bündel.
#  2. HIP-CUID (__hip_cuid_<id>, im Wirt und im Gerätecode): Clang bildet sie aus Quellpfad + allen Argumenten,
#     also auch aus den absoluten Pfaden der Prefix-Maps. -> feste -cuid je Quelle aus dem relativen Pfad.
#  3. -grecord-command-line würde die Befehlszeile (mit Pfaden) einbetten -> ausdrücklich aus.
# Kein __DATE__/__TIME__ in den Quellen; SOURCE_DATE_EPOCH ist damit nicht nötig.
# Debuggen: gdb "set substitute-path /tobu/engine <engine>" und "set substitute-path /tobu/build <bauordner>".

set(_tobu_repro_src "${CMAKE_CURRENT_SOURCE_DIR}")
set(_tobu_repro_bin "${CMAKE_CURRENT_BINARY_DIR}")
# Reihenfolge: Bauordner zuletzt. Clang >= 17 nimmt die letzte passende Map, ältere die längste; so gewinnt bei
# build/ innerhalb von engine/ in beiden Fällen /tobu/build.
add_compile_options(
  "-ffile-prefix-map=${_tobu_repro_src}=/tobu/engine"
  "-ffile-prefix-map=${_tobu_repro_bin}=/tobu/build"
  -gno-record-gcc-switches)

function(_tobu_repro_cuid)
  get_property(targets DIRECTORY "${_tobu_repro_src}" PROPERTY BUILDSYSTEM_TARGETS)
  foreach(t ${targets})
    get_target_property(srcs ${t} SOURCES)
    if(NOT srcs)
      continue()
    endif()
    foreach(s ${srcs})
      get_filename_component(abs "${s}" ABSOLUTE BASE_DIR "${_tobu_repro_src}")
      file(RELATIVE_PATH rel "${_tobu_repro_src}" "${abs}")
      string(MD5 h "${t}:${rel}")
      string(SUBSTRING "${h}" 0 16 h)
      # Nur für HIP-Übersetzungen (CXX-Dateien bleiben unberührt)
      set_property(SOURCE "${abs}" DIRECTORY "${_tobu_repro_src}" APPEND PROPERTY COMPILE_OPTIONS
        "$<$<COMPILE_LANGUAGE:HIP>:-cuid=${h}>")
    endforeach()
  endforeach()
endfunction()
# Erst am Ende von CMakeLists.txt: dann stehen alle Ziele und ihre Quellen fest.
cmake_language(DEFER CALL _tobu_repro_cuid)
