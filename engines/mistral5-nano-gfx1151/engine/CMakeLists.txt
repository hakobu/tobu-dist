# tobu-nemochonk: Self-contained C++20/HIP engine for Mistral 5 Nano (NemoChonk 95B-A7B) on gfx1151.
cmake_minimum_required(VERSION 3.24)
set(CMAKE_HIP_ARCHITECTURES gfx1151 CACHE STRING "HIP architecture")
project(tobu_nemochonk LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(hip REQUIRED)
find_package(hipblas REQUIRED)
find_package(Threads REQUIRED)

add_library(nemo_core STATIC src/gguf.cpp)
target_include_directories(nemo_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_executable(test_cpu_parity tests/test_cpu_parity.cpp)
target_link_libraries(test_cpu_parity PRIVATE nemo_core)

add_executable(tobu-mistral5-nano
  src/main.cpp
  src/engine.cpp
  src/kernels.hip.cpp
  src/vision.hip.cpp
)
set_source_files_properties(src/kernels.hip.cpp src/vision.hip.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(tobu-mistral5-nano PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(tobu-mistral5-nano PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
  $<$<COMPILE_LANGUAGE:HIP>:-O3;-mno-wavefrontsize64;-fno-math-errno;-fno-trapping-math;-ffp-contract=fast;-Wno-unused-command-line-argument>
)
target_link_libraries(tobu-mistral5-nano PRIVATE nemo_core hip::host roc::hipblas Threads::Threads)
