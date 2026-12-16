// HIP-Attrappe nur für test_crash.cpp (ohne GPU): die Namen, die crash.hpp braucht.
#pragma once
#include <cstddef>
enum hipError_t { hipSuccess = 0, hipErrorOutOfMemory = 2, hipErrorLaunchFailure = 719 };
enum hipMemcpyKind { hipMemcpyHostToDevice = 1 };
using hipStream_t = void*;
using hipMemPool_t = void*;
inline const char* hipGetErrorString(hipError_t e) { return e == hipErrorOutOfMemory ? "out of memory" : "launch failure"; }
inline hipError_t hipMemGetInfo(std::size_t* f, std::size_t* t) { *f = *t = 1 << 30; return hipSuccess; }
