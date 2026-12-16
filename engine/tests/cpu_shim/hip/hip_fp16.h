// tobu (TOB-71): siehe hip_runtime.h daneben. Werte bleiben F32 (der Test prüft Rechenweg und Adressen, nicht Rundung).
#pragma once
struct __half {
  float v;
};
inline float __half2float(__half h) { return h.v; }
inline __half __float2half(float f) { return {f}; }
