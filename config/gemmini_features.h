#ifndef GEMMINI_FEATURES_H
#define GEMMINI_FEATURES_H

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

// Run-time feature set, GEMMINI_CONFIG=fp8+fp4+fp6+lut+vpu (default: all, MxGemminiRocketConfig)
struct gemmini_features_t {
  bool fp8 = true, fp4 = true, fp6 = true, lut = true, vpu = true;

  static gemmini_features_t from_env() {
    gemmini_features_t f;
    const char *e = getenv("GEMMINI_CONFIG");
    if (!e || !*e) return f;
    f.fp8 = f.fp4 = f.fp6 = f.lut = f.vpu = false;
    const std::string s(e);
    for (size_t p = 0; p <= s.size();) {
      const size_t q = std::min(s.find('+', p), s.size());
      const std::string t = s.substr(p, q - p);
      bool *b = t == "fp8" ? &f.fp8 : t == "fp4" ? &f.fp4 : t == "fp6" ? &f.fp6 : t == "lut" ? &f.lut :
                t == "vpu" ? &f.vpu : nullptr;
      if (!b) { fprintf(stderr, "gemmini: GEMMINI_CONFIG=%s: unknown feature '%s' (fp8 fp4 fp6 lut vpu)\n", e, t.c_str()); exit(1); }
      *b = true;
      p = q + 1;
    }
    return f;
  }
};

#endif
