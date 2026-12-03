#ifndef GPERF_TRACE_H
#define GPERF_TRACE_H

#include <cstdio>

#include "types.h"

namespace gperf {

// Event trace ($GEMMINI_PERF_TRACE): ev,<kind>,<cycle> for get/sget/lget/put bus grants, tile starts, and rdcycle reads.
inline FILE *&trace_file() {
  static FILE *f = nullptr;
  return f;
}
inline void trace_ev(const char *kind, cycle_t t) {
  if (FILE *f = trace_file()) fprintf(f, "ev,%s,%lld\n", kind, (long long)t);
}
// l2fill / l2wb: an L2 fill / dirty write-back, with the line's byte address
inline void trace_ev_addr(const char *kind, cycle_t t, unsigned long long addr) {
  if (FILE *f = trace_file()) fprintf(f, "ev,%s,%lld,%llx\n", kind, (long long)t, addr);
}

}  // namespace gperf

#endif
