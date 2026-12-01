#ifndef GPERF_HOST_H
#define GPERF_HOST_H

#include <cstdint>

#include "perf_config.h"
#include "sim/types.h"

namespace gperf {

// The core's clock: retired instructions x host.cpi plus stall cycles (Gemmini back-pressure, fences, L1 misses).
class host_t {
public:
  explicit host_t(const config_t &c) : cpi_(c.host_cpi) {}

  cycle_t now(uint64_t instret) const { return (cycle_t)(instret * cpi_) + stall_; }
  // The core cannot proceed before t (its next instruction retires at t).
  void wait_until(uint64_t instret, cycle_t t) {
    const cycle_t n = now(instret);
    if (t > n) stall_ += t - n;
  }
  cycle_t stall_cycles() const { return stall_; }
  void add_stall(cycle_t c) { stall_ += c; }   // the core stalled c cycles (an L1 miss, mem.host_tracking 2)

private:
  double cpi_;
  cycle_t stall_ = 0;
};

}  // namespace gperf

#endif
