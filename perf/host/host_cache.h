#ifndef GPERF_HOST_CACHE_H
#define GPERF_HOST_CACHE_H

#include <cstddef>
#include <cstdint>

#include <riscv/cachesim.h>   // spike's cache model, used as installed (libriscv.so exports it)

namespace gperf {

// A CPU L1 cache (mem.host_tracking 2) on spike's cache_sim_t; hit/miss only, Gemmini probes can read and change it.
class host_cache_t : public cache_sim_t {
public:
  enum result_t { HIT = 0, MISS = 1, MISS_WRITEBACK = 2 };   // MISS_WRITEBACK: the victim is dirty

  host_cache_t(size_t sets, size_t ways, size_t line, const char *name)
      : cache_sim_t(sets, ways, line, name), line_(line) {}
  ~host_cache_t() override {}

  // A CPU access to the line holding addr (a store dirties it; a miss allocates, write-allocate).
  result_t touch(uint64_t addr, bool store) {
    uint64_t *way = check_tag(addr);
    if (way) {
      if (store) *way |= DIRTY;
      return HIT;
    }
    store ? misses_w_++ : misses_r_++;
    const uint64_t victim = victimize(addr);
    if (store) *check_tag(addr) |= DIRTY;
    if ((victim & (VALID | DIRTY)) == (VALID | DIRTY)) { writebacks_++; return MISS_WRITEBACK; }
    return MISS;
  }
  // Does the L1 hold the line (and is it dirty, i.e. held with write permission)?
  bool holds(uint64_t addr, bool *dirty) {
    uint64_t *way = check_tag(addr);
    if (dirty) *dirty = way && (*way & DIRTY);
    return way != nullptr;
  }
  void drop(uint64_t addr) { if (uint64_t *w = check_tag(addr)) *w = 0; }            // probed to N
  void clean(uint64_t addr) { if (uint64_t *w = check_tag(addr)) *w &= ~DIRTY; }     // probed to B (data back)

  size_t line_bytes() const { return line_; }
  uint64_t misses() const { return misses_r_ + misses_w_; }
  uint64_t writebacks() const { return writebacks_; }

private:
  size_t line_;
  uint64_t misses_r_ = 0, misses_w_ = 0, writebacks_ = 0;
};

}  // namespace gperf

#endif
