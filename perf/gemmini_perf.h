#ifndef _GEMMINI_PERF_H
#define _GEMMINI_PERF_H

// MX-Gemmini timing model on the RoCC command stream; never reads data, so `perf` and `both` report identical cycles.
// $GEMMINI_MODE: func (default, math only), perf (timing only), both. fence/rdcycle see modelled time; summary to stderr or $GEMMINI_PERF_OUT.

#include <cstdint>
#include <memory>
#include <vector>

class processor_t;
struct insn_desc_t;
namespace gperf { class model_t; }

enum class gemmini_mode_t { FUNC, PERF, BOTH };

class gemmini_perf_t {
public:
  gemmini_perf_t();
  ~gemmini_perf_t();
  void reset();
  gemmini_mode_t mode() const { return mode_; }

  // Called before functional dispatch; true means skip the functional work (perf mode, data-moving command).
  bool on_cmd(processor_t *p, unsigned funct, uint64_t rs1, uint64_t rs2);

  // Start observing the CPU's stores (perf / both, unless mem.host_tracking = 0).
  void attach(processor_t *p);

  // In perf / both: the fence and rdcycle overrides, appended to the extension's instructions.
  static void add_instructions(std::vector<insn_desc_t> &insns);
  // From gemmini_t::get_instructions: add_instructions, and in perf / both create the model and start tracing.
  void on_register(const processor_t &p, std::vector<insn_desc_t> &insns);

private:
  gemmini_mode_t mode_ = gemmini_mode_t::FUNC;
  std::unique_ptr<gperf::model_t> model_;
};

#endif
