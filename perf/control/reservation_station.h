#ifndef GPERF_RESERVATION_STATION_H
#define GPERF_RESERVATION_STATION_H

#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "perf_config.h"
#include "../sim/event_queue.h"
#include "../sim/types.h"

namespace gperf {

// ld/ex in order, st serial, vec oldest-ready (shared banks, requantizer order); entries wait on older overlapping writes.
struct rs_cmd_t {
  queue_t q = Q_LD;
  span_t a, b, c, d;                         // the rows it reads / writes (c, d: a VPU's src2 / dst2)
  bool config = false;
  std::function<bool()> unit_has_room;       // the unit's command queue can take it
  std::function<void(uint64_t id)> start;    // hand it to the unit; the unit calls complete(id)
  int tag = -1;                              // >= 0: issued by LoopMatmul (for its throttles)
  int vec = 0;                               // vector queue: 1 = VPU_EXEC, 2 = SPAD_REQUANT
  uint32_t read_banks = 0;                   // vector entries: scratchpad banks it reads (one VPU read port each)
  uint32_t sp_banks = 0;                     // vector entries: every scratchpad bank of a, b, c, d (entry_sp_banks)
  // Non-BF16-spad store (shares the requantizer), ordered both ways with SPAD_REQUANT
  bool sr_ordered_store = false;
  bool scale_cfg_act0 = false;               // CONFIG_SCALE_MEM that may read act half 0: after an older SPAD_REQUANT
  bool fp4_sr = false;                       // an FP4 SPAD_REQUANT (rs2[32]): owns the requantizer alone
  const char *what = "";
};

class reservation_station_t {
public:
  reservation_station_t(const config_t &c, event_queue_t &eq);

  bool has_room(queue_t q) const { return order_[q].size() < (size_t)cap_[q]; }
  uint64_t alloc(rs_cmd_t c);
  void complete(uint64_t id);   // at the current cycle
  void kick(queue_t q);         // something changed (a unit took a command, a dependency cleared)

  void on_room(std::function<void()> cb) { room_cb_ = std::move(cb); }
  // Banks with spad-bound store rows in flight (vpu_pending_banks): vector entries touching them wait.
  void on_vec_pending(std::function<uint32_t()> cb) { vec_pending_ = std::move(cb); }
  void on_done(std::function<void(int tag)> cb) { done_cb_ = std::move(cb); }
  void on_trace(std::function<void(const rs_cmd_t &, cycle_t alloc, cycle_t issue, cycle_t done)> cb) {
    trace_cb_ = std::move(cb);
  }

  // An FP4 SPAD_REQUANT is ready to issue; the accumulator side then holds new beats (sr_fp4_hold).
  bool fp4_sr_waiting() const;
  bool idle() const { return ents_.empty(); }
  std::string describe() const;   // live entries per queue, for diagnostics
  cycle_t last_complete() const { return last_complete_; }
  uint64_t allocs() const { return allocs_; }

private:
  struct ent_t {
    rs_cmd_t c;
    bool issued = false;
    int deps = 0;
    std::vector<uint64_t> dependents;
    cycle_t alloc_t = 0, issue_t = 0;
  };
  void try_issue(queue_t q);

  event_queue_t &eq_;
  int cap_[Q_COUNT];
  std::unordered_map<uint64_t, ent_t> ents_;
  std::deque<uint64_t> order_[Q_COUNT];   // live entries, oldest first
  cycle_t last_issue_[Q_COUNT] = {-1, -1, -1, -1};
  bool pending_[Q_COUNT] = {false, false, false, false};
  uint64_t next_id_ = 1, allocs_ = 0;
  cycle_t last_complete_ = 0;
  std::function<void()> room_cb_;
  std::function<uint32_t()> vec_pending_;
  std::function<void(int)> done_cb_;
  std::function<void(const rs_cmd_t &, cycle_t, cycle_t, cycle_t)> trace_cb_;
};

}  // namespace gperf

#endif
