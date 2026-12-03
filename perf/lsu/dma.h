#ifndef GPERF_DMA_H
#define GPERF_DMA_H

#include <cstdint>
#include <deque>
#include <unordered_map>

#include "perf_config.h"
#include "../sim/event_queue.h"
#include "../memory/memory_system.h"
#include "../memory/scratchpad.h"
#include "../sim/types.h"

namespace gperf {

// StreamReader + BeatMerger: in-order Gets (dma.gets_per_cycle, dma.max_in_flight), merged in order into the bank write port.
class dma_reader_t {
public:
  dma_reader_t(const config_t &c, event_queue_t &eq, memory_system_t &mem, scratchpad_t &sp);

  // Read `rows` rows of `row_bytes` at addr, addr+stride, ... into the scratchpad at `spad_row`; done(t) when all land.
  void submit(uint64_t addr, uint32_t rows, uint32_t row_bytes, uint64_t stride, uint32_t spad_row, done_t done);

  uint64_t gets() const { return gets_; }
  uint64_t bytes() const { return bytes_; }
  double mean_latency() const { return gets_ ? (double)lat_sum_ / (double)gets_ : 0; }   // Get accepted -> data

private:
  struct get_t { uint64_t addr; uint32_t useful, spad_row; uint64_t job; cycle_t back = NEVER; cycle_t sent = 0; bool packed = false; };
  void try_issue();
  void pack(uint64_t seq);

  event_queue_t &eq_;
  memory_system_t &mem_;
  scratchpad_t &sp_;
  uint32_t get_bytes_, max_in_flight_, row_bytes_per_cycle_;
  uint64_t lat_sum_ = 0;
  cycle_t interval_;
  std::deque<get_t> to_issue_, issued_;   // issued_: in request order
  uint64_t base_seq_ = 0, next_job_ = 0;
  std::unordered_map<uint64_t, done_t> jobs_;
  std::unordered_map<uint64_t, uint32_t> job_left_;   // Gets of the job not yet written
  cycle_t free_lat_;
  uint32_t in_flight_ = 0;
  cycle_t next_issue_ = 0;
  bool issue_pending_ = false;
  uint64_t gets_ = 0, bytes_ = 0;
};

// StreamWriter: Puts in submission order, one per cycle at most, at most dma.max_puts_in_flight outstanding.
class dma_writer_t {
public:
  dma_writer_t(const config_t &c, event_queue_t &eq, memory_system_t &mem);

  // Rows ready from `earliest`, one per `cycles_per_row`; done(t) when all Puts ack, issued(t) when all but `slack` are accepted.
  void submit(uint64_t addr, uint32_t rows, uint32_t row_bytes, uint64_t stride, cycle_t earliest,
              double cycles_per_row, done_t done, done_t issued = nullptr, uint32_t slack = 0);

  uint64_t puts() const { return puts_; }

private:
  struct put_t { uint64_t addr; uint32_t bytes; cycle_t ready; uint64_t job; bool fire; };   // fire: the job's issued()
  struct job_t { uint64_t left; done_t done; cycle_t last_ack; done_t issued; };
  void try_issue();

  event_queue_t &eq_;
  memory_system_t &mem_;
  uint32_t put_bytes_, max_in_flight_;
  std::deque<put_t> to_issue_;
  std::unordered_map<uint64_t, job_t> jobs_;
  uint64_t next_job_ = 0;
  uint32_t in_flight_ = 0;
  cycle_t next_issue_ = 0;
  bool issue_pending_ = false;
  uint64_t puts_ = 0;
};

}  // namespace gperf

#endif
