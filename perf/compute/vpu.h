#ifndef GPERF_VPU_H
#define GPERF_VPU_H

#include <cstdint>
#include <vector>

#include "../memory/scratchpad.h"
#include "perf_config.h"
#include "../sim/event_queue.h"
#include "../sim/types.h"
#include "../control/reservation_station.h"

namespace gperf {

// vpu.units BF16 vector engines; a unit takes a command once drained, reads one row per cycle, writes vpu.latency cycles later.
class vpu_t {
public:
  vpu_t(const config_t &c, event_queue_t &eq, scratchpad_t &sp, reservation_station_t &rs);

  struct cmd_t { uint32_t src1, src2, dst, dst2, rows, rlen; int op; bool bcast; };
  static cmd_t decode(uint64_t rs1, uint64_t rs2, unsigned f);   // f: row-address field width (ra_field_bits)
  static bool uses_src2(int op);
  static uint32_t dst_rows(const cmd_t &c);
  static uint32_t src2_rows(const cmd_t &c);
  static uint32_t groups(const cmd_t &c);   // logical rows

  bool has_room() const;
  void accept(uint64_t rs_id, cmd_t c);

  uint64_t commands() const { return cmds_; }

private:
  event_queue_t &eq_;
  scratchpad_t &sp_;
  reservation_station_t &rs_;
  cycle_t latency_;
  std::vector<bool> busy_;
  uint64_t cmds_ = 0;
};

}  // namespace gperf

#endif
