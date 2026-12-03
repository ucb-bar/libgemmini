#ifndef GPERF_MEASURED_H
#define GPERF_MEASURED_H

// Timing-model latencies measured on RTL simulations of the default 16x16 MX hardware (VCS waveforms and commit traces), and
// the model options. X(section, name, default, meaning); all in cycles unless stated.
#define GPERF_MEASURED(X) \
  /* host core */ \
  X(host, cpi,                      1.0,  "cycles per retired instruction") \
  X(host, fence_cycles,             2,    "fence retire once Gemmini is idle") \
  X(host, rocc_resp_cycles,         4,    "RoCC command with rd: taken -> core resumes") \
  X(host, l1_miss_l2_hit,           10,   "core stall: L1 miss, L2 hit") \
  X(host, l1_miss_dram,             43,   "core stall: L1 miss, L2 miss") \
  X(host, l1_writeback,             4,    "extra stall when the miss evicts a dirty line (estimate)") \
  X(host, lat_load,                 2,    "int load -> dependent instruction") \
  X(host, lat_fp_load,              4,    "FP load -> dependent") \
  X(host, lat_fma,                  4,    "fadd / fmul / fmadd -> dependent") \
  X(host, lat_fp_misc,              3,    "fmv / fcvt / fsgnj / compare -> dependent") \
  X(host, lat_fsqrt,                28,   "fsqrt -> dependent") \
  X(host, lat_fdiv,                 28,   "fdiv -> dependent (assumed = fsqrt)") \
  X(host, lat_mul,                  4,    "int mul -> dependent (assumed)") \
  X(host, lat_div,                  30,   "int div / rem -> dependent (mean)") \
  X(host, br_taken,                 0.7,  "after a taken branch (mean)") \
  X(host, br_not_taken,             1.3,  "after a not-taken branch (mean)") \
  X(host, jal,                      0.7,  "after jal (mean)") \
  X(host, jalr,                     0.4,  "after jalr (mean)") \
  /* command path and mesh */ \
  X(frontend, latency,              5,    "RoCC issue -> LoopMatmul input") \
  X(mesh, issue_latency,            3,    "compute issue -> first A row into the mesh") \
  X(mesh, fill_latency,             0,    "[auto] first A row in -> first output row: 2 * DIM + 1") \
  X(mesh, commit_latency,           0,    "[auto] first A row in -> last accumulator commit: 3 * DIM + 3") \
  X(mesh, drain_extra,              2,    "CONFIG_EX / CONFIG_SCALE_MEM after the mesh drains") \
  X(mesh, lone_preload_cycles,      5,    "a preload with new weights reaching an idle mesh") \
  /* load / store */ \
  X(ld, start_latency,              6,    "a load's last row written -> the next load's first Get") \
  X(ld, completion_lag,             2,    "last spad row written -> RS completion") \
  X(dma, free_latency,              3,    "a Get response -> the next Get when the tracker is full") \
  X(st, completion_lag,             2,    "last acc / spad read issued -> RS completion") \
  X(st, pending_delay,              3,    "store issued -> its banks block vector entries") \
  X(st, pending_tail,               11,   "acc -> spad store: read side done -> its banks free") \
  X(st, spad_write_lead,            4,    "acc -> spad store: read -> bank write") \
  X(st, requant_latency,            4,    "acc read -> requantizer output") \
  X(st, spad_read_interval,         4,    "acc -> spad store: cycles per acc read") \
  X(st, pipe_latency,               12,   "store issued -> first Put") \
  X(st, write_slack,                8,    "Puts still waiting when the next store may start") \
  /* scale / LUT loaders, VPU, SPAD_REQUANT */ \
  X(scale, row_bubble,              1,    "between rows of a 2-D scale load") \
  X(lut, hit_latency,               7,    "LUT loader 8-B Get -> data, L2 hit") \
  X(lut, fixed_cycles,              2,    "per MX_LOAD_LUT besides the Gets") \
  X(vpu, latency,                   5,    "VPU row issue -> its write") \
  X(vpu, bank_conflict_cycles,      1,    "src2 in the same bank as src1") \
  X(sreq, fixed_cycles,             9,    "SPAD_REQUANT start + tail") \
  /* memory system */ \
  X(mem, probe_issue_latency,       5,    "Put / Get accepted -> L2 probe to the L1") \
  X(mem, probe_cycles,              7,    "L1 takes one probe per this many cycles") \
  X(mem, probe_latency,             19,   "probe -> ProbeAckData at the L2") \
  X(mem, probe_put_ack_latency,     7,    "ProbeAckData -> the probed Put's ack") \
  X(mem, l2_hit_latency,            12,   "Get accepted -> data, L2 hit") \
  X(mem, client_hit_latency,        10,   "same, for the scale / LUT loaders") \
  X(mem, l2_miss_detect,            6,    "Get / Put accepted -> L2 request to DRAM") \
  X(mem, l2_partial_fill_to_data,   4,    "sub-line Get miss: fill's first beat -> data") \
  X(mem, l2_fill_to_data,           7,    "fill's last beat -> first data to the requester") \
  X(mem, l2_fill_secondary_first,   38,   "first request queued behind a fill: after the fill lands") \
  X(mem, l2_fill_secondary_next,    10,   "each further queued request") \
  X(mem, l2_put_serial_cycles,      8,    "Puts to one line, one per this many cycles") \
  X(mem, write_ack_latency,         22,   "PutPartial accepted -> ack") \
  X(mem, full_write_ack_latency,    10,   "PutFull accepted -> ack, line not in the L1") \
  X(mem, dram_latency,              24,   "DRAM, unloaded, line slot -> last beat") \
  X(mem, dram_bytes_per_cycle,      8,    "DRAM channel bandwidth (bytes / cycle)") \
  X(mem, dram_refresh_interval,     3900, "cycles between DRAM refreshes (0: none)") \
  X(mem, dram_refresh_cycles,       85,   "DRAM stall per refresh") \
  /* model options */ \
  X(mem, host_tracking,             1,    "CPU memory traffic: 0 none, 1 stores (fast), 2 L1 cache simulation") \
  X(host, icache,                   1,    "host_tracking 2: also simulate the L1 I$") \
  X(host, core_model,               1,    "host_tracking 2 + icache: in-order pipeline model") \
  X(mem, host_l1_start_full,        1,    "the L1 starts full of unseen lines") \
  X(mem, l2_start_full,             1,    "the L2 starts full of clean lines") \
  X(mem, dram_model,                1,    "1: open-row DRAM banks, 0: fixed latency pipe") \
  X(rs, vec_pending_gate,           1,    "vector entries wait on banks with stores in flight")

#endif
