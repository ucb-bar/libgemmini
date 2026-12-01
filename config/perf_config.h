#ifndef GPERF_CONFIG_H
#define GPERF_CONFIG_H

// Timing-model hardware configuration (defaults: MxGemminiRocketConfig); measured latencies are in perf_measured.h.
// Adjusted by DIM and the GEMMINI_CONFIG file, then GEMMINI_PERF_SET="sec.name=v,..."; [auto] = 0 is derived from DIM.

#include <cstdio>
#include <string>
#include <vector>

#include "perf_measured.h"

#ifdef GEMMINI_DIM
#define GPERF_DEFAULT_DIM GEMMINI_DIM
#else
#define GPERF_DEFAULT_DIM 16
#endif

// X(section, name, default, meaning)
#define GPERF_CONFIG(X) \
  /* host (Rocket, WithNHugeCores) */ \
  X(host, l1d_sets,                 64,   "L1 D$ sets") \
  X(host, l1d_ways,                 8,    "L1 D$ ways") \
  X(host, l1i_sets,                 64,   "L1 I$ sets") \
  X(host, l1i_ways,                 8,    "L1 I$ ways") \
  /* command path */ \
  X(frontend, depth,                10,   "commands buffered between the core and LoopMatmul") \
  X(loop, concurrent_loops,         2,    "LoopMatmul loop slots") \
  X(loop, max_block_len,            0,    "[auto] DIM-wide blocks per loop-issued mvin: dma.get_bytes / spad row bytes") \
  X(loop, max_ld_outstanding,       8,    "loop-issued loads in the RS") \
  X(loop, max_ex_outstanding,       16,   "loop-issued ex commands in the RS") \
  X(loop, max_st_outstanding,       4,    "loop-issued stores in the RS") \
  X(rs, ld_entries,                 32,   "RS load entries (8 without the VPU)") \
  X(rs, ex_entries,                 16,   "RS execute entries") \
  X(rs, st_entries,                 4,    "RS store entries") \
  X(rs, vec_entries,                16,   "RS vector (VPU / SPAD_REQUANT) entries") \
  /* mesh and memories */ \
  X(mesh, dim,                      GPERF_DEFAULT_DIM, "mesh rows = cols; must match the kernel build") \
  X(mesh, elem_bytes,               1,    "scratchpad bytes per element") \
  X(mesh, min_rows,                 4,    "minimum rows per mesh request") \
  X(ex, queue_length,               8,    "ExecuteController command queue") \
  X(spad, banks,                    4,    "scratchpad banks") \
  X(spad, capacity_kib,             256,  "scratchpad capacity") \
  X(spad, bank_rows,                0,    "[auto] rows per bank: capacity / (banks * spad row bytes)") \
  X(acc, banks,                     2,    "accumulator banks (1 at DIM != 16)") \
  X(acc, capacity_kib,              64,   "accumulator capacity") \
  X(acc, bank_rows,                 0,    "[auto] accumulator rows per bank") \
  X(acc, total_rows,                0,    "[auto] accumulator rows: capacity * 8 / (64 * DIM)") \
  /* load / store / DMA */ \
  X(ld, queue_length,               8,    "LoadController command queue") \
  X(ld, cmds_in_flight,             3,    "mvins the load tracker overlaps") \
  X(dma, get_bytes,                 64,   "bytes per TileLink Get (dma_maxbytes)") \
  X(dma, gets_per_cycle,            1,    "Gets issued per cycle") \
  X(dma, max_in_flight,             32,   "outstanding Gets (max_in_flight_mem_reqs)") \
  X(dma, spad_write_bytes_per_cycle,0,    "[auto] one spad row per cycle") \
  X(dma, put_bytes,                 64,   "bytes per TileLink Put") \
  X(dma, max_puts_in_flight,        32,   "outstanding Puts") \
  X(st, queue_length,               2,    "StoreController command queue") \
  X(st, elems_per_acc_read,         0,    "[auto] output elements per accumulator read: 2 * max(DIM, 16)") \
  /* MX scale loader and VPU */ \
  X(mx, block,                      32,   "elements per E8M0 scale block") \
  X(scale, start_q,                 4,    "MX_LOAD_SCALES commands queued in the loader") \
  X(scale, slots,                   8,    "scale-loader outstanding Gets") \
  X(scale, get_bytes,               64,   "largest scale-loader Get") \
  X(scale, bytes_per_cycle,         8,    "scale-loader retire rate") \
  X(vpu, units,                     2,    "VPU units (0 without the VPU)") \
  X(vpu, rows_per_cycle,            1,    "scratchpad rows per cycle per VPU unit") \
  X(sreq, cycles_per_block,         0,    "[auto] SPAD_REQUANT cycles per 32-element block: 64 / spad row bytes") \
  /* memory system: L2 (InclusiveCache), DRAM (DDR3 DRAMSim2), bus */ \
  X(mem, line_bytes,                64,   "cache line") \
  X(mem, bus_bytes,                 64,   "system-bus beat (WithSystemBusWidth / 8)") \
  X(mem, l2_kib,                    512,  "L2 capacity") \
  X(mem, l2_ways,                   8,    "L2 ways, random replacement (0: fully associative LRU)") \
  X(mem, host_l1_kib,               32,   "CPU L1 D$ for mem.host_tracking 1") \
  X(mem, host_l1_ways,              8,    "its ways") \
  X(mem, host_l1_random,            1,    "its replacement: 1 random, 0 LRU") \
  X(mem, dram_banks,                8,    "DRAM banks") \
  X(mem, dram_lines_per_row,        256,  "lines per DRAM row") \
  X(mem, dram_row_miss_cycles,      15,   "tRP + tRCD") \
  X(mem, dram_rc_cycles,            26,   "tRC") \
  X(mem, dram_max_reads,            0,    "DRAM reads outstanding (0: unlimited)")

#define GPERF_PARAMS(X) GPERF_CONFIG(X) GPERF_MEASURED(X)

namespace gperf {

struct config_t {
#define GPERF_FIELD(sec, name, def, doc) double sec##_##name = def;
  GPERF_PARAMS(GPERF_FIELD)
#undef GPERF_FIELD
  std::string name = "default";       // config name
  std::vector<std::string> derived;   // [auto] parameters finalize() filled in

  static config_t from_env();          // GEMMINI_CONFIG, GEMMINI_PERF_SET, GEMMINI_PERF_DUMP_CONFIG
  bool set(const std::string &dotted_name, double value);
  void finalize();
  void dump(FILE *f) const;
  double spad_row_bytes() const { return mesh_dim * mesh_elem_bytes; }
};

// VPU_EXEC / SPAD_REQUANT row-address field width: 15 bits above 16384 scratchpad rows, else 14
inline unsigned ra_field_bits(const config_t &c) { return c.spad_banks * c.spad_bank_rows > 16384 ? 15u : 14u; }

}  // namespace gperf

#endif
