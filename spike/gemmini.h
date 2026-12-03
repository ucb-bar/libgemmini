#ifndef _GEMMINI_H
#define _GEMMINI_H

#include <riscv/extension.h>
#include <riscv/rocc.h>
#include <random>
#include <limits>
#include "gemmini_params.h"
#include "isa.h"
#include "gemmini_config.h"
#include "gemmini_perf.h"

static const uint64_t addr_len = ADDR_LEN; // Number of bits used to address the scratchpad/accumulator
#define LOAD_STATES 3

#ifndef NORM_STAT_IDS
#define NORM_STAT_IDS 4
#endif

// WARNING: If you change this, you must also change the bits in the counter op config register decoding union in gemmini.cc.
#define NUM_COUNTERS 8
#define NUM_EXTERNAL_COUNTERS 6 

#define MAKECUSTOMFN(opcode) custom ## opcode
#define CUSTOMFN(opcode) MAKECUSTOMFN(opcode)

struct gemmini_enums_t
{
  enum Dataflow {OS, WS};
  enum Activation {NONE, RELU, LAYERNORM, IGELU, SOFTMAX};
  enum NormCmd {RESET, SUM, MEAN, VARIANCE, INV_STDDEV, MAX, SUM_EXP, INV_SUM_EXP};
};

// Tr: element / accumulator types (int8_types, bf16_types in gemmini_params.h)
template <class Tr>
struct gemmini_arch_state : gemmini_enums_t
{
  typedef typename Tr::elem_t elem_t;
  typedef typename Tr::acc_t acc_t;
  typedef typename Tr::scale_t scale_t;
  void reset(int dim, int sp_rows, int acc_rows);

  // 32-bit gemmini address space
  uint32_t output_sp_addr;
  uint32_t preload_sp_addr;
  uint16_t preload_cols, preload_rows;
  uint16_t output_cols, output_rows;
  Dataflow mode;
  Activation sys_act;
  Activation acc_act = NONE;   // set by config_mvout; reset() leaves it
  reg_t sys_shift;
  acc_t igelu_qb, igelu_qc;
  acc_t qln2, qln2_inv;
  reg_t load_strides[LOAD_STATES];
  reg_t store_stride;
  uint16_t load_block_strides[LOAD_STATES];
  bool load_shrunks[LOAD_STATES];
  scale_t load_scales[LOAD_STATES];
  uint8_t pixels_per_rows[LOAD_STATES];
  acc_scale_t acc_shift;
  acc_scale_t sys_acc_shift;
  uint16_t c_stride;
  uint16_t a_stride;
  uint8_t pool_stride;
  uint8_t pool_size;
  uint8_t pool_out_dim;
  uint8_t pool_porows;
  uint8_t pool_pocols;
  uint8_t pool_orows;
  uint8_t pool_ocols;
  uint8_t pool_lpad;
  uint8_t pool_upad;
  bool a_transpose;
  bool b_transpose;
  uint16_t loop_ws_I, loop_ws_J, loop_ws_K;
  uint16_t loop_ws_pad_I, loop_ws_pad_J, loop_ws_pad_K;
  uint64_t loop_ws_A, loop_ws_B, loop_ws_D, loop_ws_C;
  uint64_t loop_ws_A_stride, loop_ws_B_stride, loop_ws_D_stride, loop_ws_C_stride;
  uint16_t loop_conv_ws_batch_size, loop_conv_ws_in_row_dim, loop_conv_ws_in_col_dim, loop_conv_ws_in_channels, loop_conv_ws_out_channels;
  uint16_t loop_conv_ws_in_stride, loop_conv_ws_weight_stride, loop_conv_ws_out_stride;
  uint16_t loop_conv_ws_out_row_dim, loop_conv_ws_pool_out_row_dim, loop_conv_ws_out_col_dim, loop_conv_ws_pool_out_col_dim, loop_conv_ws_stride, loop_conv_ws_padding;
  uint16_t loop_conv_ws_kernel_dim, loop_conv_ws_pool_size, loop_conv_ws_pool_stride, loop_conv_ws_pool_padding;
  uint16_t loop_conv_ws_batches, loop_conv_ws_porows, loop_conv_ws_pocols, loop_conv_ws_pochs;
  uint16_t loop_conv_ws_krows, loop_conv_ws_kcols, loop_conv_ws_kchs, loop_conv_ws_lpad;
  uint16_t loop_conv_ws_rpad, loop_conv_ws_upad, loop_conv_ws_dpad, loop_conv_ws_plpad;
  uint16_t loop_conv_ws_prad, loop_conv_ws_pupad, loop_conv_ws_pdpad, loop_conv_ws_orows;
  uint16_t loop_conv_ws_ocols, loop_conv_ws_kernel_dilation;
  uint64_t loop_conv_ws_input, loop_conv_ws_weights, loop_conv_ws_output, loop_conv_ws_bias;

  // Normalization statistics
  uint8_t norm_stat_id = 0;   // set by config_norm; reset() leaves it
  acc_t norm_sum[NORM_STAT_IDS];
  acc_t norm_running_max[NORM_STAT_IDS];
  acc_t norm_max[NORM_STAT_IDS];
  acc_t norm_count[NORM_STAT_IDS];
  acc_t norm_mean[NORM_STAT_IDS];
  acc_scale_t norm_inv_stddev[NORM_STAT_IDS];
  acc_scale_t norm_inv_sum_exp[NORM_STAT_IDS];
  bool norm_reset[NORM_STAT_IDS];

  // Counter
  uint32_t counter_val[NUM_COUNTERS];
  uint32_t counter_snapshot_val[NUM_COUNTERS];
  uint16_t counter_config[NUM_COUNTERS];
  uint32_t counter_external[NUM_EXTERNAL_COUNTERS];
  bool counter_external_flag[NUM_COUNTERS];
  bool snapshot_enable;
  bool op_in_progress;

  bool enable;
  bool resetted = false;

  std::vector<std::vector<elem_t>> spad; // Scratchpad constructed as systolic array rows
  std::vector<std::vector<acc_t>> pe_state; // Stores each PE's internal accumulator state
  std::vector<std::vector<acc_t>> accumulator;

  // cisc state
  reg_t a_addr, b_addr, c_addr, d_addr;
  reg_t m, n, k;
  bool repeating_bias;

  uint8_t mx_act_fmt;
  uint8_t mx_wgt_fmt;
  uint8_t mx_out_fmt;
  uint8_t mx_use_lut;
  uint8_t mx_act_fp6d = 0, mx_wgt_fp6d = 0;   // direct FP6 operand (fmt 1, LUT off): bit0 on, bit1 = E2M3 (alt)
  uint8_t mx_fp8_altfmt;   // config_ex rs1 bit 6: activation (and output) sub-format alt select
  uint8_t mx_wgt_altfmt;   // effective weight sub-format alt = mx_fp8_altfmt ^ rs1 bit 31 (per-operand)
  uint8_t mx_lut_en;       // runtime LUT flag (MX_LOAD_LUT sets, MX_LUT_DISABLE clears, default 0)
  uint8_t mx_lut_a_loaded; // per-operand: an ACTIVATION LUT (sel==1) was loaded -> act is quad (deprojected)
  uint8_t mx_lut_b_loaded; // per-operand: a WEIGHT LUT (sel==0) was loaded -> wgt is quad (deprojected)

  uint64_t mx_scale_dram;
  uint16_t mx_tiles_I, mx_tiles_J, mx_tiles_K;
  uint8_t mx_scale_act_sel, mx_scale_wgt_sel;
  uint16_t mx_sc_ci, mx_sc_cj, mx_sc_ck;   // RTL ScaleFactorMem tile counters (free-running across loops)
  uint16_t mx_lut_update_granularity;

  uint32_t mx_loop_a_spad, mx_loop_b_spad;
  uint32_t mx_loop_c_spad;
  uint8_t  mx_loop_skips;
  bool     mx_loop_spad_marker;
  bool     mx_loop_reuse_tiled;   // LOOP_WS rs2 bit10: deposit requant output block-tiled (operand layout)
  bool     mx_loop_scale_resident; // LOOP_WS rs2 bit11: write requant output act-scales into mx_scale_a_mem (resident, transposed)

  // Native MX DRAM loop: loop-managed scales, the next LoopMatmul slot, per-slot A-scale reuse, BF16 DRAM output.
  bool     mx_scales_used;   // an MX scale load happened -> DRAM LOOP_WS runs the MX model
  uint64_t loop_ws_A_sc, loop_ws_B_sc, loop_ws_A_sc_stride, loop_ws_B_sc_stride;
  uint64_t loop_ws_A_lut, loop_ws_B_lut;   // LOOP_WS_CONFIG_LUTS: this loop's act-in / weight codebooks (0 = none)
  // Mixed-K loop: kmask bit 1 = K-block in the loop's formats, 0 = plain (B from kmix_B, A from akmix_A).
  bool kmix = false, akmix = false;
  uint64_t kmix_B = 0, kmix_B_stride = 0, akmix_A = 0, kmask[2] = {0, 0};
  uint8_t kmix_fp6 = 0, akmix_fp6 = 0;     // rs2[63:62] = {direct, alt}
  uint8_t  mx_loop_slot;
  // LoopMatmul per-slot a_addr_start / b_addr_end (sticky); a DRAM loop with spad id 0 reads A / B there.
  uint32_t mx_slot_a_start[2], mx_slot_b_end[2];
  bool     mx_asc_valid[2];
  uint64_t mx_asc_addr[2], mx_asc_stride[2];
  uint16_t mx_asc_I[2], mx_asc_K[2];
  uint64_t mx_dram_C, mx_dram_C_stride;
  uint32_t mx_dram_rows = 0;   // native DRAM loop: C rows to store (pad_I); 0 = all
  uint8_t mx_lut_kb = 0;       // LOOP_WS rs2[12]: one weight-codebook set per K-block of the loop
  uint32_t mx_lut_kb_cbs = 0;  // codebooks per set (the loop's weight cols >> G)
  bool     mx_dram_out;

  std::vector<uint8_t> mx_scale_a_mem;
  std::vector<uint8_t> mx_scale_b_mem;
  // Layout each scale byte was written in (0 never, 1 single, 2 quad); matmul reads check it matches.
  std::vector<uint8_t> mx_scale_a_tag;
  std::vector<uint8_t> mx_scale_b_tag;
  std::vector<uint16_t> mx_smem;
  // BF16 C an MX loop wrote to the accumulator, row-major from mx_acc_row; acc mvouts read it in the 2x32 layout.
  std::vector<uint16_t> mx_acc_smem;
  bool mx_acc_valid = false, mx_acc_dest = false;
  uint32_t mx_acc_row = 0, mx_acc_M = 0, mx_acc_N = 0;

  // FP6 LUTs: 16 E3M2 codes per row, one byte each: lut_x[lut_idx * 16 + entry].
  std::vector<uint8_t> mx_lut_a;
  std::vector<uint8_t> mx_lut_b;
  std::vector<uint8_t> mx_lut_c;
};

template <class Tr>
class gemmini_t : public extension_t
{
public:
  typedef typename Tr::elem_t elem_t;
  typedef typename Tr::elem_t_bits elem_t_bits;
  typedef typename Tr::elem_dram_t elem_dram_t;
  typedef typename Tr::acc_t acc_t;
  typedef typename Tr::acc_t_bits acc_t_bits;
  typedef typename Tr::scale_t scale_t;
  typedef typename Tr::scale_t_bits scale_t_bits;
  typedef typename Tr::scale_acc_t scale_acc_t;
  typedef acc_t output_t;   // Systolic array output datatype (coming down from PEs, moving into accumulator)
  typedef gemmini_arch_state<Tr> gemmini_state_t;
  static constexpr elem_t elem_t_max = Tr::elem_t_max, elem_t_min = Tr::elem_t_min;

  gemmini_t() : cause(0), aux(0), debug(false) {}
  const char* name() const override { return "gemmini"; }

  reg_t CUSTOMFN(XCUSTOM_ACC)(rocc_insn_t insn, reg_t xs1, reg_t xs2);
  void reset();
  // spike resets each extension with its processor before the program runs: the perf model hooks the CPU's stores
  void reset(processor_t &proc) override { set_processor(&proc); reset(); perf.attach(&proc); }
  void set_processor(processor_t* p) { this->p = p; }

  void mvin(reg_t dram_addr, reg_t sp_addr, int state_id);
  void mvout(reg_t dram_addr, reg_t sp_addr);
  void preload(reg_t bd_addr, reg_t c_addr);
  void config(reg_t rs1, reg_t rs2);
  void compute(reg_t a_addr, reg_t bd_addr, bool preload);
  void compute_cisc();
  reg_t counter_operation(reg_t rs1);

  void loop_ws(reg_t rs1, reg_t rs2);
  void loop_ws_config_bounds(reg_t rs1, reg_t rs2);
  void loop_ws_config_addrs_AB(reg_t rs1, reg_t rs2);
  void loop_ws_config_addrs_DC(reg_t rs1, reg_t rs2);
  void loop_ws_config_strides_AB(reg_t rs1, reg_t rs2);
  void loop_ws_config_strides_DC(reg_t rs1, reg_t rs2);

  void mvout_spad(reg_t rs1, reg_t rs2);
  void loop_ws_config_spad_AB(reg_t rs1, reg_t rs2);
  void loop_ws_config_spad_C(reg_t rs1, reg_t rs2);
  void mxquant_config_mvout(reg_t rs1, reg_t rs2);
  void mx_load_scales(reg_t rs1, reg_t rs2);
  // operand throughput as the RTL derives it: quad iff FP6/FP4, E5M2 or LUT
  bool mx_act_quad() const;
  bool mx_wgt_quad() const;
  void mx_scale_tag(bool wgt, size_t off, size_t n);           // bytes [off, off+n) written in the live layout
  uint8_t mx_scale_rd(bool wgt, size_t off);                    // a matmul's read of one scale byte (checked)
  void vpu_exec(reg_t rs1, reg_t rs2);
  void spad_requant(reg_t rs1, reg_t rs2);
  void mx_read_smem(reg_t rs1, reg_t rs2);
  void mx_load_lut(reg_t rs1, reg_t rs2);
  void mx_loop_ws_spad(reg_t rs1, reg_t rs2);
  bool mx_mvout_acc(reg_t dram_addr, uint32_t row, size_t rows, size_t cols);
  void mx_loop_ws_dram(reg_t rs1, reg_t rs2);
  void mx_loop_ws_dram_kmix(reg_t rs1, reg_t rs2);
  void mx_loop_managed_scales(uint16_t I, uint16_t J, uint16_t K, reg_t TWa, reg_t TWb, uint8_t slot);
  void mx_loop_managed_luts(uint16_t I, uint16_t J);
  void loop_ws_config_scales(reg_t rs1, reg_t rs2);
  void loop_ws_config_scale_strides(reg_t rs1, reg_t rs2);

  void loop_conv_ws(reg_t rs1, reg_t rs2);
  void loop_conv_ws_config_1(reg_t rs1, reg_t rs2);
  void loop_conv_ws_config_2(reg_t rs1, reg_t rs2);
  void loop_conv_ws_config_3(reg_t rs1, reg_t rs2);
  void loop_conv_ws_config_4(reg_t rs1, reg_t rs2);
  void loop_conv_ws_config_5(reg_t rs1, reg_t rs2);
  void loop_conv_ws_config_6(reg_t rs1, reg_t rs2);

  virtual std::vector<insn_desc_t> get_instructions(const processor_t &p) override;
  virtual std::vector<disasm_insn_t*> get_disasms(const processor_t *p) override;

private:
  gemmini_state_t gemmini_state;
  gemmini_perf_t perf;   // timing model (gemmini_perf.h); mode from $GEMMINI_MODE
  gemmini_config_t cfg;
  // mesh and memory geometry, from the config
  int dim = 0;                    // mesh rows = cols
  int sp_rows = 0;                // scratchpad rows (power of 2)
  int acc_rows = 0;               // accumulator rows
  int max_block_len = 0;          // DIM-wide blocks per spad mvin: MAX_BYTES / spad row bytes
  int max_block_len_acc = 0;      // per acc mvin: MAX_BYTES / acc row bytes
  int vpu_lanes = 0;              // BF16 lanes per spad row
  unsigned spad_ra_f = 14;          // VPU / requant spad row-address field width (RTL VpuCmd.fieldW)
  std::vector<std::array<int, 2>> mesh_prod, mesh_acc;   // per mesh row {exp, frac}
  void require(bool feature, const std::string &what);
  void require_format(int side, unsigned f);
  void require_formats();
  reg_t cause;
  reg_t aux;
  processor_t* p;

  bool debug;
  elem_t apply_activation(elem_t value, enum gemmini_enums_t::Activation act);
  elem_t apply_activation_sys(elem_t value);
  elem_t apply_activation_acc(elem_t value);
  acc_t apply_pre_activation_acc(acc_t value);
  bool apply_norm(const acc_t * x, size_t len, enum gemmini_enums_t::NormCmd cmd);

  enum gemmini_enums_t::NormCmd non_terminating_norm_cmd(enum gemmini_enums_t::NormCmd cmd);

  elem_t mvin_scale(elem_t value, scale_t scale);
  acc_t mvin_scale_acc(acc_t value, scale_acc_t scale);

  elem_t acc_scale(acc_t value, acc_scale_t acc);
  elem_t sys_shift(output_t value, unsigned int shift);

  template <class T>
  T read_from_dram(reg_t addr);

  template <class T>
  std::vector<std::vector<T>> *
  read_matrix_from_dram(reg_t addr, reg_t rows, reg_t cols, 
                        bool zeroable, bool repeating_bias);

  template <class T>
  void write_to_dram(reg_t addr, T data);

  elem_t elem_t_bits_to_elem_t(elem_t_bits x);
  elem_t_bits elem_t_to_elem_t_bits(elem_t x);
  acc_t acc_t_bits_to_acc_t(acc_t_bits x);
  acc_t_bits acc_t_to_acc_t_bits(acc_t x);

  scale_t_bits scale_t_to_scale_t_bits(scale_t scale);
  scale_t scale_t_bits_to_scale_t(scale_t_bits bits);

  acc_scale_t_bits acc_scale_t_to_acc_scale_t_bits(acc_scale_t scale);
  acc_scale_t acc_scale_t_bits_to_acc_scale_t(acc_scale_t_bits bits);

  void counter_increment(unsigned int counter_id);
  void counter_increment_random();
};

#endif
