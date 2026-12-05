#include "gemmini.h"
#include "mx_fp_math.h"
#include "../../gemmini-rocc-tests/mx/include/vpu_ref.h"   // bit-exact VPU reference (shared with the tests)
#include <riscv/mmu.h>
#include <riscv/trap.h>
#include <stdexcept>
#include <iostream>
#include <assert.h>
#include <math.h>
#include <cfloat>
#include <array>
#include <vector>
#include <cfenv>
#include <cstring>

using namespace std;

// one model for all hardware: GEMMINI_PARAMS's type picks the element types, its dim and memory sizes are read at reset
static extension_t *make_gemmini() {
  if (gemmini_config_t::get().bf16) return new gemmini_t<bf16_types>;
  return new gemmini_t<int8_types>;
}
REGISTER_EXTENSION(gemmini, make_gemmini)     // master's name
REGISTER_EXTENSION(mxgemmini, make_gemmini)

#define dprintf(...) { if (p->get_log_commits_enabled()) printf(__VA_ARGS__); }

// BF16 baseline: RNE float -> BF16 keeping -0 and quieting NaNs, as hardfloat RecFNToRecFN (unlike mx::f32_to_bf16_rne).
static uint16_t f32_to_bf16_bits(float x) {
  uint32_t u;
  memcpy(&u, &x, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x7FFFFFu)) return (uint16_t)((u >> 16) | 0x40);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1)) >> 16);
}

static float bf16_bits_to_f32(uint16_t b) {
  const uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

static float round_to_bf16(float x) { return bf16_bits_to_f32(f32_to_bf16_bits(x)); }

// One mesh PE: a*b + c rounded once to BF16 (hardfloat MulAddRecFN, RNE); exact product + round-to-odd sum match it.
static float bf16_fma(float a, float b, float c) {
  const int mode = fegetround();
  fesetround(FE_TOWARDZERO);
  feclearexcept(FE_INEXACT);
  volatile double s = (double)a * (double)b + (double)c;
  double sd = s;
  if (fetestexcept(FE_INEXACT)) {
    uint64_t u;
    memcpy(&u, &sd, sizeof(u));
    u |= 1;
    memcpy(&sd, &u, sizeof(u));
  }
  feclearexcept(FE_INEXACT);
  volatile float f = (float)sd;
  float sf = f;
  if (fetestexcept(FE_INEXACT)) {
    uint32_t u;
    memcpy(&u, &sf, sizeof(u));
    u |= 1;
    memcpy(&sf, &u, sizeof(u));
  }
  fesetround(mode);
  return round_to_bf16(sf);
}

template <class Tr>
void gemmini_arch_state<Tr>::reset(int dim, int sp_rows, int acc_rows)
{
  enable = true;
  // mode = OS;
  // sys_act = NONE;
  // acc_act = NONE;
  // sys_shift = 0;
  // output_sp_addr = 0;
  // load_stride = DIM * sizeof(elem_t);
  // store_stride = DIM * sizeof(elem_t);
  // pool_stride = 0;
  // load_shrunk = false;

  spad.clear();
  spad.resize(sp_rows, std::vector<elem_t>(dim, 0));

  pe_state.clear();
  pe_state.resize(dim, std::vector<acc_t>(dim));

  accumulator.clear();
  accumulator.resize(acc_rows, std::vector<acc_t>(dim, 0));

  // cisc reset
  a_addr = b_addr = c_addr = d_addr = 0;
  m = n = k = 0;
  repeating_bias = false;

  // Norm reset
  for (int i = 0; i < NORM_STAT_IDS; i++) norm_reset[i] = true;

  // Dummy counter reset
  snapshot_enable = false;
  op_in_progress = false;

  mx_act_fmt = 0;
  mx_wgt_fmt = 0;
  mx_out_fmt = 0;
  mx_use_lut = 0;
  mx_lut_en = 0;   // set by MX_LOAD_LUT, cleared by MX_LUT_DISABLE
  mx_lut_a_loaded = 0; mx_lut_b_loaded = 0;   // per-operand quad flags
  mx_fp8_altfmt = mx_wgt_altfmt = 0;
  mx_scale_dram = 0;
  mx_tiles_I = mx_tiles_J = mx_tiles_K = 0;
  mx_scale_act_sel = mx_scale_wgt_sel = 0;
  mx_sc_ci = mx_sc_cj = mx_sc_ck = 0;
  mx_lut_update_granularity = 0;
  mx_loop_a_spad = mx_loop_b_spad = mx_loop_c_spad = 0;
  mx_loop_skips = 0;
  mx_loop_spad_marker = false;
  mx_loop_reuse_tiled = false;
  mx_loop_scale_resident = false;
  mx_scales_used = false;
  loop_ws_A_sc = loop_ws_B_sc = loop_ws_A_sc_stride = loop_ws_B_sc_stride = 0;
  loop_ws_A_lut = loop_ws_B_lut = 0;
  mx_loop_slot = 0;
  for (int i = 0; i < 2; i++) {
    mx_slot_a_start[i] = (uint32_t)(i * sp_rows / 2);
    mx_slot_b_end[i] = (uint32_t)((i + 1) * sp_rows / 2);
  }
  mx_asc_valid[0] = mx_asc_valid[1] = false;
  mx_dram_C = mx_dram_C_stride = 0;
  mx_dram_out = false;
  mx_scale_a_mem.clear(); mx_scale_a_mem.resize(8192, 0x7f);
  mx_scale_b_mem.clear(); mx_scale_b_mem.resize(8192, 0x7f);
  mx_scale_a_tag.assign(8192, 0);
  mx_scale_b_tag.assign(8192, 0);
  mx_smem.clear(); mx_smem.resize(sp_rows * 16, 0);
  mx_lut_a.clear(); mx_lut_a.resize(2048 * 16, 0);
  mx_lut_b.clear(); mx_lut_b.resize(2048 * 16, 0);
  mx_lut_c.clear(); mx_lut_c.resize(2048 * 16, 0);

  resetted = true;

  printf("Gemmini extension configured with:\n");
  printf("    dim = %u\n", dim);
}

template <class Tr>
void gemmini_t<Tr>::reset() {
  cfg = gemmini_config_t::get();
  dim = cfg.dim;
  const int elem_bytes = sizeof(elem_dram_t);
  acc_rows = Tr::bf16 ? 64 * 1024 / (dim * 4) : 1024;   // BF16: 64 KB FP32 accumulator
  // DIM <= 8: the tests place b_base at 32768 rows, so the scratchpad must be at least that big
  sp_rows = 4 * (dim <= 8 ? 8192 : 4096);
  // a params file's memories: scratchpad rows of DIM elements, accumulator rows of DIM 8-byte (MX) / FP32 (BF16) values
  if (cfg.spad_kib) sp_rows = cfg.spad_kib * 1024 / (dim * elem_bytes);
  if (cfg.acc_kib) acc_rows = cfg.acc_kib * 1024 / (dim * (Tr::bf16 ? 4 : 8));
  if ((sp_rows & (sp_rows - 1)) || (acc_rows & (acc_rows - 1))) {
    fprintf(stderr, "gemmini: %s: spad_kib / acc_kib give %d spad / %d acc rows, not powers of 2\n", cfg.where().c_str(),
            sp_rows, acc_rows);
    exit(1);
  }
  max_block_len = MAX_BYTES / (dim * elem_bytes);
  max_block_len_acc = MAX_BYTES / (dim * 4);
  vpu_lanes = dim * elem_bytes / 2;
  // max(14, log2 spad rows); a BF16 spad has 256 KB / (2*DIM) <= 16384 rows
  spad_ra_f = !Tr::bf16 && sp_rows > 16384 ? 15 : 14;
  if (!cfg.precision.empty() && (int)cfg.precision.size() != dim) {
    fprintf(stderr, "gemmini: %s: mesh_precision needs %d rows\n", cfg.where().c_str(), dim); exit(1);
  }
  mesh_prod.assign(dim, {0, 0}); mesh_acc.assign(dim, {0, 0});
  default_mesh_precision(Tr::bf16, dim, mesh_prod.data(), mesh_acc.data());
  for (size_t r = 0; r < cfg.precision.size(); r++) {
    mesh_prod[r][0] = cfg.precision[r][0]; mesh_prod[r][1] = cfg.precision[r][1];
    mesh_acc[r][0] = cfg.precision[r][2]; mesh_acc[r][1] = cfg.precision[r][3];
  }
  gemmini_state.reset(dim, sp_rows, acc_rows);
  perf.reset();
}

template <class Tr>
void gemmini_t<Tr>::require(bool feature, const std::string &what) {
  if (!feature) { fprintf(stderr, "gemmini: %s is not enabled in %s\n", what.c_str(), cfg.where().c_str()); exit(1); }
}

// exact MX format: fmt 0 = E4M3 / E5M2, 1 = E3M2 / E2M3, 2 = FP4; alt picks the second
static unsigned mx_format(unsigned fmt, bool alt) {
  return fmt == 3 ? 0 : fmt == 2 ? F_FP4 : fmt == 1 ? (alt ? F_E2M3 : F_E3M2) : (alt ? F_E5M2 : F_E4M3);
}
static int mx_sig_width(unsigned f) { return f == F_FP4 ? 2 : f & (F_E3M2 | F_E5M2) ? 3 : 4; }
static const char *mx_format_name(unsigned f) { return mx_format_names[__builtin_ctz(f)]; }

static const char *const mx_side[] = {"act", "wgt"};

template <class Tr>
void gemmini_t<Tr>::require_format(int side, unsigned f) {
  require(cfg.formats[side] & f, std::string(mx_side[side]) + " format " + mx_format_name(f));
}

// PE mode the RTL picks (mxgen requiredPEMode, quad-single build): significand widths of the operands as held (direct
// FP6 runs as E4M3-single) and whether each runs 2 per lane (LUT enable from MX_LOAD_LUT sel / loop LUTs, cleared by
// MX_LUT_DISABLE; FP6 / E5M2 through the LUT)
static int mx_pe_mode(int sa, int sw, bool la, bool lw) {
  if (sa == 4 && sw == 4) return la && lw ? 9 : la ? 12 : lw ? 13 : 8;
  if (la && sa == 4 && (sw == 2 || sw == 3)) return 10;
  if (lw && sw == 4 && (sa == 2 || sa == 3)) return 11;
  return (sa - 2) * 3 + (sw - 2);   // modes 0-8 by (act, wgt) significand width
}

// operands of the MX matmul about to run: formats per side, 2-per-lane LUT operands against dual_throughput, and
// the PE mode against asym
template <class Tr>
void gemmini_t<Tr>::require_formats() {
  const auto &st = gemmini_state;
  struct op_t { unsigned f = 0, held = 0; bool dual = false; };   // format, format as held by the PE, 2 per lane via LUT
  op_t ops[2][2];   // [act, wgt][loop operand, K-mix plain block]
  for (int w = 0; w < 2; w++) {
    const uint8_t fp6d = w ? st.mx_wgt_fp6d : st.mx_act_fp6d, fmt = w ? st.mx_wgt_fmt : st.mx_act_fmt;
    const bool alt = w ? st.mx_wgt_altfmt : st.mx_fp8_altfmt;
    const bool lut = (w ? st.mx_lut_b_loaded : st.mx_lut_a_loaded) || (w ? st.loop_ws_B_lut : st.loop_ws_A_lut) != 0;
    op_t &o = ops[w][0];
    o.f = fp6d ? mx_format(1, fp6d & 2) : mx_format(fmt, alt);
    o.held = fp6d ? F_E4M3 : o.f;
    o.dual = fmt != 2 && (fmt != 0 || alt || lut);   // RTL MxCmdMode.quad; FP4 is 2 per lane without a LUT
    if (w ? st.kmix : st.akmix) {   // plain K-blocks: E4M3-single or direct FP6, 1 per lane
      const uint8_t k6 = w ? st.kmix_fp6 : st.akmix_fp6;
      ops[w][1].f = (k6 & 2) ? mx_format(1, k6 & 1) : F_E4M3;
      ops[w][1].held = F_E4M3;
    }
    for (const op_t &x : ops[w]) if (x.f) require_format(w, x.f);
  }
  auto name = [](const op_t &x) { return std::string(mx_format_name(x.f)) + (x.dual ? " x2" : ""); };
  for (int k = 0; k < 2; k++) {   // K-blocks pair act and weight of the same kind
    if (k && !ops[0][1].f && !ops[1][1].f) break;
    const op_t &a = ops[0][k].f ? ops[0][k] : ops[0][0], &b = ops[1][k].f ? ops[1][k] : ops[1][0];
    if (!a.f || !b.f) continue;
    const int m = mx_pe_mode(mx_sig_width(a.held), mx_sig_width(b.held), a.dual, b.dual);
    const std::string mode = ", PE mode " + std::to_string(m) + ")";
    for (int w = 0; w < 2; w++) {
      const op_t &x = w ? b : a;
      if (x.dual) require(cfg.dual[w] & x.f, std::string(mx_side[w]) + " dual_throughput " + mx_format_name(x.f) + " (" +
                          name(a) + " x " + name(b) + mode);
    }
    if (m != 0 && m != 4 && m != 8 && m != 9)
      require(cfg.asym, "feature asym (" + name(a) + " x " + name(b) + mode);
  }
}

template <class Tr>
template <class T>
T gemmini_t<Tr>::read_from_dram(reg_t addr) {
  T value = 0;
  for (size_t byte_idx = 0; byte_idx < sizeof(T); ++byte_idx) {
    value |= p->get_mmu()->load<uint8_t>(addr + byte_idx) << (byte_idx*8);
  }
  return value;
}

template <class T>
std::vector<std::vector<T>> *
matrix_zeroes(reg_t rows, reg_t cols) {
  return new std::vector<std::vector<T>>(rows, std::vector<T>(cols, 0));
}

template <class Tr>
template <class T>
std::vector<std::vector<T>> *
gemmini_t<Tr>::read_matrix_from_dram(reg_t addr, reg_t rows, reg_t cols,
                                  bool zeroable, bool repeating_bias) {
  // Read and return Matrix of size `rows*cols` from address `addr` in main
  // memory

  // Initialize to all zeroes
  auto result = matrix_zeroes<T>(rows, cols);

  // if an input matrix is at addr 0, it is NULL, so don't do anything with
  // it only the D matrix is zeroable; the A, B matrices must be valid
  if(addr == 0) {
    if(zeroable) {
      return result;
    }
    printf("ERROR: non-zeroable matrix given address zero!\n");
    exit(1);
  }

  // Load from memory
  for (size_t i = 0; i < rows; i++) {
    auto ii = repeating_bias ? 0 : i;
    auto const dram_row_addr = addr + ii*sizeof(T)*cols;
    for (size_t j = 0; j < cols; j++) {
      auto const dram_byte_addr = dram_row_addr + j*sizeof(T);
      if constexpr (Tr::is_float) {
        result->at(i).at(j) = elem_t_bits_to_elem_t(gemmini_t::read_from_dram<elem_t_bits>(dram_byte_addr));
      } else {
        result->at(i).at(j) = gemmini_t::read_from_dram<elem_t>(dram_byte_addr);
      }
    }
  }
  return result;
}

template <class Tr>
template <class T>
void gemmini_t<Tr>::write_to_dram(reg_t addr, T data) {
  for (size_t byte_idx = 0; byte_idx < sizeof(T); ++byte_idx) {
    p->get_mmu()->store<uint8_t>(addr + byte_idx, (data >> (byte_idx*8)) & 0xFF);
  }
}

// Move a gemmini block from DRAM at dram_addr (byte addr) to
// the scratchpad/accumulator at sp_addr (gemmini-row addressed)
template <class Tr>
void gemmini_t<Tr>::mvin(reg_t dram_addr, reg_t sp_addr, int state_id) {
  bool const accumulator = (sp_addr >> 31) & 0x1;
  bool const accumulate = (sp_addr >> 30) & 0x1;
  auto const base_row_addr = (sp_addr & 0x1FFFFFFF); // Strip accumulator addressing bits [31:29]
  auto const cols = (sp_addr >> addr_len) & 0xFFFF;
  auto const rows = (sp_addr >> (addr_len + 16)) & 0xFFFF;

  bool is_zeros = dram_addr == 0;

  auto const load_stride = gemmini_state.load_strides[state_id];
  auto const load_block_stride = gemmini_state.load_block_strides[state_id];
  auto const load_shrunk = gemmini_state.load_shrunks[state_id];
#if defined(HAS_MVIN_SCALE) || defined(HAS_MVIN_ACC_SCALE)
  auto const load_scale = gemmini_state.load_scales[state_id];
#endif
  auto const pixels_per_row = gemmini_state.pixels_per_rows[state_id];

  dprintf("GEMMINI: mvin - 0x%02lx cols and 0x%02lx rows from 0x%08lx to addr 0x%08lx\n", cols, rows, dram_addr, sp_addr & 0xFFFFFFFF);

  for (size_t row = 0; row < rows; ++row) {
    auto const dram_row_addr = dram_addr + row*load_stride;

    for (size_t col = 0; col < cols; ++col) {
      const size_t block = col / dim;
      const size_t spad_col = col % dim;
      const size_t spad_row = base_row_addr + row + block*load_block_stride;

      for (size_t pixel = 0; pixel < pixels_per_row && pixel <= spad_row; pixel++) {

        if (accumulator) {
            auto const dram_byte_addr = dram_row_addr + col *
              (load_shrunk ? sizeof(elem_dram_t) : sizeof(acc_t));

            acc_t value;
            if (is_zeros) {
              value = 0;
            } else if (!load_shrunk) {
              if constexpr (Tr::is_float) {
                value = acc_t_bits_to_acc_t(read_from_dram<acc_t_bits>(dram_byte_addr));
              } else {
                value = read_from_dram<acc_t>(dram_byte_addr);
              }

              value = mvin_scale_acc(value, load_scale);
            } else {
              if constexpr (Tr::is_float) {
                value = elem_t_bits_to_elem_t(read_from_dram<elem_t_bits>(dram_byte_addr));
              } else {
                value = read_from_dram<elem_t>(dram_byte_addr);
              }

#ifdef HAS_MVIN_SCALE
              value = mvin_scale(value, load_scale);
#endif
            }

            if (accumulate) {
              gemmini_state.accumulator.at(spad_row - pixel).at(spad_col + pixel*cols) += value;
            } else {
              gemmini_state.accumulator.at(spad_row - pixel).at(spad_col + pixel*cols) = value;
            }

            if constexpr (Tr::is_float) {
              dprintf("%f ", gemmini_state.accumulator.at(spad_row).at(spad_col));
            } else {
              dprintf("%d ", gemmini_state.accumulator.at(spad_row).at(spad_col));
            }
        } else {
            auto const dram_byte_addr = dram_row_addr + col*sizeof(elem_dram_t);

            elem_t value;
            if (is_zeros) {
              value = 0;
            } else {
              if constexpr (Tr::is_float) {
                value = elem_t_bits_to_elem_t(read_from_dram<elem_t_bits>(dram_byte_addr));
              } else {
                value = read_from_dram<elem_t>(dram_byte_addr);
              }

#ifdef HAS_MVIN_SCALE
              value = mvin_scale(value, load_scale);
#endif
              if constexpr (Tr::bf16) {
                value = round_to_bf16(value);   // the spad holds BF16
              }
            }

            gemmini_state.spad.at(spad_row - pixel).at(spad_col + pixel * cols) = value;

            if constexpr (Tr::is_float) {
              dprintf("%f ", gemmini_state.spad.at(spad_row).at(spad_col));
            } else {
              dprintf("%d ", gemmini_state.spad.at(spad_row).at(spad_col));
            }
        }
      }
    }
    dprintf("\n");
  }
}

template <class Tr>
void gemmini_t<Tr>::mvout(reg_t dram_addr, reg_t sp_addr) {
  bool const accumulator = (sp_addr >> 31) & 0x1;
  bool const full = (sp_addr >> 29) & 0x1;
  auto const norm_cmd = static_cast<gemmini_enums_t::NormCmd>((sp_addr >> 26) & 0x7);
  auto const base_row_addr = (sp_addr & 0x3FFFFFF); // Strip accumulator addressing bits [31:26]
  auto const cols = (sp_addr >> addr_len) & 0xFFFF;
  auto const rows = (sp_addr >> (addr_len + 16)) & 0xFFFF;

  const int block_stride = dim;

  dprintf("GEMMINI: mvout - 0x%02lx cols and 0x%02lx rows from 0x%08lx to addr 0x%08lx\n", cols, rows, sp_addr, dram_addr);

  if (accumulator && mx_mvout_acc(dram_addr, (uint32_t)base_row_addr, rows, cols)) return;

  if (gemmini_state.pool_stride == 0) {
    for (size_t i = 0; i < rows; ++i) {
      auto const dram_row_addr = dram_addr + i*gemmini_state.store_stride;

      bool should_write = true;
      for (size_t j = 0; j < cols; j += dim) {
        const size_t block = j / dim;
        const size_t spad_row = base_row_addr + block*block_stride + i;
        const size_t len = cols - j > dim ? dim : cols - j;

        const bool is_last = j + dim >= cols;
        const auto n_cmd = is_last ? norm_cmd : non_terminating_norm_cmd(norm_cmd);

        // norm is accumulator-only; spad mvouts of large MX outputs can address rows past acc_rows
        if (accumulator) {
          should_write = apply_norm(
              &gemmini_state.accumulator.at(spad_row).at(0),
              len, n_cmd);
        }
      }

      if (!should_write)
        continue;

      for (size_t j = 0; j < cols; ++j) {
        const size_t block = j / dim;
        const size_t spad_col = j % dim;
        const size_t spad_row = base_row_addr + block*block_stride + i;

        if (accumulator) { // Apply shift and activation when moving out of accumulator
          acc_t acc_value = gemmini_state.accumulator.at(spad_row).at(spad_col);
          acc_value = apply_pre_activation_acc(acc_value);

          auto shifted = acc_scale(acc_value, gemmini_state.acc_shift);
          elem_t activated = apply_activation_acc(shifted); // Activation is always applied in either WS/OS mode

          auto const sizeof_output = full ? sizeof(acc_t) : sizeof(elem_dram_t);

          auto const dram_byte_addr = dram_row_addr + j*sizeof_output;
          if constexpr (Tr::is_float) {
            if (full) {
              write_to_dram<acc_t_bits>(dram_byte_addr, acc_t_to_acc_t_bits(acc_value));
              dprintf("%f ", acc_value);
            } else {
              write_to_dram<elem_t_bits>(dram_byte_addr, elem_t_to_elem_t_bits(activated));
              dprintf("%f ", activated);
            }
          } else {
            if (full) {
              write_to_dram<acc_t>(dram_byte_addr, acc_value);
              dprintf("%d ", acc_value);
            } else {
              write_to_dram<elem_t>(dram_byte_addr, activated);
              dprintf("%d ", activated);
            }
          }

        } else { // Scratchpad, write to DRAM directly
          auto const dram_byte_addr = dram_row_addr + j*sizeof(elem_dram_t);
          elem_t value = gemmini_state.spad.at(spad_row).at(spad_col);

          if constexpr (Tr::is_float) {
            write_to_dram<elem_t_bits>(dram_byte_addr, elem_t_to_elem_t_bits(value));
            dprintf("%f ", value);
          } else {
            write_to_dram<elem_t>(dram_byte_addr, value);
            dprintf("%d ", value);
          }
        }
      }
      dprintf("\n");
    }

  } else {

    // Perform pooling
    auto const pool_stride = gemmini_state.pool_stride;
    auto const pool_size = gemmini_state.pool_size;
    auto const pool_out_dim = gemmini_state.pool_out_dim;
    auto const porows = gemmini_state.pool_porows;
    auto const pocols = gemmini_state.pool_pocols;
    auto const orows = gemmini_state.pool_orows;
    auto const ocols = gemmini_state.pool_ocols;
    auto const plpad = gemmini_state.pool_lpad;
    auto const pupad = gemmini_state.pool_upad;
    auto const channels = cols;

    for (int porow = 0; porow < porows; porow++) {
      for (int pocol = 0; pocol < pocols; pocol++) {
        for (int poch = 0; poch < (int)channels; poch++) {
          elem_t value = elem_t_min;

          for (int wrow = 0; wrow < pool_size; wrow++) {
            for (int wcol = 0; wcol < pool_size; wcol++) {

              const int orow = porow * pool_stride + wrow - pupad;
              const int ocol = pocol * pool_stride + wcol - plpad;

              const int row_addr = base_row_addr + orow*ocols + ocol;

              elem_t elem;

              if (orow < 0 || ocol < 0 || orow >= orows || ocol >= ocols) {
                elem = 0;
              } else if (accumulator) {
                acc_t acc_value = gemmini_state.accumulator.at(row_addr).at(poch);
                auto shifted = acc_scale(acc_value, gemmini_state.acc_shift);
                elem = apply_activation_acc(shifted); // Activation is always applied in either WS/OS mode
              } else {
                elem = gemmini_state.spad.at(row_addr).at(poch);
              }

              if (elem > value) {
                value = elem;
              }
            }
          }

          auto const dram_byte_addr = dram_addr + (porow * pool_out_dim + pocol) * gemmini_state.store_stride + poch * sizeof(elem_dram_t);

          if constexpr (Tr::is_float) {
            write_to_dram<elem_t_bits>(dram_byte_addr, elem_t_to_elem_t_bits(value));
          } else {
            write_to_dram<elem_t>(dram_byte_addr, value);
          }
        }
      }
    }
  }
}

template <class Tr>
void gemmini_t<Tr>::preload(reg_t bd_addr, reg_t c_addr) {
  // TODO: rename these state variables
  gemmini_state.preload_sp_addr = static_cast<uint32_t>(bd_addr & 0xFFFFFFFF);
  gemmini_state.output_sp_addr = static_cast<uint32_t>(c_addr & 0xFFFFFFFF);

  gemmini_state.preload_cols = (bd_addr >> addr_len) & 0xFFFF;
  gemmini_state.preload_rows = (bd_addr >> (addr_len + 16)) & 0xFFFF;
  gemmini_state.output_cols = (c_addr >> addr_len) & 0xFFFF;
  gemmini_state.output_rows = (c_addr >> (addr_len + 16)) & 0xFFFF;

  dprintf("GEMMINI: preload - scratchpad output addr = 0x%08x, scratchpad preload addr = 0x%08x\n",
            gemmini_state.output_sp_addr, gemmini_state.preload_sp_addr);
}

template <class Tr>
void gemmini_t<Tr>::config(reg_t rs1, reg_t rs2) {
  if ((rs1 & 0b11) == 0) { // rs1[1:0] == 2'b00, config_ex, configure execute pipeline
    gemmini_enums_t::Dataflow new_mode;
    gemmini_enums_t::Activation new_act;
    reg_t new_sys_shift, new_sys_acc_shift, new_c_stride, new_a_stride, new_a_transpose, new_b_transpose;

    auto rs1_2 = (rs1 >> 2) & 0b1; // extract rs1[2], 0 = output stationary, 1 = weight stationary
    if (rs1_2 == 0) {
      new_mode = gemmini_enums_t::OS;
    } else {
      new_mode = gemmini_enums_t::WS;
    }

    auto rs1_4_3 = (rs1 >> 3) & 0b11; // extract rs1[4:3], 0 = no activation, 1 = ReLU, 2 = ReLU6
    if (rs1_4_3 == 0) {
      if (static_cast<int>(gemmini_state.acc_act) != 4) {
        new_act = gemmini_enums_t::NONE;
      } else {
        new_act = gemmini_enums_t::SOFTMAX;
      }
    } else if (rs1_4_3 == 1) {
      new_act = gemmini_enums_t::RELU;
    } else if (rs1_4_3 == 2) {
      new_act = gemmini_enums_t::LAYERNORM;
    } else if (rs1_4_3 == 3) {
      new_act = gemmini_enums_t::IGELU;
    } else {
      assert(false);
    }

    new_sys_shift = (rs2) & 0xFFFFFFFF;
    new_sys_acc_shift = (rs1 >> 32) & 0xFFFFFFFF;
    new_c_stride = (rs2 >> 48) & 0xFFFF;
    new_a_stride = (rs1 >> 16) & 0xFFFF;
    new_a_transpose = (rs1 >> 8) & 0x1;
    new_b_transpose = (rs1 >> 9) & 0x1;

    const bool set_only_strides = (rs1 >> 7) & 0x1;

    dprintf("GEMMINI: config_ex - set dataflow mode from %d to %d\n", gemmini_state.mode, new_mode);
    dprintf("GEMMINI: config_ex - set activation function from %d to %d\n", gemmini_state.sys_act, new_act);
    dprintf("GEMMINI: config_ex - set sys_shift from %lu to %lu\n", gemmini_state.sys_shift, new_sys_shift);

    // assert(new_acc_shift >= 0 && new_acc_shift < sizeof(acc_t)*8);
    assert(new_sys_shift >= 0 && new_sys_shift < sizeof(output_t)*8);

    if (!set_only_strides) {
      gemmini_state.mode = new_mode;
      gemmini_state.sys_act = new_act;
      gemmini_state.sys_shift = new_sys_shift;
      gemmini_state.sys_acc_shift = new_sys_acc_shift;
      gemmini_state.a_transpose = new_a_transpose;
      gemmini_state.b_transpose = new_b_transpose;
    }

    gemmini_state.c_stride = new_c_stride;
    gemmini_state.a_stride = new_a_stride;

    if (!set_only_strides) {
      gemmini_state.mx_use_lut = (rs1 >> 5) & 0x1;
      gemmini_state.mx_fp8_altfmt = (rs1 >> 6) & 0x1;   // activation (and output) sub-format alt select
      // Per-operand weight altfmt: rs1 bit 31 XORs the activation altfmt (0 = same sub-format, default).
      gemmini_state.mx_wgt_altfmt = ((rs1 >> 6) & 0x1) ^ ((rs1 >> 31) & 0x1);
      gemmini_state.mx_act_fmt = (rs1 >> 10) & 0x3;
      gemmini_state.mx_wgt_fmt = (rs1 >> 12) & 0x3;
      // direct FP6 (fmt 1, uselut = 0): one 6-bit E3M2/E2M3 code per byte, run on the E4M3-single path
      const bool ul = gemmini_state.mx_use_lut;
      gemmini_state.mx_act_fp6d = (gemmini_state.mx_act_fmt == 1 && !ul) ? (1 | (gemmini_state.mx_fp8_altfmt << 1)) : 0;
      gemmini_state.mx_wgt_fp6d = (gemmini_state.mx_wgt_fmt == 1 && !ul) ? (1 | (gemmini_state.mx_wgt_altfmt << 1)) : 0;
      if (gemmini_state.mx_act_fp6d) { gemmini_state.mx_act_fmt = 0; gemmini_state.mx_fp8_altfmt = 0; }
      if (gemmini_state.mx_wgt_fp6d) { gemmini_state.mx_wgt_fmt = 0; gemmini_state.mx_wgt_altfmt = 0; }
      gemmini_state.mx_out_fmt = (rs1 >> 14) & 0x3;
      const bool fp6 = gemmini_state.mx_act_fp6d || gemmini_state.mx_wgt_fp6d || gemmini_state.mx_act_fmt == 1 ||
                       gemmini_state.mx_wgt_fmt == 1 || gemmini_state.mx_out_fmt == 1;
      if (gemmini_state.mx_act_fp6d) require_format(0, mx_format(1, gemmini_state.mx_act_fp6d & 2));
      if (gemmini_state.mx_wgt_fp6d) require_format(1, mx_format(1, gemmini_state.mx_wgt_fp6d & 2));
      if (gemmini_state.mx_act_fmt == 1) require_format(0, mx_format(1, gemmini_state.mx_fp8_altfmt));
      if (gemmini_state.mx_wgt_fmt == 1) require_format(1, mx_format(1, gemmini_state.mx_wgt_altfmt));
      if (gemmini_state.mx_out_fmt == 1) {   // requant output: in either operand list
        const unsigned f = mx_format(1, (rs1 >> 6) & 1);
        require((cfg.formats[0] | cfg.formats[1]) & f, std::string("format ") + mx_format_name(f));
      }
      if (fp6 && ul) require(cfg.lut, "feature lut (quad-rate FP6)");
    }

    assert(!(new_mode == gemmini_enums_t::OS && !new_a_transpose && new_b_transpose) && !(new_mode == gemmini_enums_t::WS && new_a_transpose && new_b_transpose));

  } else if ((rs1 & 0b11) == 1) { // rs1[1:0] == 2'b01, config_mvin, configure load pipeline
    const int state_id = (rs1 >> 3) & 0x3;
    dprintf("GEMMINI: config_mvin - set load stride from %lu to %lu\n", gemmini_state.load_strides[state_id], rs2);
    gemmini_state.load_strides[state_id] = rs2;
    gemmini_state.load_block_strides[state_id] = (rs1 >> 16) & 0xFFFF;
#if defined(HAS_MVIN_SCALE) || defined(HAS_MVIN_ACC_SCALE)
    dprintf("GEMMINI: config_mvin - set load scale from %lu to %lu\n", gemmini_state.load_scales[state_id], scale_t_bits_to_scale_t(rs1 >> 32));
    {
      const uint32_t _sbits = (uint32_t)(rs1 >> 32);
      gemmini_state.load_scales[state_id] = (_sbits == 0) ? (scale_t)1.0f : scale_t_bits_to_scale_t(_sbits);
    }
    gemmini_state.load_shrunks[state_id] = (rs1 >> 2) & 1;
#endif
    gemmini_state.pixels_per_rows[state_id] = (rs1 >> 8) & 0xFF;

    if (gemmini_state.pixels_per_rows[state_id] == 0)
      gemmini_state.pixels_per_rows[state_id] = 1;

#ifndef HAS_FIRST_LAYER_OPTIMIZATIONS
    assert(gemmini_state.pixels_per_rows[state_id] <= 1, "If Gemmini is built without first-layer optimizations, then 'pixels_per_rows' cannot be larger than 1\n");
#endif
  } else if ((rs1 & 0b11) == 2) { // rs1[1:0] == 2'b10, config_mvout, configure store pipeline
    dprintf("GEMMINI: config_mvout - set store stride from %lu to %lu\n", gemmini_state.store_stride, rs2 & 0xFFFFFFFF);
    gemmini_state.store_stride = rs2 & 0xFFFFFFFF;

    gemmini_enums_t::Activation new_act;
    auto rs1_3_2 = (rs1 >> 2) & 0b11; // extract rs1[3:2], 0 = no activation, 1 = ReLU, 2 = ReLU6
    if (rs1_3_2 == 0) {
      if (static_cast<int>(gemmini_state.acc_act) != 4) {
        new_act = gemmini_enums_t::NONE;
      } else {
        new_act = gemmini_enums_t::SOFTMAX;
      }
    } else if (rs1_3_2 == 1) {
      new_act = gemmini_enums_t::RELU;
    } else if (rs1_3_2 == 2) {
      new_act = gemmini_enums_t::LAYERNORM;
    } else if (rs1_3_2 == 3) {
      new_act = gemmini_enums_t::IGELU;
    } else {
      assert(false);
    }
    gemmini_state.acc_act = new_act;

    auto new_acc_shift = (rs2 >> 32) & 0xFFFFFFFF;
    gemmini_state.acc_shift = acc_scale_t_bits_to_acc_scale_t(new_acc_shift);

    gemmini_state.pool_stride = (rs1 >> 4) & 0x3;
    gemmini_state.pool_size = (rs1 >> 6) & 0x3;
    gemmini_state.pool_upad = (rs1 >> 8) & 0x3;
    gemmini_state.pool_lpad = (rs1 >> 10) & 0x3;
    gemmini_state.pool_out_dim = (rs1 >> 24) & 0xFF;
    gemmini_state.pool_porows = (rs1 >> 32) & 0xFF;
    gemmini_state.pool_pocols = (rs1 >> 40) & 0xFF;
    gemmini_state.pool_orows = (rs1 >> 48) & 0xFF;
    gemmini_state.pool_ocols = (rs1 >> 56) & 0xFF;

    if (gemmini_state.pool_stride == 0) {
        dprintf("GEMMINI: config_mvout - no pooling\n");
    } else {
        dprintf("GEMMINI: config_mvout - set pool_stride to %u\n", gemmini_state.pool_stride);
        dprintf("GEMMINI: config_mvout - set pool_size to %u\n", gemmini_state.pool_size);
        dprintf("GEMMINI: config_mvout - set pool_upad to %u\n", gemmini_state.pool_upad);
        dprintf("GEMMINI: config_mvout - set pool_lpad to %u\n", gemmini_state.pool_lpad);
        dprintf("GEMMINI: config_mvout - set pool_out_dim to %u\n", gemmini_state.pool_out_dim);
        dprintf("GEMMINI: config_mvout - set pool_porows to %u\n", gemmini_state.pool_porows);
        dprintf("GEMMINI: config_mvout - set pool_pocols to %u\n", gemmini_state.pool_pocols);
        dprintf("GEMMINI: config_mvout - set pool_orows to %u\n", gemmini_state.pool_orows);
        dprintf("GEMMINI: config_mvout - set pool_ocols to %u\n", gemmini_state.pool_ocols);
        dprintf("GEMMINI: config_mvout - rs1 is %llx\n", rs1);
    }
  } else if ((rs1 & 0b11) == 3) { // rs1[1:0] == 2'b11, config_norm, configure norm pipeline
    gemmini_state.norm_stat_id = (rs1 >> 8) & 0xFF;
    if (!((rs1 >> 17) & 1)) { // set stat_id only
      gemmini_state.igelu_qb = rs2 & 0xFFFFFFFF;
      gemmini_state.igelu_qc = (rs2 >> 32) & 0xFFFFFFFF;

      auto act_msb = (rs1 >> 16) & 0x1;
      gemmini_state.acc_act = static_cast<gemmini_enums_t::Activation>((act_msb << 2) | static_cast<int>(gemmini_state.acc_act));
      assert(static_cast<int>(gemmini_state.acc_act) <= 4);

      if ((rs1 >> 18) & 1) { // q const type = 1
        gemmini_state.qln2_inv = (rs1 >> 32) & 0xFFFFFFFF;
      } else {
        gemmini_state.qln2 = (rs1 >> 32) & 0xFFFFFFFF;
      }
    }
  }
}

template <class Tr>
void gemmini_t<Tr>::compute(reg_t a_addr, reg_t bd_addr, bool preload) {
  auto a_addr_real = static_cast<uint32_t>(a_addr & 0xFFFFFFFF);
  auto bd_addr_real = static_cast<uint32_t>(bd_addr & 0xFFFFFFFF);

  const uint16_t a_cols = (a_addr >> addr_len) & 0xFFFF;
  const uint16_t a_rows = (a_addr >> (addr_len + 16)) & 0xFFFF;

  const uint16_t bd_cols = (bd_addr >> addr_len) & 0xFFFF;
  const uint16_t bd_rows = (bd_addr >> (addr_len + 16)) & 0xFFFF;

  dprintf("GEMMINI: compute - preload = %d, scratchpad A addr = 0x%08x,"
           "scratchpad B addr 0x%08x\n", preload, a_addr_real, bd_addr_real);

  // Preload
  if (preload) {
    dprintf("GEMMINI: compute - PEs after preloading:\n");
    for (size_t i = 0; i < dim; i++) {
      for (size_t j = 0; j < dim; j++) {
        // TODO: Handle preloads from accumulator, values are shifted and activated before preload
        if (~gemmini_state.preload_sp_addr != 0) {
          assert(((gemmini_state.preload_sp_addr >> 30) & 0b11) == 0); // Preloads from accumulator not supported
        }

        bool preload_tranpose = (gemmini_state.mode == gemmini_enums_t::WS) &&
          gemmini_state.b_transpose;
        size_t r = preload_tranpose ? j : i;
        size_t c = preload_tranpose ? i : j;

        // In OS mode, pe_state stores the accumulator values
        // In WS mode, pe_state stores the persistent weight matrix
        if (i < gemmini_state.preload_rows && j < gemmini_state.preload_cols) {
          auto preload_value = (~gemmini_state.preload_sp_addr == 0) ? 0 :
                  gemmini_state.spad.at(gemmini_state.preload_sp_addr + r).at(c);
          gemmini_state.pe_state.at(i).at(j) = preload_value;
        } else {
          gemmini_state.pe_state.at(i).at(j) = 0;
        }

        if constexpr (Tr::is_float) {
          dprintf("%f ", gemmini_state.pe_state.at(i).at(j));
        } else {
          dprintf("%d ", gemmini_state.pe_state.at(i).at(j));
        }
      }
      dprintf("\n");
    }
  }

  // Compute
  // For OS, accumulate the PE results internally in pe_state
  // For WS, allocate a new results array which won't affect pe_state, seed the results array with the bias (D) matrix
  auto results = std::vector<std::vector<acc_t>>(dim, std::vector<acc_t>(dim));
  for (size_t i = 0; i < dim; ++i) {
    for (size_t j = 0; j < dim; ++j) {
      if (i < bd_rows && j < bd_cols) {
        results.at(i).at(j) = (~bd_addr_real == 0) ? 0 : gemmini_state.spad.at(bd_addr_real + i).at(j);
      } else {
        results.at(i).at(j) = 0;
      }
    }
  }

  for (size_t i = 0; i < dim; ++i) {
    for (size_t j = 0; j < dim; ++j) {
      for (size_t k = 0; k < dim; ++k) {
        elem_t a;
        if (~a_addr_real != 0) {
            const size_t r = gemmini_state.a_stride * (gemmini_state.a_transpose ? k : i);
            const size_t c = gemmini_state.a_transpose ? i : k;

            a = i < a_rows && k < a_cols ? gemmini_state.spad.at(a_addr_real + r).at(c) : 0;
        }

        if (gemmini_state.mode == gemmini_enums_t::WS) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
          if constexpr (Tr::bf16) {
            // partial sum moves down PE rows k = 0..DIM-1, rounded to BF16 at each
            results.at(i).at(j) = bf16_fma(a, gemmini_state.pe_state.at(k).at(j), results.at(i).at(j));
          } else {
            results.at(i).at(j) += a * gemmini_state.pe_state.at(k).at(j);
          }
#pragma GCC diagnostic pop
        } else {
          elem_t b = 0;
          if (~bd_addr_real != 0) {
            const size_t r = gemmini_state.b_transpose ? j : k;
            const size_t c = gemmini_state.b_transpose ? k : j;

            b = k < bd_rows && j < bd_cols ? gemmini_state.spad.at(bd_addr_real + r).at(c) : 0;
          }

          gemmini_state.pe_state.at(i).at(j) += a * b;
        }
      }
    }
  }

  dprintf("GEMMINI: compute - PEs after matmul:\n");
  for (size_t i = 0; i < dim; ++i) {
    for (size_t j = 0; j < dim; ++j) {
      if constexpr (Tr::is_float) {
        dprintf("%f ", gemmini_state.pe_state.at(i).at(j));
      } else {
        dprintf("%d ", gemmini_state.pe_state.at(i).at(j));
      }
    }
    dprintf("\n");
  }

  // Write results
  if (~gemmini_state.output_sp_addr != 0) {
    bool const acc = (gemmini_state.output_sp_addr >> 31) & 0x1;
    bool const acc_accum = (gemmini_state.output_sp_addr >> 30) & 0x1;
    auto const base_sp_addr = gemmini_state.output_sp_addr & 0x1FFFFFFF;
    dprintf("GEMMINI: compute - writing results to addr 0x%08x, :\n", gemmini_state.output_sp_addr);

    for (size_t i = 0; i < gemmini_state.output_rows; ++i) {
      for (size_t j = 0; j < gemmini_state.output_cols; ++j) {
        acc_t value = gemmini_state.mode == gemmini_enums_t::OS ? gemmini_state.pe_state.at(i).at(j) : results.at(i).at(j);
        if (acc) {
          output_t shifted = gemmini_state.mode == gemmini_enums_t::OS ?
                  sys_shift(value, gemmini_state.sys_shift) :
                  sys_shift(value, 0);

          if (acc_accum) {
            gemmini_state.accumulator.at(base_sp_addr + gemmini_state.c_stride * i).at(j) += value;
          } else { // Overwrite
            gemmini_state.accumulator.at(base_sp_addr + gemmini_state.c_stride * i).at(j) = value;
          }

          if constexpr (Tr::is_float) {
            dprintf("%f ", gemmini_state.accumulator.at(base_sp_addr + gemmini_state.c_stride * i).at(j));
          } else {
            dprintf("%d ", gemmini_state.accumulator.at(base_sp_addr + gemmini_state.c_stride * i).at(j));
          }
        } else { // Move to scratchpad, apply activation along the way
          elem_t shifted = gemmini_state.mode == gemmini_enums_t::OS ?
                             sys_shift(value, gemmini_state.sys_shift) :
                             sys_shift(value, 0);
          elem_t activated = apply_activation_sys(shifted);
          gemmini_state.spad.at(base_sp_addr + gemmini_state.c_stride * i).at(j) = activated;
          if constexpr (Tr::is_float) {
            dprintf("%f ", gemmini_state.spad.at(base_sp_addr + gemmini_state.c_stride * i).at(j));
          } else {
            dprintf("%d ", gemmini_state.spad.at(base_sp_addr + gemmini_state.c_stride * i).at(j));
          }
        }
      }
      dprintf("\n");
    }
  }
}

template <class Tr>
void gemmini_t<Tr>::loop_ws(reg_t rs1, reg_t rs2) {
  const bool ex_accumulate = rs1 & 1;
  const bool full_C = (rs1 >> 1) & 1;
  const bool low_D = (rs1 >> 2) & 1;
  const uint8_t act = (rs1 >> 8) & 0x7;
  const bool a_transpose = rs2 & 1;
  const bool b_transpose = (rs2 >> 1) & 1;
  uint8_t a_spad_id = (rs1 >> 18) & 0b11;
  uint8_t b_spad_id = (rs1 >> 16) & 0b11;
  const bool is_resadd = (rs2 >> 2) & 1;

  const uint16_t I = gemmini_state.loop_ws_I;
  const uint16_t J = gemmini_state.loop_ws_J;
  const uint16_t K = gemmini_state.loop_ws_K;

  const uint16_t pad_I = gemmini_state.loop_ws_pad_I;
  const uint16_t pad_J = gemmini_state.loop_ws_pad_J;
  const uint16_t pad_K = gemmini_state.loop_ws_pad_K;

  const uint32_t GARBAGE_ADDR = ~0;

  const int total_spad_rows = (I * K + K * J) * dim;
  const int total_acc_rows = (I * J) * dim;

  if (total_spad_rows > sp_rows / 2 || total_acc_rows > acc_rows / 2) {
    printf("LOOP_WS bounds were too large for double-buffering\n");
    exit(1);
  }

  uint32_t A_sp_addr_start = 0;
  uint32_t B_sp_addr_start = (sp_rows / 2) - K * J * dim;
  const uint32_t D_sp_addr_start = 1 << (ADDR_LEN-1);
  const uint32_t C_sp_addr_start = (3 << (ADDR_LEN-2)) | (full_C << (ADDR_LEN-3));
  if(a_spad_id == 2) A_sp_addr_start = sp_rows / 2;
  if(b_spad_id == 2) B_sp_addr_start = sp_rows - K * J * dim;
  if(is_resadd) {
    A_sp_addr_start = 1 << (ADDR_LEN - 1);
    B_sp_addr_start = 3 << (ADDR_LEN - 2);
    for(uint16_t i = 0; i < I; i++){
      for(uint16_t j = 0; j < J; j++){
        const uint32_t A_sp_addr = A_sp_addr_start + (i*J+j)*dim;
        const uint32_t B_sp_addr = B_sp_addr_start + (i*J+j)*dim;
        const uint32_t C_sp_addr = C_sp_addr_start + (i*J+j)*dim;
        uint64_t dram_addr, cols, rows;
        dram_addr = gemmini_state.loop_ws_A + (i*gemmini_state.loop_ws_A_stride + j) * dim * sizeof(elem_dram_t);
        cols = dim - (j == J-1 ? pad_J : 0);
        rows = dim - (i == I-1 ? pad_I : 0);
        mvin(dram_addr, (rows << 48) | (cols << 32) | A_sp_addr, 0);

        dram_addr = gemmini_state.loop_ws_B + (i*gemmini_state.loop_ws_B_stride + j) * dim * sizeof(elem_dram_t);
        cols = dim - (j == J-1 ? pad_J : 0);
        rows = dim - (i == I-1 ? pad_I : 0);
        mvin(dram_addr, (rows << 48) | (cols << 32) | B_sp_addr, 1);
        if(gemmini_state.loop_ws_C != 0){
          const size_t sizeof_C = full_C ? sizeof(acc_t) : sizeof(elem_dram_t);
          const uint64_t C_dram_addr = gemmini_state.loop_ws_C +
            (i*gemmini_state.loop_ws_C_stride + j) * dim * sizeof_C;
          const uint64_t C_cols = dim - (j == J - 1 ? pad_J : 0);
          const uint64_t C_rows = dim - (i == I - 1 ? pad_I : 0);

          mvout(C_dram_addr, (C_rows << 48) | (C_cols << 32) | C_sp_addr);
        }
      }
    }
    return;
  }

  if (gemmini_state.loop_ws_D != 0) {
    for (uint16_t i = 0; i < I; i++) {
      for (uint16_t j = 0; j < J; j++) {
        const size_t sizeof_D = low_D ? sizeof(elem_dram_t) : sizeof(acc_t);

        const uint64_t dram_addr = gemmini_state.loop_ws_D +
          (i * gemmini_state.loop_ws_D_stride + j) * dim * sizeof_D;

        const uint64_t sp_addr = D_sp_addr_start + (i*J + j)*dim;

        const uint64_t cols = dim - (j == J-1 ? pad_J : 0);
        const uint64_t rows = dim - (i == I-1 ? pad_I : 0);

        mvin(dram_addr, (rows << 48) | (cols << 32) | sp_addr, 2);
      }
    }
  }

  for (uint16_t k = 0; k < K; k++) {
    for (uint16_t j = 0; j < J; j++) {
      for (uint16_t i = 0; i < I; i++) {
        const uint32_t A_sp_addr = a_transpose ? (A_sp_addr_start + (k*I + i)*dim) :
          (A_sp_addr_start + (i*K + k)*dim);
        const uint32_t B_sp_addr = b_transpose ? (B_sp_addr_start + (j*K + k)*dim) :
          (B_sp_addr_start + (k*J + j)*dim);
        const uint32_t C_sp_addr = C_sp_addr_start + (i*J + j)*dim;

        // Mvin A
        if (j == 0 && gemmini_state.loop_ws_A != 0) {
          uint64_t dram_addr, cols, rows;

          if (a_transpose) {
            dram_addr = gemmini_state.loop_ws_A +
                (k*gemmini_state.loop_ws_A_stride + i) * dim * sizeof(elem_dram_t);
            cols = dim - (i == I-1 ? pad_I : 0);
            rows = dim - (k == K-1 ? pad_K : 0);
          } else {
            dram_addr = gemmini_state.loop_ws_A +
                (i*gemmini_state.loop_ws_A_stride + k) * dim * sizeof(elem_dram_t);
            cols = dim - (k == K-1 ? pad_K : 0);
            rows = dim - (i == I-1 ? pad_I : 0);
          }

          mvin(dram_addr, (rows << 48) | (cols << 32) | A_sp_addr, 0);
        }

        // Mvin B
        if (i == 0 && gemmini_state.loop_ws_B != 0) {
          uint64_t dram_addr, cols, rows;

          if (b_transpose) {
            dram_addr = gemmini_state.loop_ws_B +
                (j*gemmini_state.loop_ws_B_stride + k) * dim * sizeof(elem_dram_t);
            cols = dim - (k == K-1 ? pad_K : 0);
            rows = dim - (j == J-1 ? pad_J : 0);
          } else {
            dram_addr = gemmini_state.loop_ws_B +
                (k*gemmini_state.loop_ws_B_stride + j) * dim * sizeof(elem_dram_t);
            cols = dim - (j == J-1 ? pad_J : 0);
            rows = dim - (k == K-1 ? pad_K : 0);
          }

          mvin(dram_addr, (rows << 48) | (cols << 32) | B_sp_addr, 1);
        }

        // Compute
        if(!is_resadd) {
          uint32_t pre_sp_addr = i == 0 ? B_sp_addr : GARBAGE_ADDR;
          uint32_t out_sp_addr = C_sp_addr;

          if (!ex_accumulate && k == 0) {
            out_sp_addr &= ~(1 << (ADDR_LEN-2));
          }

          const uint64_t A_cols = dim - (k == K - 1 ? pad_K : 0);
          const uint64_t A_rows = dim - (i == I - 1 ? pad_I : 0);
          const uint64_t B_cols = dim - (j == J - 1 ? pad_J : 0);
          const uint64_t B_rows = dim - (k == K - 1 ? pad_K : 0);
          const uint64_t C_cols = dim - (j == J - 1 ? pad_J : 0);
          const uint64_t C_rows = dim - (i == I - 1 ? pad_I : 0);

          preload((B_rows << 48) | (B_cols << 32) | pre_sp_addr,
              (C_rows << 48) | (C_cols << 32) | out_sp_addr);

          compute((A_rows << 48) | (A_cols << 32) | A_sp_addr,
              ((uint64_t)dim << 48) | ((uint64_t)dim << 32) | GARBAGE_ADDR, i == 0);
        }

        // Move-out C
        if (gemmini_state.loop_ws_C != 0 && k == K-1) {
          const size_t sizeof_C = full_C ? sizeof(acc_t) : sizeof(elem_dram_t);

          if ((act != gemmini_enums_t::LAYERNORM) && (act != gemmini_enums_t::SOFTMAX)) {
            const uint64_t C_dram_addr = gemmini_state.loop_ws_C +
                (i*gemmini_state.loop_ws_C_stride + j) * dim * sizeof_C;

            const uint64_t C_cols = dim - (j == J - 1 ? pad_J : 0);
            const uint64_t C_rows = dim - (i == I - 1 ? pad_I : 0);

            mvout(C_dram_addr, (C_rows << 48) | (C_cols << 32) | C_sp_addr);
          }

          else if (((act == gemmini_enums_t::LAYERNORM) || (act == gemmini_enums_t::SOFTMAX)) && j == J - 1){
            int norm_cmds_size;
            uint32_t (*norm_cmds)[2];
            uint32_t ln_norm_cmds[][2] = {{1,2},{3,4},{0,0}};
            uint32_t sm_norm_cmds[][2] = {{5,5},{6,7},{0,0}};

            if (act == gemmini_enums_t::LAYERNORM) {
              norm_cmds = ln_norm_cmds;
              norm_cmds_size = 3;
            } else {
              norm_cmds = sm_norm_cmds;
              norm_cmds_size = 3;
            }

            const size_t rows = dim - (i == I-1 ? pad_I : 0);

            for (size_t row = 0; row < rows; row += NORM_STAT_IDS) {
              const size_t stat_ids = rows - row > NORM_STAT_IDS ?
                NORM_STAT_IDS : rows - row;

              for (int cmd = 0; cmd < norm_cmds_size; cmd++) {
                for (size_t stat_id = 0; stat_id < stat_ids; stat_id++) {
                  config((1 << 17) | (stat_id << 8) | 3, 0);
                  const size_t r = row + stat_id;

                  for (size_t jj = 0; jj < J; jj++) {
                    uint32_t norm_C_sp_addr = C_sp_addr_start + (i*J + jj)*dim + r;
                    if (jj + 1 == J) {
                      norm_C_sp_addr |= (norm_cmds[cmd][1] << 26); // Final mean/inv-std-dev calculation
                    } else {
                      norm_C_sp_addr |= (norm_cmds[cmd][0] << 26); // Accumulate sum/variance
                    }

                    const uint64_t C_dram_addr = gemmini_state.loop_ws_C +
                      (i*gemmini_state.loop_ws_C_stride + jj) * dim * sizeof_C +
                      r * gemmini_state.loop_ws_C_stride * sizeof_C;

                    const size_t cols = dim - (jj + 1 == J ? pad_J : 0);

                    // gemmini_extended_mvout(C_dram_addr, norm_C_sp_addr, cols, 1);
                    mvout(C_dram_addr, ((uint64_t)1 << 48) | (cols << 32) | norm_C_sp_addr);
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

template <class Tr>
void gemmini_t<Tr>::compute_cisc() {
  // `compute` performs Gemmini's core function - matrix multiply-add -
  //  without referencing any underlying hardware detail.
  //
  // * Operands A, B, and D are loaded from memory
  // * Multiply, add, activation, and any requested shifts are performed
  // * Result D is written back to memory
  //
  // These computations are made independent of systolic array sizes,
  // scratchpad-memory sizes,
  // and any other microarchitectural detail (other than datatypes).

  // Load operands from memory
  auto A = read_matrix_from_dram<elem_t>(gemmini_state.a_addr,
                                          gemmini_state.m,
                                          gemmini_state.k,
                                          false, false);
  auto B = read_matrix_from_dram<elem_t>(gemmini_state.b_addr,
                                          gemmini_state.k,
                                          gemmini_state.n,
                                          false, false);
  auto D = read_matrix_from_dram<acc_t>(gemmini_state.d_addr,
                                          gemmini_state.m,
                                          gemmini_state.n,
                                          true,
                                          gemmini_state.repeating_bias);
  // Initialize an accumulator/ result
  auto C = matrix_zeroes<elem_t>(gemmini_state.m, gemmini_state.n);

  // Multiply & apply activation
  for (size_t i=0; i<gemmini_state.m; i++) {
    for (size_t j=0; j<gemmini_state.n; j++) {
      acc_t value = D->at(i).at(j);
      for (size_t k=0; k<gemmini_state.k; k++) {
        value += ((acc_t)A->at(i).at(k)) * ((acc_t)B->at(k).at(j));
      }
      elem_t shifted = acc_scale(value,
                          gemmini_state.acc_shift);
      elem_t activated = apply_activation_acc(shifted);
      C->at(i).at(j) = activated;
    }
  }

  // Write back to memory
  for (size_t i = 0; i < gemmini_state.m; i++) {
    auto const dram_row_addr = gemmini_state.c_addr +
                               i*sizeof(elem_dram_t)*gemmini_state.n;
    for (size_t j = 0; j < gemmini_state.n; j++) {
      auto const dram_byte_addr = dram_row_addr + j*sizeof(elem_dram_t);
      if constexpr (Tr::is_float) {
        write_to_dram<elem_t_bits>(dram_byte_addr, C->at(i).at(j));
      } else {
        write_to_dram<elem_t>(dram_byte_addr, C->at(i).at(j));
      }
    }
  }
}

// Union for counter operation argument extraction
union counter_op_param {
  reg_t arg;
  struct {
    uint64_t counter_reset:1;
    uint64_t snapshot_reset:1;
    uint64_t take_snapshot:1;
    uint64_t change_config:1;
    uint64_t counter_index:3;
    uint64_t padding2:5;
    uint64_t counter_addr:6;
    uint64_t padding1:13;
    uint64_t external_counter:1;
    uint64_t padding0:32;
  };
};

template <class Tr>
reg_t gemmini_t<Tr>::counter_operation(reg_t rs1) {
  counter_op_param decoder;
  decoder.arg = rs1;

  if (decoder.counter_reset) {
    for (size_t i = 0; i < NUM_COUNTERS; i++)
      gemmini_state.counter_val[i] = 0;
    gemmini_state.op_in_progress = false;
  }
  if (decoder.snapshot_reset) gemmini_state.snapshot_enable = false;
  if (decoder.take_snapshot) {
    gemmini_state.snapshot_enable = true;
    for (size_t i = 0; i < NUM_COUNTERS; i++) {
      if (gemmini_state.counter_external_flag[i])
        gemmini_state.counter_snapshot_val[i] = gemmini_state.counter_external[gemmini_state.counter_config[i]];
      else
        gemmini_state.counter_snapshot_val[i] = gemmini_state.counter_val[i];
    }
  }
  if (decoder.change_config) {
    gemmini_state.counter_config[decoder.counter_index] = decoder.counter_addr;
    gemmini_state.counter_val[decoder.counter_index] = 0;
    gemmini_state.counter_external_flag[decoder.counter_index] = decoder.external_counter;
  }
  if (gemmini_state.snapshot_enable)
    return gemmini_state.counter_snapshot_val[decoder.counter_index];
  else if (gemmini_state.counter_external_flag[decoder.counter_index])
    return gemmini_state.counter_external[gemmini_state.counter_config[decoder.counter_index]];
  else
    return gemmini_state.counter_val[decoder.counter_index];
}

template <class Tr>
void gemmini_t<Tr>::loop_ws_config_bounds(reg_t rs1, reg_t rs2) {
  gemmini_state.loop_ws_I = rs2 & 0xFFFF;
  gemmini_state.loop_ws_J = (rs2 >> 16) & 0xFFFF;
  gemmini_state.loop_ws_K = (rs2 >> 32) & 0xFFFF;

  gemmini_state.loop_ws_pad_I = rs1 & 0xFFFF;
  gemmini_state.loop_ws_pad_J = (rs1 >> 16) & 0xFFFF;
  gemmini_state.loop_ws_pad_K = (rs1 >> 32) & 0xFFFF;
}

template <class Tr>
void gemmini_t<Tr>::loop_ws_config_addrs_AB(reg_t rs1, reg_t rs2) {
  gemmini_state.loop_ws_A = rs1;
  gemmini_state.loop_ws_B = rs2;
}

template <class Tr>
void gemmini_t<Tr>::loop_ws_config_addrs_DC(reg_t rs1, reg_t rs2) {
  gemmini_state.loop_ws_D = rs1;
  gemmini_state.loop_ws_C = rs2;
}

template <class Tr>
void gemmini_t<Tr>::loop_ws_config_strides_AB(reg_t rs1, reg_t rs2) {
  gemmini_state.loop_ws_A_stride = rs1;
  gemmini_state.loop_ws_B_stride = rs2;
}

template <class Tr>
void gemmini_t<Tr>::loop_ws_config_strides_DC(reg_t rs1, reg_t rs2) {
  gemmini_state.loop_ws_D_stride = rs1;
  gemmini_state.loop_ws_C_stride = rs2;
}

template <class Tr>
void gemmini_t<Tr>::loop_ws_config_spad_AB(reg_t rs1, reg_t rs2) {
  gemmini_state.mx_loop_a_spad = (uint32_t)rs1;
  gemmini_state.mx_loop_b_spad = (uint32_t)rs2;
  gemmini_state.mx_slot_a_start[gemmini_state.mx_loop_slot] = (uint32_t)rs1;   // the slot the next LOOP_WS takes
  gemmini_state.mx_slot_b_end[gemmini_state.mx_loop_slot] = (uint32_t)rs2;
}

template <class Tr>
void gemmini_t<Tr>::loop_ws_config_spad_C(reg_t rs1, reg_t rs2) {
  gemmini_state.mx_loop_c_spad = (uint32_t)rs1;
  (void)rs2;
}

template <class Tr>
void gemmini_t<Tr>::mxquant_config_mvout(reg_t rs1, reg_t rs2) {
  gemmini_state.mx_scale_dram          = rs1 & 0x1FFFFFFFFULL;
  gemmini_state.mx_tiles_I             = (rs1 >> 33) & 0x1FF;
  gemmini_state.mx_tiles_J             = (rs1 >> 42) & 0x1FF;
  gemmini_state.mx_tiles_K             = (rs1 >> 51) & 0x1FF;
  gemmini_state.mx_scale_act_sel       = (rs1 >> 60) & 0x1;
  gemmini_state.mx_scale_wgt_sel       = (rs1 >> 61) & 0x1;
  // rs1 bit 63: scale residency (requant also writes the act-scale window transposed [GN][M]), seen by the RTL requantizer too
  gemmini_state.mx_loop_scale_resident = ((rs1 >> 63) & 0x1) != 0;
  gemmini_state.mx_lut_update_granularity = rs2 & 0xFFFF;
}

// VPU_EXEC: rs1 = src1[13:0] | src2[27:14] | dst[41:28] | rows[57:42], rs2 = op[3:0] | bcast[4] | rlen[14:5] | imm[31:16]; all inputs read before any write
// row-address field width (RTL VpuCmd.fieldW): 14, or 15 when the spad has more rows
template <class Tr>
void gemmini_t<Tr>::vpu_exec(reg_t rs1, reg_t rs2) {
  const unsigned SPAD_RA_F = spad_ra_f;
  const uint32_t SPAD_RA_FMASK = (1u << SPAD_RA_F) - 1, SPAD_ROW_MASK = sp_rows - 1;   // spad row index (power of 2)
  const uint32_t src1 = rs1 & SPAD_RA_FMASK, src2 = (rs1 >> SPAD_RA_F) & SPAD_RA_FMASK, dst = (rs1 >> (2 * SPAD_RA_F)) & SPAD_RA_FMASK;
  const int rows = (int)((rs1 >> (3 * SPAD_RA_F)) & 0xFFFF);
  const int op = (int)(rs2 & 0xF), bcast = (int)((rs2 >> 4) & 1);
  int rlen = (int)((rs2 >> 5) & 0x3FF);
  const uint16_t imm = (uint16_t)((rs2 >> 16) & 0xFFFF);
  const int L = vpu_lanes;
  if (L > VPU_MAX_LANES) { fprintf(stderr, "VPU_EXEC: %d lanes > VPU_MAX_LANES\n", L); abort(); }
  if (op > VPU_EXPSUM) { fprintf(stderr, "VPU_EXEC: illegal op %d\n", op); abort(); }
  if (rows == 0) return;
  if (rlen == 0) rlen = 1024;   // RTL row-in-group counter is 10 bits
  if (gemmini_state.spad.size() < 0x4000) gemmini_state.spad.resize(0x4000, std::vector<elem_t>(dim, 0));
  auto rd = [&](uint32_t addr, uint16_t *v) {
    const auto &r = gemmini_state.spad[addr & SPAD_ROW_MASK];
    if constexpr (Tr::bf16) {
      for (int l = 0; l < L; l++) v[l] = f32_to_bf16_bits(r[l]);
    } else {
      for (int l = 0; l < L; l++) v[l] = (uint16_t)((uint8_t)r[2 * l] | ((uint8_t)r[2 * l + 1] << 8));
    }
  };
  // one VPU row back into a spad row (BF16 elements in the BF16 build, byte pairs otherwise)
  auto wr = [&](uint32_t addr, const uint16_t *v) {
    auto &r = gemmini_state.spad[addr & SPAD_ROW_MASK];
    if constexpr (Tr::bf16) {
      for (int l = 0; l < L; l++) r[l] = bf16_bits_to_f32(v[l]);
    } else {
      for (int l = 0; l < L; l++) { r[2 * l] = (elem_t)(v[l] & 0xFF); r[2 * l + 1] = (elem_t)(v[l] >> 8); }
    }
  };
  const int n2 = bcast ? (rows + rlen - 1) / rlen : rows;
  std::vector<uint16_t> a(rows * L), b(vpu_uses_src2(op) ? n2 * L : 0), o(rows * L);
  for (int i = 0; i < rows; i++) rd(src1 + i, &a[i * L]);
  for (int i = 0; i < (int)b.size() / L; i++) rd(src2 + i, &b[i * L]);
  vpu_ref_exec_n(L, op, o.data(), a.data(), b.empty() ? nullptr : b.data(), rows, rlen, bcast, imm);
  const int nout = vpu_is_reduction(op) ? rows / rlen : rows;
  for (int i = 0; i < nout; i++) wr(dst + i, &o[i * L]);
  if (op == VPU_EXPSUM) {   // row sums of the written result (as RSUM over it), one row per logical row at imm[13:0]
    std::vector<uint16_t> s(rows / rlen * L);
    vpu_ref_exec_n(L, VPU_RSUM, s.data(), o.data(), nullptr, rows, rlen, 0, 0);
    for (int g = 0; g < rows / rlen; g++) wr((imm & SPAD_ROW_MASK) + g, &s[g * L]);
  }
}

// SPAD_REQUANT: rs1 = src[13:0] | dst[27:14] | tiled[28] | resident[29] | scale DRAM[62:30], rs2 = M[15:0] | N[31:16] | fp4[32]
// BF16 spad tile -> E4M3 or FP4 codes (flat or operand-A tiled) + one E8M0 per 32 values, as the matmul requant
template <class Tr>
void gemmini_t<Tr>::spad_requant(reg_t rs1, reg_t rs2) {
  const unsigned SPAD_RA_F = spad_ra_f;
  const uint32_t SPAD_RA_FMASK = (1u << SPAD_RA_F) - 1, SPAD_ROW_MASK = sp_rows - 1;   // spad row index (power of 2)
  const uint32_t src = rs1 & SPAD_RA_FMASK, dst = (rs1 >> SPAD_RA_F) & SPAD_RA_FMASK;
  const bool tiled = (rs1 >> (2 * SPAD_RA_F)) & 1;
  const bool resident = (rs1 >> (2 * SPAD_RA_F + 1)) & 1;
  const reg_t scale_dram = (rs1 >> (2 * SPAD_RA_F + 2)) & (SPAD_RA_F == 14 ? 0x1FFFFFFFFULL : 0xFFFFFFFFULL);
  const int M = (int)(rs2 & 0xFFFF), N = (int)((rs2 >> 16) & 0xFFFF);
  const bool fp4 = (rs2 >> 32) & 1;
  // LUT output (rs2[33]): nearest index in codebook mx_lut_c[m >> G]; rs2[34] FP6 else FP8 class, rs2[35] alt sub-format
  const bool lut = (rs2 >> 33) & 1, lut_fp6 = (rs2 >> 34) & 1, lut_alt = (rs2 >> 35) & 1;
  const int lut_g = (int)((rs2 >> 36) & 0x1F);
  // DIM=32: one requantizer beat is 2 blocks of a row, so N is a multiple of 64
  if ((dim != 16 && dim != 8 && dim != 4 && dim != 32) || N % (dim == 32 ? 64 : 32) != 0 || M % 8 != 0 || ((M * (N / 32)) % 32) != 0 ||
      M * (N / 32) > 2048) {
    fprintf(stderr, "SPAD_REQUANT: needs DIM=8|16|32, N%%32==0 (DIM=32: N%%64==0), M%%8==0, M*N/32 a multiple of 32 and <= 2048\n");
    abort();
  }
  if (gemmini_state.spad.size() < SPAD_ROW_MASK + 1) gemmini_state.spad.resize(SPAD_ROW_MASK + 1, std::vector<elem_t>(dim, 0));
  const int IR = 64 / dim, OR = 32 / dim, BPR = dim / 2;   // BF16 rows / code rows per block, BF16 per row
  const int GN = N / 32;
  for (int m = 0; m < M; m++)
    for (int b = 0; b < GN; b++) {
      const uint32_t blk = (uint32_t)(m * GN + b);
      float v[32];
      for (int k = 0; k < 32; k++) {
        const auto &row = gemmini_state.spad[(src + IR * blk + k / BPR) & SPAD_ROW_MASK];
        const int l = k % BPR;
        v[k] = mx::bf16_to_f32((uint16_t)((uint8_t)row[2 * l] | ((uint8_t)row[2 * l + 1] << 8)));
      }
      float max_abs = 0.0f; bool has_nan = false, has_inf = false;
      for (int k = 0; k < 32; k++) {
        if (std::isnan(v[k])) { has_nan = true; continue; }
        if (std::isinf(v[k])) { has_inf = true; continue; }
        if (fabsf(v[k]) > max_abs) max_abs = fabsf(v[k]);
      }
      uint8_t scale_code; float scale;
      if (has_nan || has_inf) { scale_code = 0xFF; scale = has_nan ? (float)NAN : (float)INFINITY; }
      else {
        const float amax = (max_abs < FLT_EPSILON) ? FLT_EPSILON : max_abs;
        int s = (int)floorf(log2f(amax)) + 127;
        scale_code = (uint8_t)(s < 0 ? 0 : s > 254 ? 254 : s);
        scale = ldexpf(1.0f, (int)scale_code - 127);
      }
      p->get_mmu()->store<uint8_t>(scale_dram + (reg_t)b * M + m, scale_code);   // block-major [GN][M]
      if (resident) {
        const size_t a_off = (size_t)b * (size_t)M + (size_t)m;
        if (a_off >= gemmini_state.mx_scale_a_mem.size()) gemmini_state.mx_scale_a_mem.resize(a_off + 1, 0x7f);
        gemmini_state.mx_scale_a_mem[a_off] = scale_code;
        mx_scale_tag(false, a_off, 1);
      }
      if (lut) {
        const uint8_t *cb = &gemmini_state.mx_lut_c[(size_t)(m >> lut_g) * 16];
        for (int k = 0; k < 32; k++) {
          const int p = m / 2, n = 32 * b + k;
          const uint32_t r = tiled ? dst + (uint32_t)((p / dim) * (N / dim) + n / dim) * dim + (uint32_t)(p % dim)
                                   : dst + (uint32_t)(p * (N / dim) + n / dim);
          auto &row = gemmini_state.spad[r & SPAD_ROW_MASK];
          const uint16_t sb = mx::f32_to_bf16_rne(v[k] / scale);
          const uint8_t code = (uint8_t)(
              lut_fp6 ? (lut_alt ? mx::fp6e2m3_nearest_finder(mx::bf16_bits_to_fp6_e2m3_code(sb), cb)
                                 : mx::fp6e3m2_nearest_finder(mx::bf16_bits_to_fp6_e3m2_code(sb), cb))
                      : (lut_alt ? mx::fp8_e5m2_nearest_finder(mx::bf16_bits_to_e5m2_code(sb), cb)
                                 : mx::fp8_e4m3_nearest_finder(mx::fp8_e4m3_to_code(mx::bf16_to_f32(sb)), cb))) & 0xF;
          uint8_t byte = (uint8_t)row[n % dim];
          byte = (m & 1) ? (uint8_t)((byte & 0x0F) | (code << 4)) : (uint8_t)((byte & 0xF0) | code);
          row[n % dim] = (elem_t)byte;
        }
        continue;
      }
      if (fp4) {
        for (int k = 0; k < 32; k++) {
          const int p = m / 2, n = 32 * b + k;
          const uint32_t r = tiled ? dst + (uint32_t)((p / dim) * (N / dim) + n / dim) * dim + (uint32_t)(p % dim)
                                   : dst + (uint32_t)(p * (N / dim) + n / dim);
          auto &row = gemmini_state.spad[r & SPAD_ROW_MASK];
          const uint8_t code = mx::bf16_bits_to_fp4_e2m1_code(mx::f32_to_bf16_rne(v[k] / scale));
          uint8_t byte = (uint8_t)row[n % dim];
          byte = (m & 1) ? (uint8_t)((byte & 0x0F) | (code << 4)) : (uint8_t)((byte & 0xF0) | code);
          row[n % dim] = (elem_t)byte;
        }
        continue;
      }
      for (int h = 0; h < OR; h++) {
        const uint32_t r = tiled ? dst + (uint32_t)((m / dim) * (N / dim) + OR * b + h) * dim + (uint32_t)(m % dim)
                                 : dst + OR * blk + (uint32_t)h;
        auto &row = gemmini_state.spad[r & SPAD_ROW_MASK];
        // -0.0 keeps its sign (0x80) as in the RTL requantizer
        for (int c = 0; c < dim; c++) {
          const float x = v[dim * h + c] / scale;
          row[c] = (elem_t)(x == 0.0f && std::signbit(x) ? 0x80 : mx::fp8_e4m3_to_code(x));
        }
      }
    }
}

template <class Tr>
void gemmini_t<Tr>::mx_load_scales(reg_t rs1, reg_t rs2) {
  // rs1[39:0] addr, [63:40] DRAM row pitch; rs2[31:0] bytes/row, [32] sel, [45:33] dest byte offset, [53:46] rows (0 = 1)
  const reg_t dram_addr = rs1 & 0xFFFFFFFFFFULL;
  const uint32_t pitch = (uint32_t)((rs1 >> 40) & 0xFFFFFF);
  const uint32_t len   = (uint32_t)(rs2 & 0xFFFFFFFFu);
  const uint8_t sel    = (uint8_t)((rs2 >> 32) & 0x1);
  const uint32_t dest  = (uint32_t)((rs2 >> 33) & 0x1FFF);
  uint32_t rows        = (uint32_t)((rs2 >> 46) & 0xFF);
  if (rows == 0) rows = 1;
  const uint32_t step = pitch ? pitch : len;
  gemmini_state.mx_scales_used = true;
  auto &dst = sel ? gemmini_state.mx_scale_b_mem : gemmini_state.mx_scale_a_mem;
  if (dst.size() < dest + rows * len) dst.resize(dest + rows * len, 0x7f);
  for (uint32_t r = 0; r < rows; r++)
    for (uint32_t i = 0; i < len; i++)
      dst[dest + r * len + i] = read_from_dram<uint8_t>(dram_addr + (reg_t) r * step + i);
  mx_scale_tag(sel, dest, (size_t)rows * len);
}

template <class Tr>
bool gemmini_t<Tr>::mx_act_quad() const {
  return gemmini_state.mx_act_fmt != 0 || gemmini_state.mx_fp8_altfmt || gemmini_state.mx_lut_a_loaded;
}
template <class Tr>
bool gemmini_t<Tr>::mx_wgt_quad() const {
  return gemmini_state.mx_wgt_fmt != 0 || gemmini_state.mx_wgt_altfmt || gemmini_state.mx_lut_b_loaded;
}

template <class Tr>
void gemmini_t<Tr>::mx_scale_tag(bool wgt, size_t off, size_t n) {
  auto &t = wgt ? gemmini_state.mx_scale_b_tag : gemmini_state.mx_scale_a_tag;
  if (t.size() < off + n) t.resize(off + n, 0);
  std::fill(t.begin() + off, t.begin() + off + n, (wgt ? mx_wgt_quad() : mx_act_quad()) ? 2 : 1);
}

// E4M3-single operand byte, or a direct-FP6 code (fp6d bit0) in E3M2 / E2M3 (fp6d bit1)
static inline float mx_single_decode(uint8_t b, uint8_t fp6d) {
  if (fp6d & 1) return (fp6d & 2) ? mx::fp6_e2m3_decode(b & 0x3F) : mx::fp6_e3m2_decode(b & 0x3F);
  return mx::fp8_e4m3_decode(b);
}

template <class Tr>
uint8_t gemmini_t<Tr>::mx_scale_rd(bool wgt, size_t off) {
  const auto &m = wgt ? gemmini_state.mx_scale_b_mem : gemmini_state.mx_scale_a_mem;
  const auto &t = wgt ? gemmini_state.mx_scale_b_tag : gemmini_state.mx_scale_a_tag;
  const uint8_t want = (wgt ? mx_wgt_quad() : mx_act_quad()) ? 2 : 1;
  if (off < t.size() && t[off] && t[off] != want) {
    fprintf(stderr, "GEMMINI: MX %s scale byte %zu was written while the %s was %s but is read by a %s matmul: the "
            "RTL scale memory files a scale in the layout of the format live at the write (ScaleFactorMem.scala:"
            "124-178), so on hardware these scales are scrambled. Issue the consumer's CONFIG_EX before the scale "
            "load.\n", wgt ? "weight" : "act", off, wgt ? "weight" : "activation", t[off] == 2 ? "quad" : "single",
            want == 2 ? "quad" : "single");
    exit(1);
  }
  return off < m.size() ? m[off] : 0x7f;
}

template <class Tr>
void gemmini_t<Tr>::mx_read_smem(reg_t rs1, reg_t rs2) {
  const reg_t dram_addr = rs1;
  const uint32_t smem_off_words = (uint32_t)(rs2 & 0xFFFFFFFFu);
  const uint32_t num_words      = (uint32_t)((rs2 >> 32) & 0xFFFFFFFFu);
  for (uint32_t i = 0; i < num_words; i++) {
    if (smem_off_words + i >= gemmini_state.mx_smem.size()) break;
    uint16_t v = gemmini_state.mx_smem[smem_off_words + i];
    p->get_mmu()->store<uint8_t>(dram_addr + i*2,     v & 0xFF);
    p->get_mmu()->store<uint8_t>(dram_addr + i*2 + 1, (v >> 8) & 0xFF);
  }
}

// Load num_luts 16-entry codebooks from DRAM; rs1 = addr, rs2 = entry bits[39:34] | sel[33:32] (0=B, 1=A, 2=C) | num_luts
template <class Tr>
void gemmini_t<Tr>::mx_load_lut(reg_t rs1, reg_t rs2) {
  gemmini_state.mx_lut_en = 1;
  const reg_t dram_addr = rs1;
  const uint32_t num_luts = (uint32_t)(rs2 & 0xFFFFFFFFu);
  const uint8_t  sel      = (uint8_t)((rs2 >> 32) & 0x3);
  // an act (sel 1) or weight (sel 0) codebook makes that operand quad, independent of the other
  if (sel == 1) gemmini_state.mx_lut_a_loaded = 1;
  else if (sel == 0) gemmini_state.mx_lut_b_loaded = 1;
  auto &dst = (sel == 1) ? gemmini_state.mx_lut_a
            : (sel == 2) ? gemmini_state.mx_lut_c
                         : gemmini_state.mx_lut_b;
  if (dst.size() < (size_t)num_luts * 16) dst.resize((size_t)num_luts * 16, 0);
  // codebooks are LE bitstreams of 16 * entry_bits bits; each code is kept in one byte
  int entry_bits = (int)((rs2 >> 34) & 0x3F);
  if (entry_bits == 0) entry_bits = 6;
  const int lut_bytes = (16 * entry_bits) / 8;          // 12 (fp6) or 16 (e5m2)
  for (uint32_t li = 0; li < num_luts; li++) {
    const reg_t tbase = dram_addr + (reg_t)li * lut_bytes;
    for (int e = 0; e < 16; e++) {
      int bit0 = e * entry_bits;
      uint32_t code = 0;
      for (int k = 0; k < entry_bits; k++) {
        int gbit = bit0 + k;
        uint8_t byte = read_from_dram<uint8_t>(tbase + (gbit >> 3));
        code |= ((uint32_t)((byte >> (gbit & 7)) & 1)) << k;
      }
      dst[(size_t)li * 16 + e] = (uint8_t)code;
    }
  }
}

template <class Tr>
void gemmini_t<Tr>::loop_ws_config_scales(reg_t rs1, reg_t rs2) {
  gemmini_state.loop_ws_A_sc = rs1;
  gemmini_state.loop_ws_B_sc = rs2;
}

template <class Tr>
void gemmini_t<Tr>::loop_ws_config_scale_strides(reg_t rs1, reg_t rs2) {
  gemmini_state.loop_ws_A_sc_stride = rs1;
  gemmini_state.loop_ws_B_sc_stride = rs2;
}

// Loop-managed scales (LOOP_WS_CONFIG_SCALES): the loop unit's LdS + in-stream CONFIG_SCALE_MEM, into scale half = slot
// (A skipped when the slot already holds the same slice); TWa/TWb = scale bytes per A row / B col (2*DIM if quad)
template <class Tr>
void gemmini_t<Tr>::mx_loop_managed_scales(uint16_t I, uint16_t J, uint16_t K, reg_t TWa, reg_t TWb, uint8_t slot) {
  const reg_t rows = (reg_t)K * dim / 32;
  const reg_t dest = (reg_t)slot << 12;
  const bool hit = gemmini_state.loop_ws_A == 0 && gemmini_state.mx_asc_valid[slot] &&
                   gemmini_state.mx_asc_addr[slot] == gemmini_state.loop_ws_A_sc &&
                   gemmini_state.mx_asc_stride[slot] == gemmini_state.loop_ws_A_sc_stride &&
                   gemmini_state.mx_asc_I[slot] == I && gemmini_state.mx_asc_K[slot] == K;
  if (!hit) {
    mx_load_scales((gemmini_state.loop_ws_A_sc & 0xFFFFFFFFFFULL) | (gemmini_state.loop_ws_A_sc_stride << 40),
                   (rows << 46) | (dest << 33) | ((reg_t)I * TWa));
    gemmini_state.mx_asc_valid[slot] = true;
    gemmini_state.mx_asc_addr[slot] = gemmini_state.loop_ws_A_sc;
    gemmini_state.mx_asc_stride[slot] = gemmini_state.loop_ws_A_sc_stride;
    gemmini_state.mx_asc_I[slot] = I;
    gemmini_state.mx_asc_K[slot] = K;
  }
  mx_load_scales((gemmini_state.loop_ws_B_sc & 0xFFFFFFFFFFULL) | (gemmini_state.loop_ws_B_sc_stride << 40),
                 (rows << 46) | (dest << 33) | (1ULL << 32) | ((reg_t)J * TWb));
  // the loop's own CONFIG_SCALE_MEM: rs1 = {0,0, slot, slot, K, J, I, 0}, rs2 = managed | granularity 1
  gemmini_state.mx_scale_dram = 0;
  gemmini_state.mx_tiles_I = I & 0x1FF;
  gemmini_state.mx_tiles_J = J & 0x1FF;
  gemmini_state.mx_tiles_K = K & 0x1FF;
  gemmini_state.mx_scale_act_sel = slot;
  gemmini_state.mx_scale_wgt_sel = slot;
  gemmini_state.mx_loop_scale_resident = false;
}

// Loop-managed codebooks (LOOP_WS_CONFIG_LUTS): Spike loads them at entry 0, equivalent to the RTL's per-slot halves
template <class Tr>
void gemmini_t<Tr>::mx_loop_managed_luts(uint16_t I, uint16_t J) {
  const int G = gemmini_state.mx_lut_update_granularity;
  if (gemmini_state.loop_ws_A_lut != 0) {
    const reg_t num = ((reg_t)I * 2 * dim) >> G;   // LUT operands are quad: 2*DIM rows / cols per tile
    const reg_t ebits = gemmini_state.mx_act_fmt == 1 ? 6 : 8;   // FP6 codebooks 6 b, FP8 8 b
    mx_load_lut(gemmini_state.loop_ws_A_lut, num | (1ULL << 32) | (ebits << 34));
  }
  if (gemmini_state.loop_ws_B_lut != 0) {
    reg_t num = ((reg_t)J * 2 * dim) >> G;
    gemmini_state.mx_lut_kb_cbs = (uint32_t)num;
    if (gemmini_state.mx_lut_kb) num *= ((reg_t)gemmini_state.loop_ws_K * dim) / 32;   // one set per K-block, back to back
    const reg_t ebits = gemmini_state.mx_wgt_fmt == 1 ? 6 : 8;
    mx_load_lut(gemmini_state.loop_ws_B_lut, num | (0ULL << 32) | (ebits << 34));
  }
}

// Mixed-K loop: one DRAM loop per run of same-kind K-blocks, in K order, accumulating into one output
// LUT K-blocks keep the loop's formats; plain K-blocks read E4M3-single / direct-FP6 operands from the KMIX bases
template <class Tr>
void gemmini_t<Tr>::mx_loop_ws_dram_kmix(reg_t rs1, reg_t rs2) {
  auto &st = gemmini_state;
  const gemmini_state_t saved = st;
  if (st.loop_ws_A == 0 || st.loop_ws_B == 0) { printf("MX mixed-K loop: A and B must come from DRAM\n"); exit(1); }
  const int T = 32 / dim;                                  // k tiles per 32-wide K-block (DIM >= 16)
  const int nkb = st.loop_ws_K / T;
  const auto low = [&](int kb) { return (st.kmask[kb >> 6] >> (kb & 63)) & 1; };
  const auto quad = [&](uint8_t f, bool alt, bool lut, uint64_t ptr) { return f == 1 || f == 2 || (f == 0 && (alt || lut || ptr)); };
  const bool a_quad = quad(st.mx_act_fmt, st.mx_fp8_altfmt, st.mx_lut_a_loaded, st.loop_ws_A_lut);
  const bool b_quad = quad(st.mx_wgt_fmt, st.mx_wgt_altfmt, st.mx_lut_b_loaded, st.loop_ws_B_lut);
  const int G = st.mx_lut_update_granularity;
  const uint64_t cbs = ((uint64_t)st.loop_ws_J * 2 * dim) >> G;   // weight codebooks per K-block
  const uint64_t cb_bytes = (st.mx_wgt_fmt == 1 ? 12 : 16);
  uint64_t ord = 0;                                        // LUT K-blocks so far
  for (int kb0 = 0; kb0 < nkb;) {
    const bool lo = low(kb0);
    int kb1 = kb0 + 1;
    while (kb1 < nkb && low(kb1) == lo) kb1++;
    const bool a_plain = saved.akmix && !lo, b_plain = saved.kmix && !lo;
    // the loop's configuration, keeping the memories earlier stretches produced
    {
      gemmini_state_t cfg = saved;
      cfg.mx_smem.swap(st.mx_smem); cfg.spad.swap(st.spad); cfg.accumulator.swap(st.accumulator);
      cfg.mx_scale_a_mem.swap(st.mx_scale_a_mem); cfg.mx_scale_b_mem.swap(st.mx_scale_b_mem);
      cfg.mx_scale_a_tag.swap(st.mx_scale_a_tag); cfg.mx_scale_b_tag.swap(st.mx_scale_b_tag);
      st = std::move(cfg);
    }
    st.kmix = st.akmix = false;
    st.loop_ws_K = (kb1 - kb0) * T;
    st.loop_ws_A_sc = saved.loop_ws_A_sc + (uint64_t)kb0 * saved.loop_ws_A_sc_stride;
    st.loop_ws_B_sc = saved.loop_ws_B_sc + (uint64_t)kb0 * saved.loop_ws_B_sc_stride;
    st.mx_asc_valid[0] = st.mx_asc_valid[1] = false;      // scales differ per stretch
    if (a_plain) {
      st.loop_ws_A = saved.akmix_A + (uint64_t)kb0 * 32;
      if (a_quad) st.loop_ws_I = 2 * saved.loop_ws_I;
      st.mx_act_fmt = 0; st.mx_fp8_altfmt = 0; st.mx_lut_a_loaded = 0; st.loop_ws_A_lut = 0;
      st.mx_act_fp6d = (saved.akmix_fp6 & 2) ? (1 | ((saved.akmix_fp6 & 1) << 1)) : 0;
    } else {
      st.loop_ws_A = saved.loop_ws_A + (uint64_t)kb0 * 32;
    }
    reg_t rs2_run = rs2 & ~(1ULL << 12);
    if (b_plain) {
      st.loop_ws_B = saved.kmix_B + (uint64_t)kb0 * 32 * saved.kmix_B_stride;
      st.loop_ws_B_stride = saved.kmix_B_stride;
      if (b_quad) st.loop_ws_J = 2 * saved.loop_ws_J;
      st.mx_wgt_fmt = 0; st.mx_wgt_altfmt = 0; st.mx_lut_b_loaded = 0; st.loop_ws_B_lut = 0;
      st.mx_wgt_fp6d = (saved.kmix_fp6 & 2) ? (1 | ((saved.kmix_fp6 & 1) << 1)) : 0;
      st.load_strides[1] = saved.load_strides[2];          // plain K-blocks' B loads use load state 2 (RTL LOAD3)
      st.load_block_strides[1] = saved.load_block_strides[2];
    } else {
      st.loop_ws_B = saved.loop_ws_B + (uint64_t)kb0 * 32 * saved.loop_ws_B_stride;
      if (saved.loop_ws_B_lut) {                           // this stretch's codebook sets, one per K-block
        st.loop_ws_B_lut = saved.loop_ws_B_lut + ord * cbs * cb_bytes;
        if (kb1 - kb0 > 1) rs2_run |= 1ULL << 12;
        ord += kb1 - kb0;
      }
    }
    const reg_t rs1_run = kb0 == 0 ? rs1 : (rs1 | 1);       // later stretches accumulate
    if (kb1 < nkb) { st.loop_ws_C = 0; rs2_run &= 0xFFFFFFFFULL; }   // only the last stretch stores C
    mx_loop_ws_dram(rs1_run, rs2_run);
    kb0 = kb1;
  }
  // back to the loop's configuration, keeping the memories the stretches produced
  {
    gemmini_state_t cfg = saved;
    cfg.mx_smem.swap(st.mx_smem); cfg.spad.swap(st.spad); cfg.accumulator.swap(st.accumulator);
    cfg.mx_scale_a_mem.swap(st.mx_scale_a_mem); cfg.mx_scale_b_mem.swap(st.mx_scale_b_mem);
    cfg.mx_scale_a_tag.swap(st.mx_scale_a_tag); cfg.mx_scale_b_tag.swap(st.mx_scale_b_tag);
    st = std::move(cfg);
  }
  st.mx_asc_valid[0] = st.mx_asc_valid[1] = false;          // the stretches overwrote the cached act scales
  st.kmix = st.akmix = false;
  st.kmask[0] = st.kmask[1] = 0;
}

template <class Tr>
void gemmini_t<Tr>::mx_loop_ws_dram(reg_t rs1, reg_t rs2) {
  const bool ex_accumulate = rs1 & 1;
  const uint8_t a_spad_id = (rs1 >> 18) & 0b11;
  const uint8_t b_spad_id = (rs1 >> 16) & 0b11;
  const uint16_t I = gemmini_state.loop_ws_I, J = gemmini_state.loop_ws_J, K = gemmini_state.loop_ws_K;
  const uint8_t slot = gemmini_state.mx_loop_slot;
  auto &st = gemmini_state;
  // operands: E4M3-single / direct FP6 (1 per lane), or FP4 / LUT (quad, 2 per lane)
  const auto lutq = [&](uint8_t f, bool alt, bool loaded, uint64_t ptr) {
    return f == 1 || (f == 0 && (alt || loaded || ptr != 0)); };
  const bool act_single = st.mx_act_fmt == 0 && !st.mx_fp8_altfmt && !st.mx_lut_a_loaded && st.loop_ws_A_lut == 0;
  const bool wgt_single = st.mx_wgt_fmt == 0 && !st.mx_wgt_altfmt && !st.mx_lut_b_loaded && st.loop_ws_B_lut == 0;
  const bool act_fp4 = st.mx_act_fmt == 2 && !st.mx_fp8_altfmt && !st.mx_lut_a_loaded && st.loop_ws_A_lut == 0;
  const bool wgt_fp4 = st.mx_wgt_fmt == 2 && !st.mx_wgt_altfmt && !st.mx_lut_b_loaded && st.loop_ws_B_lut == 0;
  const bool act_ok = act_single || act_fp4 || lutq(st.mx_act_fmt, st.mx_fp8_altfmt, st.mx_lut_a_loaded, st.loop_ws_A_lut);
  const bool wgt_ok = wgt_single || wgt_fp4 || lutq(st.mx_wgt_fmt, st.mx_wgt_altfmt, st.mx_lut_b_loaded, st.loop_ws_B_lut);
  const reg_t TWa = act_single ? dim : 2 * dim;   // scale bytes per tile row (act) / col (wgt)
  const reg_t TWb = wgt_single ? dim : 2 * dim;
  // pad_I only with a single act
  const uint16_t pad_I = gemmini_state.loop_ws_pad_I;
  if (!(act_ok && wgt_ok) || gemmini_state.mx_out_fmt != 3 || (rs2 & 0x7) ||
      (pad_I && !act_single) || gemmini_state.loop_ws_pad_J || gemmini_state.loop_ws_pad_K ||
      gemmini_state.loop_ws_D != 0) {
    printf("MX DRAM LOOP_WS: operands E4M3-single / FP4 / LUT only, BF16 out, no pad_J/K, D, transpose or resadd\n");
    exit(1);
  }
  const uint32_t half = sp_rows / 2;
  // spad id 0: the slot's a_addr_start / b_addr_end (LOOP_WS_CONFIG_SPAD_AB, else the slot's half)
  const uint32_t A_sp = a_spad_id ? (a_spad_id - 1) * half : gemmini_state.mx_slot_a_start[slot];
  const uint32_t B_end = b_spad_id ? b_spad_id * half : gemmini_state.mx_slot_b_end[slot];
  const uint32_t B_sp = B_end - (uint32_t)K * J * dim;

  gemmini_state.mx_lut_kb = (rs2 >> 12) & 1;
  // codebooks first: a loop-managed codebook makes that operand quad for the scale loads
  if (gemmini_state.loop_ws_A_lut != 0 || gemmini_state.loop_ws_B_lut != 0) mx_loop_managed_luts(I, J);
  if (gemmini_state.loop_ws_A_sc != 0) mx_loop_managed_scales(I, J, K, TWa, TWb, slot);

  for (uint16_t i = 0; i < I && gemmini_state.loop_ws_A != 0; i++)
    for (uint16_t k = 0; k < K; k++)
      mvin(gemmini_state.loop_ws_A + (i * gemmini_state.loop_ws_A_stride + k) * dim * sizeof(elem_dram_t),
           ((uint64_t)(i == I - 1 ? dim - pad_I : dim) << 48) | ((uint64_t)dim << 32) | (A_sp + (i * K + k) * dim), 0);
  for (uint16_t k = 0; k < K && gemmini_state.loop_ws_B != 0; k++)
    for (uint16_t j = 0; j < J; j++)
      mvin(gemmini_state.loop_ws_B + (k * gemmini_state.loop_ws_B_stride + j) * dim * sizeof(elem_dram_t),
           ((uint64_t)dim << 48) | ((uint64_t)dim << 32) | (B_sp + (k * J + j) * dim), 1);

  gemmini_state.mx_loop_a_spad = A_sp;
  gemmini_state.mx_loop_b_spad = B_end;
  gemmini_state.mx_dram_C = gemmini_state.loop_ws_C;
  gemmini_state.mx_dram_C_stride = gemmini_state.loop_ws_C_stride;
  gemmini_state.mx_dram_out = true;
  gemmini_state.mx_dram_rows = act_single ? (uint32_t)I * dim - pad_I : 0;   // C rows stored (padded ones untouched)
  mx_loop_ws_spad(ex_accumulate, 0);   // C_spad 0 (shadow acc base), no skips
  gemmini_state.mx_dram_out = false;
  gemmini_state.mx_dram_rows = 0;
  gemmini_state.mx_lut_kb = 0;
  gemmini_state.mx_loop_spad_marker = false;
}

template <class Tr>
void gemmini_t<Tr>::mvout_spad(reg_t rs1, reg_t rs2) {
  if constexpr (Tr::bf16) {
    // STORE_SPAD: acc rows -> activation -> RNE BF16 -> spad; rs1 = dst row | stride[63:32] (bit 63: unit); rs2 as mvout
    const uint32_t dst_base = (uint32_t)(rs1 & 0x3FFFFFFF);
    const uint32_t stride_field = (uint32_t)(rs1 >> 32);
    const uint32_t step = (stride_field >> 31) ? 1 : stride_field;
    const uint32_t src = (uint32_t)(rs2 & 0xFFFFFFFF);
    const auto cols = (rs2 >> addr_len) & 0xFFFF;
    const auto rows = (rs2 >> (addr_len + 16)) & 0xFFFF;
    if (!((src >> 31) & 1)) { fprintf(stderr, "STORE_SPAD: only accumulator sources are supported\n"); abort(); }
    const uint32_t src_row = src & 0x3FFFFFF;

    for (size_t i = 0; i < rows; i++)
      for (size_t j = 0; j < cols; j++) {
        const size_t block = j / dim;
        const acc_t acc_value = apply_pre_activation_acc(gemmini_state.accumulator.at(src_row + block * dim + i).at(j % dim));
        const elem_t activated = apply_activation_acc(acc_scale(acc_value, gemmini_state.acc_shift));
        gemmini_state.spad.at(dst_base + (block * dim + i) * step).at(j % dim) = round_to_bf16(activated);
      }
  } else {
    (void)rs1; (void)rs2;   // MX builds model the spad output inside mx_loop_ws_spad
  }
}

// C in the accumulator: BF16 output only; the loop computes into mx_acc_smem in place of mx_smem.
template <class Tr>
bool gemmini_t<Tr>::mx_mvout_acc(reg_t dram_addr, uint32_t row, size_t rows, size_t cols) {
  const uint32_t Ib = (gemmini_state.mx_acc_M + 2 * dim - 1) / (2 * dim), Jb = (gemmini_state.mx_acc_N + 2 * dim - 1) / (2 * dim);
  if (!gemmini_state.mx_acc_valid || row < gemmini_state.mx_acc_row || row >= gemmini_state.mx_acc_row + Ib * Jb * dim)
    return false;
  const uint32_t off = row - gemmini_state.mx_acc_row, blk = off / dim;
  const size_t r0 = (size_t)(blk / Jb) * 2 * dim + 2 * (off % dim), c0 = (size_t)(blk % Jb) * 2 * dim;
  const size_t base = (size_t)gemmini_state.mx_acc_row * dim, N = gemmini_state.mx_acc_N;
  const bool relu = gemmini_state.acc_act == gemmini_enums_t::RELU;
  for (size_t i = 0; i < rows && r0 + i < gemmini_state.mx_acc_M; i++)
    for (size_t j = 0; j < 2 * cols && c0 + j < N; j++) {   // 2 BF16 per 32-bit acc column
      uint16_t v = gemmini_state.mx_acc_smem[base + (r0 + i) * N + c0 + j];
      if (relu && (v & 0x8000)) v = 0;
      p->get_mmu()->store<uint16_t>(dram_addr + i * gemmini_state.store_stride + j * 2, v);
    }
  return true;
}

template <class Tr>
void gemmini_t<Tr>::mx_loop_ws_spad(reg_t rs1, reg_t rs2) {
  using namespace mx;
  if ((rs2 >> 63) & 1) {   // C address bit 31: output to the accumulator
    if (gemmini_state.mx_out_fmt != 3) { printf("MX LOOP_WS: accumulator C needs BF16 output\n"); exit(1); }
    const uint32_t row = (uint32_t)(rs2 >> 32) & 0x3FFFFFF;
    const size_t need = (size_t)row * dim + (size_t)gemmini_state.loop_ws_I * dim * gemmini_state.loop_ws_J * dim;
    if (gemmini_state.mx_acc_smem.size() < need) gemmini_state.mx_acc_smem.resize(need, 0);
    gemmini_state.mx_smem.swap(gemmini_state.mx_acc_smem);
    gemmini_state.mx_acc_dest = true;   // no spad store
    mx_loop_ws_spad(rs1, (rs2 & 0xFFFFFFFFULL) | ((reg_t)row << 32));
    gemmini_state.mx_acc_dest = false;
    gemmini_state.mx_smem.swap(gemmini_state.mx_acc_smem);
    gemmini_state.mx_acc_valid = true;
    gemmini_state.mx_acc_row = row;
    gemmini_state.mx_acc_M = (uint32_t)gemmini_state.loop_ws_I * dim;
    gemmini_state.mx_acc_N = (uint32_t)gemmini_state.loop_ws_J * dim;
    return;
  }
  gemmini_state.mx_loop_spad_marker = true;
  gemmini_state.mx_loop_skips = (uint8_t)(rs2 & 0x3F);
  gemmini_state.mx_loop_reuse_tiled = ((rs2 >> 10) & 0x1) != 0;
  // rs2 bit 11 is free; scale residency comes from the mxquant scale config
  // rs1 bit 0 = ex_accumulate, as in loop_ws
  const bool ex_accumulate = rs1 & 1;

  const uint32_t C_spad = (uint32_t)((rs2 >> 32) & 0xFFFFFFFFu);
  const uint16_t TI = gemmini_state.loop_ws_I;
  const uint16_t TJ = gemmini_state.loop_ws_J;
  const uint16_t TK = gemmini_state.loop_ws_K;
  const uint32_t A_sp = gemmini_state.mx_loop_a_spad;
  const uint8_t actf = gemmini_state.mx_act_fmt;
  const uint8_t wgtf = gemmini_state.mx_wgt_fmt;

  // decode a weight nibble by the weight format: FP4 direct, else weight-LUT deproject
  auto decode_B_nib = [&](uint8_t nib, int bcol, int k_outer) -> float {
    if (wgtf == 2) return fp4_e2m1_decode(nib);
    const int Gw = gemmini_state.mx_lut_update_granularity;
    // per-K-block codebook sets (lut_kb): set = this k tile's 32-wide K-block
    const size_t set = gemmini_state.mx_lut_kb ? (size_t)k_outer * dim / 32 * gemmini_state.mx_lut_kb_cbs : 0;
    const uint8_t code = gemmini_state.mx_lut_b[(set + (size_t)(bcol >> Gw)) * 16 + nib];
    if (wgtf == 0) return gemmini_state.mx_wgt_altfmt ? fp8_e5m2_decode(code) : fp8_e4m3_decode(code);
    return gemmini_state.mx_wgt_altfmt ? fp6_e2m3_decode(code) : fp6_e3m2_decode(code);
  };

  std::vector<int8_t> prod_e(dim), prod_m(dim), acc_e(dim), acc_m(dim);
  std::vector<float> A_col_buf(2 * dim), B_row_buf(2 * dim);   // one K column of A / K row of B
  for (int kk = 0; kk < dim; kk++) {
    prod_e[kk] = mesh_prod[kk][0]; prod_m[kk] = mesh_prod[kk][1];
    acc_e[kk] = mesh_acc[kk][0]; acc_m[kk] = mesh_acc[kk][1];
  }
  const int GROUP = 32;
  const size_t smem_base = (size_t)C_spad * dim;
  // store activation applies on the acc read path; the accumulator keeps pre-ReLU sums
  const bool out_relu = gemmini_state.acc_act == gemmini_enums_t::RELU;
  auto relu_bf16 = [&](uint16_t v) -> uint16_t { return (out_relu && (v & 0x8000)) ? 0 : v; };

  // without ex_accumulate, zero the C region first so it overwrites instead of adding (as loop_ws)
  auto clear_smem_if_overwrite = [&](int M_out, int N_out) {
    if (ex_accumulate) return;
    const size_t n = (size_t)M_out * (size_t)N_out;
    for (size_t w = 0; w < n; w++) {
      const size_t idx = smem_base + w;
      if (idx >= gemmini_state.mx_smem.size()) break;
      gemmini_state.mx_smem[idx] = 0;
    }
  };

  // copy the packed MX output from mx_smem into the spad at C_spad (byte k -> row k/DIM, col k%DIM) for mvout
  auto deposit_to_spad = [&](int M_out, int N_out) {
    if (gemmini_state.mx_acc_dest) return;
    if (gemmini_state.mx_dram_out) {   // native DRAM loop: BF16 C -> DRAM, row pitch C_stride elements
      if (gemmini_state.mx_dram_C == 0) return;
      const int m_end = std::min<long>(M_out, gemmini_state.mx_dram_rows ? gemmini_state.mx_dram_rows : M_out);
      for (int m = 0; m < m_end; m++)
        for (int n = 0; n < N_out; n++)
          p->get_mmu()->store<uint16_t>(gemmini_state.mx_dram_C + ((reg_t)m * gemmini_state.mx_dram_C_stride + n) * 2,
                                        relu_bf16(gemmini_state.mx_smem[smem_base + (size_t)m * N_out + n]));
      return;
    }
    const size_t out_elems = (size_t)M_out * (size_t)N_out;
    // only plain E4M3-single output is 8-bit; every other requant output is 4-bit codes
    const bool out_e4m3_single = (gemmini_state.mx_out_fmt == 0) &&
                                 !gemmini_state.mx_fp8_altfmt && !gemmini_state.mx_lut_en;
    const size_t W = (gemmini_state.mx_out_fmt == 3) ? out_elems        // BF16: 1 u16/elem
                   : out_e4m3_single                 ? out_elems / 2     // E4M3-single: 1 byte/elem
                   :                                    out_elems / 4;   // 4-bit LUT / FP4: 0.5 byte/elem
    const size_t need = (size_t)C_spad + (2 * W + dim - 1) / dim + 1;
    if (gemmini_state.spad.size() < need)
      gemmini_state.spad.resize(need, std::vector<elem_t>(dim, 0));
    // LOOP_WS_REQUANT_TILED: requant output in the operand-A tiled layout so the next matmul reads it in place
    const bool tiled = gemmini_state.mx_loop_reuse_tiled && (gemmini_state.mx_out_fmt != 3);
    const size_t tiles_N = (size_t)N_out / (size_t)dim;
    for (size_t w = 0; w < W; w++) {
      const uint16_t v = gemmini_state.mx_out_fmt == 3 ? relu_bf16(gemmini_state.mx_smem[smem_base + w])
                                                       : gemmini_state.mx_smem[smem_base + w];
      for (int half = 0; half < 2; half++) {
        const size_t k = 2 * w + (size_t)half;
        const elem_t byte = (elem_t)((half == 0) ? (v & 0xFF) : ((v >> 8) & 0xFF));
        size_t row, col;
        if (tiled) {
          const size_t hw = k / (size_t)N_out, c = k % (size_t)N_out;
          row = (size_t)C_spad + ((hw / dim) * tiles_N + c / dim) * dim + (hw % dim);
          col = c % (size_t)dim;
        } else {
          row = (size_t)C_spad + k / dim;
          col = k % dim;
        }
        gemmini_state.spad[row][col] = byte;
      }
    }
  };

  // FP4 requant: BF16 tile -> E2M1 codes (byte (m/2, j), even row low nibble) + per-32-col E8M0 scales
  auto fp4_requant_post = [&](int M_DIM, int N_DIM) {
    const int GROUP_OUT = 32;
    const int N_blocks  = N_DIM / GROUP_OUT;
    const int log2_pmax = 0;   // keeps chained FP4 requant output in range
    const reg_t scale_dram = gemmini_state.mx_scale_dram;
    for (int m = 0; m < M_DIM; m++) {
      for (int bi = 0; bi < N_blocks; bi++) {
        float vals[32];
        float max_abs = 0.0f;
        for (int j = bi * GROUP_OUT; j < (bi + 1) * GROUP_OUT; j++) {
          const size_t idx = smem_base + (size_t)m * N_DIM + j;
          float v = bf16_to_f32(gemmini_state.mx_smem[idx]);
          vals[j - bi * GROUP_OUT] = v;
          float a = fabsf(v);
          if (a > max_abs) max_abs = a;
        }
        uint8_t scale_code;
        if (max_abs == 0.0f) {
          scale_code = 0;
        } else {
          int max_exp = (int)floorf(log2f(max_abs));
          int s = (max_exp - log2_pmax) + 127;
          if (s < 0) s = 0;
          if (s > 254) s = 254;
          scale_code = (uint8_t)s;
        }
        if (scale_dram != 0) {
          p->get_mmu()->store<uint8_t>(scale_dram + (reg_t)bi * M_DIM + m, scale_code);   // block-major [GN][M]
        }
        // resident: also write the act-scale window transposed [GN][M] for the next matmul
        if (gemmini_state.mx_loop_scale_resident) {
          const size_t a_off_out = (size_t)(1 - gemmini_state.mx_scale_act_sel) * 4096 + (size_t)bi * (size_t)M_DIM + (size_t)m;   // the act half not read
          if (a_off_out >= gemmini_state.mx_scale_a_mem.size())
            gemmini_state.mx_scale_a_mem.resize(a_off_out + 1, 0x7f);
          gemmini_state.mx_scale_a_mem[a_off_out] = scale_code;
          mx_scale_tag(false, a_off_out, 1);
        }
        float scale = fpe8m0_decode(scale_code);
        for (int jj = 0; jj < GROUP_OUT; jj++) {
          const int j = bi * GROUP_OUT + jj;
          // bf16(v / scale) -> E2M1
          uint16_t scaled_bf16 = f32_to_bf16_rne(vals[jj] / scale);
          uint8_t code = mx::bf16_bits_to_fp4_e2m1_code(scaled_bf16);
          const size_t byte_pos = (size_t)(m >> 1) * N_DIM + j;
          const size_t u16_idx  = smem_base + byte_pos / 2;
          uint16_t cur = gemmini_state.mx_smem[u16_idx];
          uint8_t byte = (byte_pos & 1) ? ((cur >> 8) & 0xFF) : (cur & 0xFF);
          if (m & 1) byte = (uint8_t)((byte & 0x0F) | ((code & 0xF) << 4));
          else       byte = (uint8_t)((byte & 0xF0) |  (code & 0xF));
          if (byte_pos & 1) cur = (uint16_t)((cur & 0x00FF) | ((uint16_t)byte << 8));
          else              cur = (uint16_t)((cur & 0xFF00) |  (uint16_t)byte);
          gemmini_state.mx_smem[u16_idx] = cur;
        }
      }
    }
  
  };

  // E4M3 requant of block (m, bi): files its E8M0 scale and returns the 32 codes
  auto e4m3_block_requant = [&](int m, int bi, int M_DIM, int N_DIM, uint8_t *out) {
    const int GROUP_OUT = 32;
    const reg_t scale_dram = gemmini_state.mx_scale_dram;
    // block max; NaN/Inf tracked separately so they propagate
    float max_abs = 0.0f;
    bool has_nan = false, has_inf = false;
    for (int j = bi * GROUP_OUT; j < (bi + 1) * GROUP_OUT; j++) {
      const size_t idx = smem_base + (size_t)m * N_DIM + j;
      float v = bf16_to_f32(relu_bf16(gemmini_state.mx_smem[idx]));
      if (std::isnan(v)) { has_nan = true; continue; }
      if (std::isinf(v)) { has_inf = true; continue; }
      float a = fabsf(v);
      if (a > max_abs) max_abs = a;
    }
    // X = 2^floor(log2(max(amax, FLT_EPSILON))), no -emax term (RTL log2_pmax_floor = 0); all-zero block -> code 104
    uint8_t scale_code;
    float scale;
    if (has_nan || has_inf) {
      scale_code = 0xFF;                    // E8M0 NaN -- the only out-of-band code E8M0 has
      // /inf sends finite values to 0 and inf to NaN; /nan sends all to NaN
      scale = has_nan ? (float)NAN : (float)INFINITY;
    } else {
      const float amax = (max_abs < FLT_EPSILON) ? FLT_EPSILON : max_abs;
      int s = (int)floorf(log2f(amax)) + 127;
      if (s < 0) s = 0;
      if (s > 254) s = 254;
      scale_code = (uint8_t)s;
      scale = ldexpf(1.0f, (int)scale_code - 127);
    }
    if (scale_dram != 0) {
      p->get_mmu()->store<uint8_t>(scale_dram + (reg_t)bi * M_DIM + m, scale_code);   // block-major [GN][M]
    }
    // resident: also write the act-scale window transposed [GN][M] for the next matmul
    if (gemmini_state.mx_loop_scale_resident) {
      const size_t a_off_out = (size_t)(1 - gemmini_state.mx_scale_act_sel) * 4096 + (size_t)bi * (size_t)M_DIM + (size_t)m;   // the act half not read
      if (a_off_out >= gemmini_state.mx_scale_a_mem.size())
        gemmini_state.mx_scale_a_mem.resize(a_off_out + 1, 0x7f);
      gemmini_state.mx_scale_a_mem[a_off_out] = scale_code;
      mx_scale_tag(false, a_off_out, 1);
    }
    for (int jj = 0; jj < GROUP_OUT; jj++)
      out[jj] = mx::fp8_e4m3_to_code(bf16_to_f32(relu_bf16(gemmini_state.mx_smem[smem_base + (size_t)m * N_DIM + bi * GROUP_OUT + jj])) / scale);
  };

  if (actf == 0 && !gemmini_state.mx_fp8_altfmt && !gemmini_state.mx_lut_a_loaded) {
    // E4M3-single act (1 row/lane) x single weight (DIM-wide tile) or quad weight (2*DIM-wide)
    const bool wgt_quad = (wgtf != 0) || gemmini_state.mx_wgt_altfmt || gemmini_state.mx_lut_b_loaded;
    const int TM = dim;
    const int TN = wgt_quad ? 2*dim : dim;
    const uint32_t B_sp = gemmini_state.mx_loop_b_spad - (uint32_t)TK * TJ * dim;
    const int M_DIM = TI * TM;
    const int N_DIM = TJ * TN;
    clear_smem_if_overwrite(M_DIM, N_DIM);

    // single x single: RTL ScaleFactorMem address, tile counters wrap at CONFIG_SCALE_MEM bounds and persist across loops
    const bool sc_rtl = !wgt_quad;
    int sc_kshift = 0;
    while ((dim << sc_kshift) < GROUP) sc_kshift++;
    const size_t SC_HALF = 4096;
    const uint16_t sc_lbi = gemmini_state.mx_tiles_I ? gemmini_state.mx_tiles_I : 1;
    const uint16_t sc_lbj = gemmini_state.mx_tiles_J ? gemmini_state.mx_tiles_J : 1;
    const uint16_t sc_lbk = gemmini_state.mx_tiles_K ? gemmini_state.mx_tiles_K : 1;
    uint16_t &sc_ci = gemmini_state.mx_sc_ci, &sc_cj = gemmini_state.mx_sc_cj, &sc_ck = gemmini_state.mx_sc_ck;

    for (uint16_t k_outer = 0; k_outer < TK; k_outer++) {
      const size_t group = (size_t)(k_outer * dim) / GROUP;
      for (uint16_t j = 0; j < TJ; j++) {
        for (uint16_t i = 0; i < TI; i++) {
          const uint32_t A_t = A_sp + (i * TK + k_outer) * dim;
          const uint32_t B_t = B_sp + (k_outer * TJ + j) * dim;
          const size_t sc_kb = (size_t)(sc_ck >> sc_kshift);
          const size_t sc_a = gemmini_state.mx_scale_act_sel * SC_HALF + ((size_t)sc_lbi * sc_kb + sc_ci) * dim;
          const size_t sc_b = gemmini_state.mx_scale_wgt_sel * SC_HALF + ((size_t)sc_lbj * sc_kb + sc_cj) * dim;
          std::vector<std::vector<float>> Ct(TM, std::vector<float>(TN, 0.0f));
          for (int kk = 0; kk < dim; kk++) {
            float *A_col = A_col_buf.data(), *B_row = B_row_buf.data();
            for (int r = 0; r < TM; r++)
              A_col[r] = mx_single_decode(gemmini_state.spad.at(A_t + r).at(kk), gemmini_state.mx_act_fp6d);
            for (int c = 0; c < TN; c++) {
              if (wgt_quad) {
                uint8_t byte = (uint8_t)gemmini_state.spad.at(B_t + kk).at(c >> 1);
                uint8_t nib  = (c & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
                B_row[c] = decode_B_nib(nib, j * TN + c, k_outer);
              } else {
                B_row[c] = mx_single_decode(gemmini_state.spad.at(B_t + kk).at(c), gemmini_state.mx_wgt_fp6d);
              }
            }
            const int ae = acc_e[kk], am = acc_m[kk];
            for (int r = 0; r < TM; r++)
              for (int c = 0; c < TN; c++) {
                float p  = mx_product_quantize_trunc(A_col[r] * B_row[c], prod_e[kk], prod_m[kk]);
                float Cq = fp_quantize_rne(Ct[r][c], ae, am);
                float pq = fp_quantize_rne(p, ae, am);
                Ct[r][c] = fp_add_exact(Cq, pq, ae, am);
              }
          }
          for (int r = 0; r < TM; r++)
            for (int c = 0; c < TN; c++) {
              const size_t a_off = sc_rtl ? sc_a + r : gemmini_state.mx_scale_act_sel * SC_HALF + group * (size_t)M_DIM + (size_t)(i*TM + r);
              const size_t b_off = sc_rtl ? sc_b + c : gemmini_state.mx_scale_wgt_sel * SC_HALF + group * (size_t)N_DIM + (size_t)(j*TN + c);
              const uint8_t sa = mx_scale_rd(false, a_off);
              const uint8_t sb = mx_scale_rd(true, b_off);
              int e = (int)sa + (int)sb - 127;
              uint8_t s_code = (e < 0) ? 0 : (e > 254 ? 254 : (uint8_t)e);
              float s = fpe8m0_decode(s_code);
              float scaled = bf16_round(Ct[r][c] * s);
              const size_t idx = smem_base + (size_t)(i*TM + r) * N_DIM + (j*TN + c);
              if (idx >= gemmini_state.mx_smem.size()) continue;
              float prev = bf16_to_f32(gemmini_state.mx_smem[idx]);
              gemmini_state.mx_smem[idx] = f32_to_bf16_rne(bf16_accum_add(prev, scaled));
            }
          if (sc_rtl) {   // one counter step per tile, in the RTL's order (i, then j, then k)
            if (sc_ci + 1 < sc_lbi) sc_ci++;
            else {
              sc_ci = 0;
              if (sc_cj + 1 < sc_lbj) sc_cj++;
              else { sc_cj = 0; sc_ck = (sc_ck + 1 < sc_lbk) ? sc_ck + 1 : 0; }
            }
          }
        }
      }
    }

    // E4M3 requant: BF16 tile -> packed FP8 codes in place + E8M0 scales to mx_scale_dram
    if (gemmini_state.mx_out_fmt == 0) {
      const int GROUP_OUT = 32;
      const int N_blocks = N_DIM / GROUP_OUT;
      for (int m = 0; m < M_DIM; m++) {
        for (int bi = 0; bi < N_blocks; bi++) {
          uint8_t codes[32];
          e4m3_block_requant(m, bi, M_DIM, N_DIM, codes);
          for (int jj = 0; jj < GROUP_OUT; jj++) {
            const int j = bi * GROUP_OUT + jj;
            uint8_t code = codes[jj];
            const size_t byte_idx = (size_t)m * N_DIM + j;
            const size_t u16_idx  = smem_base + byte_idx / 2;
            uint16_t cur = gemmini_state.mx_smem[u16_idx];
            if (byte_idx & 1) cur = (cur & 0x00FF) | ((uint16_t)code << 8);
            else              cur = (cur & 0xFF00) |  (uint16_t)code;
            gemmini_state.mx_smem[u16_idx] = cur;
          }
        }
      }
    }
    deposit_to_spad(M_DIM, N_DIM);
    return;
  }

  if (actf == 1 || (actf == 0 && (gemmini_state.mx_lut_a_loaded || gemmini_state.mx_fp8_altfmt))) {
    // quad LUT act (2 rows/lane, 4-bit indices) x quad weight or E4M3-single weight
    const bool wgt_single = (wgtf == 0) && !gemmini_state.mx_wgt_altfmt && !gemmini_state.mx_lut_b_loaded;
    const int TM = 2*dim;
    const int TN = wgt_single ? dim : 2*dim;
    const uint32_t B_sp = gemmini_state.mx_loop_b_spad - (uint32_t)TK * TJ * dim;
    const int M_DIM = TI * TM;
    const int N_DIM = TJ * TN;
    clear_smem_if_overwrite(M_DIM, N_DIM);
    const int G = gemmini_state.mx_lut_update_granularity;
    // fp8: E5M2 if altfmt else E4M3; fp6: E2M3 if altfmt else E3M2
    float (*lut_decode)(uint8_t) = (actf == 0)
      ? (gemmini_state.mx_fp8_altfmt ? fp8_e5m2_decode : fp8_e4m3_decode)
      : (gemmini_state.mx_fp8_altfmt ? fp6_e2m3_decode : fp6_e3m2_decode);

    for (uint16_t k_outer = 0; k_outer < TK; k_outer++) {
      const size_t group = (size_t)(k_outer * dim) / GROUP;
      for (uint16_t j = 0; j < TJ; j++) {
        for (uint16_t i = 0; i < TI; i++) {
          const uint32_t A_t = A_sp + (i * TK + k_outer) * dim;
          const uint32_t B_t = B_sp + (k_outer * TJ + j) * dim;
          std::vector<std::vector<float>> Ct(TM, std::vector<float>(TN, 0.0f));
          for (int kk = 0; kk < dim; kk++) {
            float *A_col = A_col_buf.data(), *B_row = B_row_buf.data();
            for (int m = 0; m < TM; m++) {
              uint8_t byte = (uint8_t)gemmini_state.spad.at(A_t + (m >> 1)).at(kk);
              uint8_t nib = (m & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
              const size_t lut_idx = (size_t)((i * TM + m) >> G);
              const uint8_t code = gemmini_state.mx_lut_a[lut_idx * 16 + nib];
              A_col[m] = lut_decode(code);
            }
            for (int n = 0; n < TN; n++) {
              if (wgt_single) {
                B_row[n] = mx_single_decode((uint8_t)gemmini_state.spad.at(B_t + kk).at(n), gemmini_state.mx_wgt_fp6d);
              } else {
                uint8_t byte = (uint8_t)gemmini_state.spad.at(B_t + kk).at(n >> 1);
                uint8_t nib = (n & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
                B_row[n] = decode_B_nib(nib, j * TN + n, k_outer);
              }
            }
            const int ae = acc_e[kk], am = acc_m[kk];
            for (int r = 0; r < TM; r++)
              for (int c = 0; c < TN; c++) {
                float p  = mx_product_quantize_trunc(A_col[r] * B_row[c], prod_e[kk], prod_m[kk]);
                float Cq = fp_quantize_rne(Ct[r][c], ae, am);
                float pq = fp_quantize_rne(p, ae, am);
                Ct[r][c] = fp_add_exact(Cq, pq, ae, am);
              }
          }
          for (int r = 0; r < TM; r++)
            for (int c = 0; c < TN; c++) {
              const size_t a_off = gemmini_state.mx_scale_act_sel * 4096 + group * (size_t)M_DIM + (size_t)(i*TM + r);
              const size_t b_off = gemmini_state.mx_scale_wgt_sel * 4096 + group * (size_t)N_DIM + (size_t)(j*TN + c);
              const uint8_t sa = mx_scale_rd(false, a_off);
              const uint8_t sb = mx_scale_rd(true, b_off);
              int e = (int)sa + (int)sb - 127;
              uint8_t s_code = (e < 0) ? 0 : (e > 254 ? 254 : (uint8_t)e);
              float s = fpe8m0_decode(s_code);
              float scaled = bf16_round(Ct[r][c] * s);
              const size_t idx = smem_base + (size_t)(i*TM + r) * N_DIM + (j*TN + c);
              if (idx >= gemmini_state.mx_smem.size()) continue;
              float prev = bf16_to_f32(gemmini_state.mx_smem[idx]);
              gemmini_state.mx_smem[idx] = f32_to_bf16_rne(bf16_accum_add(prev, scaled));
            }
        }
      }
    }

    // FP4 requant output: direct E2M1 codes
    if (gemmini_state.mx_out_fmt == 2) {
      fp4_requant_post(M_DIM, N_DIM);
      deposit_to_spad(M_DIM, N_DIM);
      return;
    }

    // 4-bit LUT requant (E5M2, E4M3-quad, E3M2, E2M3): nearest index in the row's C_lut, nibble-packed HW-tiled
    const bool alt_out       = gemmini_state.mx_fp8_altfmt != 0;
    const bool out_e5m2      = (gemmini_state.mx_out_fmt == 0) && alt_out;
    const bool out_e4m3_quad = (gemmini_state.mx_out_fmt == 0) && !alt_out;
    const bool out_e2m3      = (gemmini_state.mx_out_fmt == 1) && alt_out;
    const bool out_e3m2      = (gemmini_state.mx_out_fmt == 1) && !alt_out;
    if (out_e5m2 || out_e4m3_quad || out_e2m3 || out_e3m2) {
      const int GROUP_OUT = 32;
      const int N_blocks  = N_DIM / GROUP_OUT;
      // log2_pmax = 0 so a chained requant result stays in range
      const int log2_pmax = 0;
      const reg_t scale_dram = gemmini_state.mx_scale_dram;
      for (int m = 0; m < M_DIM; m++) {
        const size_t lut_idx = (size_t)(m >> G);
        const uint8_t *lut_codes = &gemmini_state.mx_lut_c[lut_idx * 16];
        for (int bi = 0; bi < N_blocks; bi++) {
          float vals[32];
          float max_abs = 0.0f;
          for (int jj = 0; jj < GROUP_OUT; jj++) {
            const int j = bi * GROUP_OUT + jj;
            float v = bf16_to_f32(gemmini_state.mx_smem[smem_base + (size_t)m * N_DIM + j]);
            vals[jj] = v;
            float a = fabsf(v);
            if (a > max_abs) max_abs = a;
          }
          uint8_t scale_code;
          if (max_abs == 0.0f) {
            scale_code = 0;
          } else {
            int max_exp = (int)floorf(log2f(max_abs));
            int s = (max_exp - log2_pmax) + 127;
            if (s < 0) s = 0;
            if (s > 254) s = 254;
            scale_code = (uint8_t)s;
          }
          if (scale_dram != 0) {
            p->get_mmu()->store<uint8_t>(scale_dram + (reg_t)bi * M_DIM + m, scale_code);   // block-major [GN][M]
          }
          // resident: also write the act-scale window transposed [GN][M] for the next matmul
          if (gemmini_state.mx_loop_scale_resident) {
            const size_t a_off_out = (size_t)(1 - gemmini_state.mx_scale_act_sel) * 4096 + (size_t)bi * (size_t)M_DIM + (size_t)m;   // the act half not read
            if (a_off_out >= gemmini_state.mx_scale_a_mem.size())
              gemmini_state.mx_scale_a_mem.resize(a_off_out + 1, 0x7f);
            gemmini_state.mx_scale_a_mem[a_off_out] = scale_code;
            mx_scale_tag(false, a_off_out, 1);
          }
          float scale = fpe8m0_decode(scale_code);
          for (int jj = 0; jj < GROUP_OUT; jj++) {
            const int j = bi * GROUP_OUT + jj;
            float scaled = vals[jj] / scale;
            uint16_t scaled_bf16 = f32_to_bf16_rne(scaled);
            uint8_t elem_code = out_e5m2      ? bf16_bits_to_e5m2_code(scaled_bf16)
                              : out_e4m3_quad ? fp8_e4m3_to_code(bf16_to_f32(scaled_bf16))
                              : out_e2m3      ? bf16_bits_to_fp6_e2m3_code(scaled_bf16)
                                              : bf16_bits_to_fp6_e3m2_code(scaled_bf16);
            uint8_t code = (uint8_t)(out_e5m2      ? fp8_e5m2_nearest_finder(elem_code, lut_codes)
                                   : out_e4m3_quad ? fp8_e4m3_nearest_finder(elem_code, lut_codes)
                                   : out_e2m3      ? fp6e2m3_nearest_finder(elem_code, lut_codes)
                                                   : fp6e3m2_nearest_finder(elem_code, lut_codes));
            const size_t byte_pos = (size_t)(m >> 1) * N_DIM + j;
            const size_t u16_idx  = smem_base + byte_pos / 2;
            uint16_t cur = gemmini_state.mx_smem[u16_idx];
            uint8_t byte = (byte_pos & 1) ? ((cur >> 8) & 0xFF) : (cur & 0xFF);
            if (m & 1) byte = (uint8_t)((byte & 0x0F) | ((code & 0xF) << 4));
            else       byte = (uint8_t)((byte & 0xF0) |  (code & 0xF));
            if (byte_pos & 1) cur = (uint16_t)((cur & 0x00FF) | ((uint16_t)byte << 8));
            else              cur = (uint16_t)((cur & 0xFF00) |  (uint16_t)byte);
            gemmini_state.mx_smem[u16_idx] = cur;
          }
        }
      }
    }
    deposit_to_spad(M_DIM, N_DIM);
    return;
  }

  if (actf == 2) {
    // FP4 act (quad, 2 rows/lane) x quad weight or E4M3-single weight
    const bool wgt_single = (wgtf == 0) && !gemmini_state.mx_wgt_altfmt && !gemmini_state.mx_lut_b_loaded;
    const int TM = 2*dim;
    const int TN = wgt_single ? dim : 2*dim;
    const uint32_t B_sp = gemmini_state.mx_loop_b_spad - (uint32_t)TK * TJ * dim;
    const int M_DIM = TI * TM;
    const int N_DIM = TJ * TN;
    clear_smem_if_overwrite(M_DIM, N_DIM);

    for (uint16_t k_outer = 0; k_outer < TK; k_outer++) {
      const size_t group = (size_t)(k_outer * dim) / GROUP;
      for (uint16_t j = 0; j < TJ; j++) {
        for (uint16_t i = 0; i < TI; i++) {
          const uint32_t A_t = A_sp + (i * TK + k_outer) * dim;
          const uint32_t B_t = B_sp + (k_outer * TJ + j) * dim;
          std::vector<std::vector<float>> Ct(TM, std::vector<float>(TN, 0.0f));
          for (int kk = 0; kk < dim; kk++) {
            float *A_col = A_col_buf.data(), *B_row = B_row_buf.data();
            for (int m = 0; m < TM; m++) {
              uint8_t byte = (uint8_t)gemmini_state.spad.at(A_t + (m >> 1)).at(kk);
              uint8_t nib = (m & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
              A_col[m] = fp4_e2m1_decode(nib);
            }
            for (int n = 0; n < TN; n++) {
              if (wgt_single) {
                B_row[n] = mx_single_decode((uint8_t)gemmini_state.spad.at(B_t + kk).at(n), gemmini_state.mx_wgt_fp6d);
              } else {
                uint8_t byte = (uint8_t)gemmini_state.spad.at(B_t + kk).at(n >> 1);
                uint8_t nib = (n & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
                B_row[n] = decode_B_nib(nib, j * TN + n, k_outer);
              }
            }
            const int ae = acc_e[kk], am = acc_m[kk];
            for (int r = 0; r < TM; r++)
              for (int c = 0; c < TN; c++) {
                float p  = mx_product_quantize_trunc(A_col[r] * B_row[c], prod_e[kk], prod_m[kk]);
                float Cq = fp_quantize_rne(Ct[r][c], ae, am);
                float pq = fp_quantize_rne(p, ae, am);
                Ct[r][c] = fp_add_exact(Cq, pq, ae, am);
              }
          }
          for (int r = 0; r < TM; r++)
            for (int c = 0; c < TN; c++) {
              const size_t a_off = gemmini_state.mx_scale_act_sel * 4096 + group * (size_t)M_DIM + (size_t)(i*TM + r);
              const size_t b_off = gemmini_state.mx_scale_wgt_sel * 4096 + group * (size_t)N_DIM + (size_t)(j*TN + c);
              const uint8_t sa = mx_scale_rd(false, a_off);
              const uint8_t sb = mx_scale_rd(true, b_off);
              int e = (int)sa + (int)sb - 127;
              uint8_t s_code = (e < 0) ? 0 : (e > 254 ? 254 : (uint8_t)e);
              float s = fpe8m0_decode(s_code);
              float scaled = bf16_round(Ct[r][c] * s);
              const size_t idx = smem_base + (size_t)(i*TM + r) * N_DIM + (j*TN + c);
              if (idx >= gemmini_state.mx_smem.size()) continue;
              float prev = bf16_to_f32(gemmini_state.mx_smem[idx]);
              gemmini_state.mx_smem[idx] = f32_to_bf16_rne(bf16_accum_add(prev, scaled));
            }
        }
      }
    }

    if (gemmini_state.mx_out_fmt == 2) fp4_requant_post(M_DIM, N_DIM);
    deposit_to_spad(M_DIM, N_DIM);
    return;
  }
}

template <class Tr>
void gemmini_t<Tr>::loop_conv_ws(reg_t rs1, reg_t rs2) {
  const bool no_bias = rs1 & 1;
  const bool wrot180 = (rs1 >> 1) & 1;
  const bool trans_output_1203 = (rs1 >> 2) & 1;
  const bool trans_weight_1203 = (rs1 >> 3) & 1;
  const bool trans_weight_0132 = (rs1 >> 4) & 1;
  const bool trans_input_3120 = (rs1 >> 5) & 1;
  const bool dw = (rs1 >> 6) & 1;
  uint8_t max_pixels_per_row = (rs1 >> 8) & 0xFF;
  const bool no_pool = rs2 & 1;
  const bool downsample = (rs2 >> 1) & 1;
  const bool input_dilated = (rs2 >> 2) & 1;
  const bool activation = (rs2 >> 3) & 3;
  uint8_t a_spad_id = (rs1 >> 18) & 0b11;
  uint8_t b_spad_id = (rs1 >> 16) & 0b11;

  if (max_pixels_per_row == 0)
    max_pixels_per_row = 1;

#ifndef HAS_FIRST_LAYER_OPTIMIZATIONS
  assert(max_pixels_per_row <= 1, "If Gemmini is built without first-layer optimizations, then 'max_pixels_per_row' cannot be larger than 1\n");
#endif

  const uint16_t batch_size = gemmini_state.loop_conv_ws_batch_size;
  const uint16_t in_col_dim = gemmini_state.loop_conv_ws_in_col_dim;
  const uint16_t in_row_dim = gemmini_state.loop_conv_ws_in_row_dim;
  const uint16_t in_channels = gemmini_state.loop_conv_ws_in_channels;
  const uint16_t out_channels = gemmini_state.loop_conv_ws_out_channels;
  const uint16_t in_stride = gemmini_state.loop_conv_ws_in_stride;
  const uint16_t out_stride = gemmini_state.loop_conv_ws_out_stride;
  const uint16_t weight_stride = gemmini_state.loop_conv_ws_weight_stride;
  const uint16_t out_col_dim = gemmini_state.loop_conv_ws_out_col_dim;
  const uint16_t pool_out_col_dim = gemmini_state.loop_conv_ws_pool_out_col_dim;
  const uint16_t out_row_dim = gemmini_state.loop_conv_ws_out_row_dim;
  const uint16_t pool_out_row_dim = gemmini_state.loop_conv_ws_pool_out_row_dim;
  const uint16_t stride = gemmini_state.loop_conv_ws_stride;
  const uint16_t padding = gemmini_state.loop_conv_ws_padding;
  const uint16_t kernel_dim = gemmini_state.loop_conv_ws_kernel_dim;
  const uint16_t kernel_dilation = gemmini_state.loop_conv_ws_kernel_dilation;
  const uint16_t pool_size = gemmini_state.loop_conv_ws_pool_size;
  const uint16_t pool_stride = gemmini_state.loop_conv_ws_pool_stride;
  const uint16_t pool_padding = gemmini_state.loop_conv_ws_pool_padding;
  const uint16_t batches = gemmini_state.loop_conv_ws_batches;
  const uint16_t porows = gemmini_state.loop_conv_ws_porows;
  const uint16_t pocols = gemmini_state.loop_conv_ws_pocols;
  const uint16_t pochs = gemmini_state.loop_conv_ws_pochs;
  const uint16_t krows = gemmini_state.loop_conv_ws_krows;
  const uint16_t kcols = gemmini_state.loop_conv_ws_kcols;
  const uint16_t kchs = gemmini_state.loop_conv_ws_kchs;
  const uint16_t lpad = gemmini_state.loop_conv_ws_lpad;
  const uint16_t rpad = gemmini_state.loop_conv_ws_rpad;
  const uint16_t upad = gemmini_state.loop_conv_ws_upad;
  const uint16_t dpad = gemmini_state.loop_conv_ws_dpad;
  const uint16_t plpad = gemmini_state.loop_conv_ws_plpad;
  const uint16_t prad = gemmini_state.loop_conv_ws_prad;
  const uint16_t pupad = gemmini_state.loop_conv_ws_pupad;
  const uint16_t pdpad = gemmini_state.loop_conv_ws_pdpad;
  const uint16_t orows = gemmini_state.loop_conv_ws_orows;
  const uint16_t ocols = gemmini_state.loop_conv_ws_ocols;
  const uint64_t weights = gemmini_state.loop_conv_ws_weights;
  const uint64_t output = gemmini_state.loop_conv_ws_output;
  const uint64_t bias = gemmini_state.loop_conv_ws_bias;
  const uint64_t input = gemmini_state.loop_conv_ws_input;

  const uint16_t ochs = pochs;

  assert(!input_dilated || stride == 1);

  // Calculate image dimensions
  // Note: "irows" and "icols" includes padding
  const int16_t dilated_krows = krows + (kernel_dilation - 1)*(krows - 1);
  const int16_t dilated_kcols = kcols + (kernel_dilation - 1)*(kcols - 1);
  const int16_t irows_without_dilation = orows * stride + dilated_krows - 1; // - 2 * padding;
  const int16_t icols_without_dilation = ocols * stride + dilated_kcols - 1; // - 2 * padding;
  const int16_t irows_unpadded_without_dilation = irows_without_dilation - upad - dpad;
  const int16_t icols_unpadded_without_dilation = icols_without_dilation - lpad - rpad;
  const int16_t ichs = kchs;

#define UNDILATED(x) (((x) + (input_dilated)) >> (input_dilated))

  const int16_t irows_unpadded = input_dilated ? (irows_unpadded_without_dilation+1)/2 : irows_unpadded_without_dilation;
  const int16_t icols_unpadded = input_dilated ? (icols_unpadded_without_dilation+1)/2 : icols_unpadded_without_dilation;

  const int16_t irows = input_dilated ? irows_unpadded + UNDILATED(upad) + UNDILATED(dpad) : irows_without_dilation;
  const int16_t icols = input_dilated ? icols_unpadded + UNDILATED(lpad) + UNDILATED(rpad) : icols_without_dilation;

  const int out_channels_per_bank = ochs / dim + (ochs % dim != 0);
  const int in_channels_per_bank = kchs / dim + (kchs % dim != 0);
  const int B_rows = trans_weight_0132 ?
      in_channels_per_bank * kcols * krows * ochs :
      out_channels_per_bank * kcols * krows * kchs;

  static uint32_t D_sp_addr_row = 0;
  static uint32_t C_sp_addr_row = 0;

  uint32_t A_sp_addr_start = 0;
  uint32_t B_sp_addr_start = sp_rows / 2 - B_rows;
  const uint32_t D_sp_addr_start = (1 << (ADDR_LEN - 1)) + D_sp_addr_row;
  const uint32_t C_sp_addr_start = (3 << (ADDR_LEN - 2)) + C_sp_addr_row;
  if(a_spad_id == 2) A_sp_addr_start = sp_rows / 2;
  if(b_spad_id == 2) B_sp_addr_start = sp_rows - B_rows;
  if (bias != 0) {
    D_sp_addr_row = (D_sp_addr_row + acc_rows / 2) % acc_rows;
  }

  if (output != 0) {
    C_sp_addr_row = (C_sp_addr_row + acc_rows / 2) % acc_rows;
  }

  const uint32_t GARBAGE_ADDR = ~0;

  // mvin bias
  if (bias != 0) {
    // TODO we probably don't need quite this many nested loops for this part

    const int max_ochs_per_mvin = ochs < max_block_len_acc * dim ? ochs :
      max_block_len_acc * dim;

    // gemmini_extended4_config_ld(0, MVIN_SCALE_IDENTITY, false, batches * orows * ocols, 2);
    config(((uint64_t)scale_t_to_scale_t_bits(MVIN_SCALE_IDENTITY) << 32) |
      ((uint64_t)(batches * orows * ocols) << 16) |
      (1 << 8) |
      (2 << 3) | 1,
      0);

    for (int b = 0; b < batches; b++)
      for (int orow = 0; orow < orows; orow++)
        for (int ocol = 0; ocol < ocols; ocol += dim) {
          const int I = ocols - ocol > dim ? dim : ocols - ocol;

          for (int och = 0; och < ochs; och += max_ochs_per_mvin) {
            const int J = ochs - och > max_ochs_per_mvin ? max_ochs_per_mvin : ochs - och;

            const uint32_t D_sp_addr = D_sp_addr_start + (och / dim) * batches * orows * ocols + b * orows * ocols + orow * ocols + ocol;

            mvin(no_bias ? 0 : bias + och * sizeof(acc_t),
              ((uint64_t)I << 48) | ((uint64_t)J << 32) | D_sp_addr,
              2);
          }
        }
  }

#define DS(x) ((x) >> (downsample))
#define US(x) ((x) << (downsample))

  // mvin input
  if(input != 0){
    int16_t max_chs_per_mvin = ichs < max_block_len * dim ? ichs :
      max_block_len * dim;
    if (trans_input_3120) {
      max_chs_per_mvin = batches < max_block_len * dim ? batches :
        max_block_len * dim;
    }

    const uint32_t dram_stride = trans_input_3120 ?
      batch_size * sizeof(elem_dram_t) :
      in_stride * sizeof(elem_dram_t);

    const int spad_stride = trans_input_3120 ?
      ichs * DS(irows) * DS(icols) :
      batches * DS(irows) * DS(icols);

    // gemmini_extended5_config_ld(dram_stride << downsample, MVIN_SCALE_IDENTITY, false, spad_stride, max_pixels_per_row, 0);
    config(((uint64_t)scale_t_to_scale_t_bits(MVIN_SCALE_IDENTITY) << 32) |
      ((uint64_t)(spad_stride) << 16) |
      ((uint64_t)(max_pixels_per_row) << 8) |
      (0 << 3) | 1,
      US(dram_stride));

    const int b_it = trans_input_3120 ? max_chs_per_mvin : 1;
    const int ich_it = trans_input_3120 ? 1 : max_chs_per_mvin;

    for (int16_t b = 0; b < batches; b += b_it)
      for (int16_t irow = -UNDILATED(upad); irow < irows_unpadded + UNDILATED(dpad); irow += US(1)) {
        const int16_t irow_padded = irow + UNDILATED(upad);

        for (int16_t icol = -UNDILATED(lpad); icol < icols_unpadded + UNDILATED(rpad);) {
          // TODO There might be some unnecessary mvins here at the edge of the image

          int16_t I = icols_unpadded - icol > US(dim) ? US(dim) : icols_unpadded - icol;

          if (icol < 0) {
            I = -icol > dim ? dim : -icol;
          } else if (icol >= icols_unpadded) {
            I = icols_unpadded + UNDILATED(rpad) - icol > dim ? dim : icols_unpadded + UNDILATED(rpad) - icol;
          }

          const int16_t icol_padded = icol + UNDILATED(lpad);

          for (int16_t ich = 0; ich < ichs; ich += ich_it) {
            int16_t K = ichs - ich > max_chs_per_mvin ?
              max_chs_per_mvin : ichs - ich;
            if (trans_input_3120) {
              K = batches - b > max_chs_per_mvin ?
                max_chs_per_mvin : batches - b;
            }

            uint32_t A_sp_addr = A_sp_addr_start + (ich / dim) * spad_stride + b * DS(irows) * DS(icols) + DS(irow_padded) * DS(icols) + DS(icol_padded);
            if (trans_input_3120) {
              A_sp_addr = A_sp_addr_start + (b / dim) * spad_stride + ich * DS(irows) * DS(icols) + DS(irow_padded) * DS(icols) + DS(icol_padded);
            }

            const bool is_zeros = irow < 0 || irow >= irows_unpadded || icol < 0 || icol >= icols_unpadded;

            uint64_t in = input + ((b*in_row_dim*in_col_dim + irow*in_col_dim + icol) * in_stride + ich) * sizeof(elem_dram_t);
            if (is_zeros) {
              in = 0;
            } else if (trans_input_3120) {
              in = input + ((ich*in_row_dim*in_col_dim + irow*in_col_dim + icol) * batch_size + b) * sizeof(elem_dram_t);
            }

            // gemmini_extended_mvin(in,
            //     A_sp_addr,
            //     K, I);
            mvin(in,
              ((uint64_t)(DS(I)) << 48) | ((uint64_t)K << 32) | A_sp_addr,
              0);
          }

          icol += I;
        }
      }
  }

  // mvin weights
  if (weights != 0){
    uint16_t max_chs_per_mvin = ochs < max_block_len * dim ? ochs :
      max_block_len * dim;
    if (trans_weight_0132) {
      max_chs_per_mvin = kchs < max_block_len * dim ? kchs :
          max_block_len * dim;
    }

    size_t dram_stride = weight_stride * sizeof(elem_dram_t);
    if (dw) {
      dram_stride = sizeof(elem_dram_t);
    } else if (trans_weight_1203) {
      dram_stride = kernel_dim * kernel_dim * out_channels * sizeof(elem_dram_t);
    } else if (trans_weight_0132) {
      dram_stride = in_channels * sizeof(elem_dram_t);
    }

    const size_t spad_block_stride = trans_weight_0132 ?
      krows * kcols * ochs : krows * kcols * kchs;

    // gemmini_extended4_config_ld(out_channels * sizeof(elem_t), MVIN_SCALE_IDENTITY, false, krows * kcols * kchs, 1);
    config(((uint64_t)scale_t_to_scale_t_bits(MVIN_SCALE_IDENTITY) << 32) |
      ((uint64_t)(spad_block_stride) << 16) |
      (1 << 8) |
      (1 << 3) | 1,
      dram_stride);

    const size_t och_it = trans_weight_0132 ? dim : max_chs_per_mvin;
    const size_t kch_it = trans_weight_0132 ? max_chs_per_mvin : dim;

    for (uint16_t och = 0; och < ochs; och += och_it) {
      for (uint16_t krow = 0; krow < krows; krow++)
        for (uint16_t kcol = 0; kcol < kcols; kcol++)
          for (uint16_t kch = 0; kch < kchs; kch += kch_it) {
            uint16_t K = kchs - kch > dim ? dim : kchs - kch;
            uint16_t J = ochs - och > max_chs_per_mvin ? max_chs_per_mvin : ochs - och;
            if (trans_weight_0132) {
              K = ochs - och > dim ? dim : ochs - och;
              J = kchs - kch > max_chs_per_mvin ? max_chs_per_mvin : kchs - kch;
            }

            uint32_t B_sp_addr = B_sp_addr_start + (och / dim) * krows * kcols * kchs + krow * kcols * kchs + kcol * kchs + kch;
            if (trans_weight_0132) {
              B_sp_addr = B_sp_addr_start + (kch / dim) * krows * kcols * ochs + krow * kcols * ochs + kcol * ochs + och;
            }

            auto w = weights + ((krow*kernel_dim*in_channels + kcol*in_channels + kch) * weight_stride + och)*sizeof(elem_dram_t);
            if (dw) {
              w = weights + (krow * kernel_dim + kcol)*sizeof(elem_dram_t);
            } else if (trans_weight_1203) {
              w = weights + ((kch * kernel_dim * kernel_dim  + krow * kernel_dim + kcol) * out_channels + och)*sizeof(elem_dram_t);
            } else if (trans_weight_0132) {
              w = weights + ((krow * kernel_dim * out_channels + kcol * out_channels + och) * in_channels + kch)*sizeof(elem_dram_t);
            }

            // gemmini_extended_mvin2(w,
            //   B_sp_addr,
            //   J, K);

            mvin(w,
              ((uint64_t)K << 48) | ((uint64_t)J << 32) | B_sp_addr,
              1);
          }
    }
  }

  // Compute
  {
    const int b_it = trans_input_3120 ? dim : 1;
    const int ocol_it = trans_input_3120 ? 1 : (dim << input_dilated);

    if (trans_input_3120) {
      // gemmini_extended3_config_ex(0, 0, 0, 0, 0, orows * ocols, irows * icols, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, true);
      const uint16_t a_stride = irows * icols;
      const uint16_t c_stride = orows * ocols;
      const bool set_only_strides = true;
      config(((uint64_t)a_stride << 16) | (set_only_strides << 7) | 0,
        ((uint64_t)c_stride << 48));
    }

    for (uint16_t och = 0; och < ochs; och += dim) {
      for (uint16_t krow = 0; krow < krows; krow++) {
        for (uint16_t kcol = 0; kcol < kcols; kcol += max_pixels_per_row) {
          for (uint16_t kch = 0; kch < kchs; kch += dim) {
            bool new_weights = true;

            for (uint16_t b = 0; b < batches; b += b_it) {
              for (uint16_t orow = 0; orow < orows; orow++) {
                if (input_dilated && ((krow * kernel_dilation + orow - upad) % 2 != 0)) {
                  continue;
                }

                for (uint16_t ocol = 0; ocol < ocols;) {
                  if (input_dilated && ((kcol * kernel_dilation + ocol - lpad) % 2 != 0)) {
                    ocol++;
                    continue;
                  }

                  const uint16_t irow = UNDILATED(orow * stride + krow * kernel_dilation);
                  const uint16_t icol = UNDILATED(ocol * stride + kcol * kernel_dilation);

                  const uint32_t C_sp_addr = C_sp_addr_start + (och / dim) * batches * orows * ocols + b * orows * ocols + orow * ocols + ocol;

                  const uint8_t pixels = kcols - kcol > max_pixels_per_row ?
                    max_pixels_per_row : kcols - kcol;

                  // Over here, construct a new matrix
                  //
                  // Let us assume that we only ever operate on
                  // one pixel in one row.
                  // Thus, krow == kcol == 1
                  //
                  // Then, for every set of I, J, and K values
                  //   - I = ocol
                  //   - J = och
                  //   - K = kch

                  uint16_t I = UNDILATED(ocols - ocol > (dim << input_dilated) ? (dim << input_dilated) : ocols - ocol);
                  const uint16_t J = ochs - och > dim ? dim : ochs - och;
                  const uint16_t K = pixels * (kchs - kch > dim ? dim : kchs - kch);

                  if (trans_input_3120) {
                    I = batches - b > dim ? dim : batches - b;
                  }

                  uint32_t A_sp_addr = A_sp_addr_start + (kch / dim) * batches * DS(irows) * DS(icols) + b * DS(irows) * DS(icols) + DS(irow) * DS(icols) + DS(icol);
                  if (trans_input_3120) {
                    A_sp_addr = A_sp_addr_start + (b / dim) * kchs * DS(irows) * DS(icols) + kch * DS(irows) * DS(icols) + DS(irow) * DS(icols) + DS(icol);
                  }

                  const int krow_ = wrot180 ? krows - krow - 1 : krow;
                  const int kcol_ = wrot180 ? kcols - kcol - 1 : kcol;

                  uint32_t B_sp_addr = B_sp_addr_start + (och / dim) * krows * kcols * kchs + krow_ * kcols * kchs + kcol_ * kchs + kch;
                  if (trans_weight_0132) {
                    B_sp_addr = B_sp_addr_start + (kch / dim) * krows * kcols * ochs + krow_ * kcols * ochs + kcol_ * ochs + och;
                  }

                  const uint32_t pre_sp_addr = new_weights ? B_sp_addr : GARBAGE_ADDR;

                  // perform matmul
                  const uint32_t out_sp_addr = C_sp_addr;

                  /*
                  gemmini_extended_preload(pre_sp_addr, out_sp_addr,
                          J, K, J, I);

                  if (new_weights) {
                    gemmini_extended_compute_preloaded(A_sp_addr, GARBAGE_ADDR, K, I, J, I);
                  } else {
                    gemmini_extended_compute_accumulated(A_sp_addr, GARBAGE_ADDR, K, I, J, I);
                  }
                  */

                  preload(((uint64_t)K << 48) | ((uint64_t)J << 32) | pre_sp_addr,
                      ((uint64_t)I << 48) | ((uint64_t)J << 32) | out_sp_addr);
                  compute(((uint64_t)I << 48) | ((uint64_t)K << 32) | A_sp_addr,
                      ((uint64_t)I << 48) | ((uint64_t)J << 32) | GARBAGE_ADDR, new_weights);

                  ocol += ocol_it;
                  new_weights = false;
                }
              }
            }
          }
        }
      }
    }
  }

#undef DS
#undef US
#undef UNDILATED

  // Mvout results
  if (output != 0 && no_pool) {
    for (uint16_t b = 0; b < batches; b++)
      for (uint16_t orow = 0; orow < orows; orow++)
        for (uint16_t ocol = 0; ocol < ocols; ocol += dim) {
          const uint16_t I = ocols - ocol > dim ? dim : ocols - ocol;

          for (uint16_t och = 0; och < ochs; och += dim) {
            const uint16_t J = ochs - och > dim ? dim : ochs - och;

            const uint32_t C_sp_addr = C_sp_addr_start + (och / dim) * batches * orows * ocols + b * orows * ocols + orow * ocols + ocol;

            auto out = output + ((b*out_row_dim*out_col_dim + orow*out_col_dim + ocol) * out_stride + och) * sizeof(elem_dram_t);
            if (trans_output_1203) {
              out = output + ((orow*out_col_dim*batch_size + ocol*batch_size + b) * out_channels + och) * sizeof(elem_dram_t);
            }

            mvout(out,
                ((uint64_t)I << 48) | ((uint64_t)J << 32) | C_sp_addr);
          }
        }
  } else if (output != 0 && !no_pool) {
    auto acc_scale = gemmini_state.acc_shift;

    // gemmini_extended2_config_st(out_channels * sizeof(elem_t), act, scale, pool_stride, pool_size, pool_out_dim, porows, pocols, orows, ocols, pupad, plpad);
    config(
      ((uint64_t)ocols << 56) |
      ((uint64_t)orows << 48) |
      ((uint64_t)pocols << 40) |
      ((uint64_t)porows << 32) |
      ((uint64_t)pool_out_col_dim << 24) |
      ((uint64_t)plpad << 10) |
      ((uint64_t)pupad << 8) |
      ((uint64_t)pool_size << 6) |
      ((uint64_t)pool_stride << 4) |
      (activation << 2) |
      2,
      ((uint64_t)(acc_scale_t_to_acc_scale_t_bits(acc_scale)) << 32) |
      (out_stride * sizeof(elem_dram_t)));

    for (int b = 0; b < batches; b++) {
      for (int poch = 0; poch < pochs; poch += dim) {
        const int channels = poch + dim >= pochs ? pochs - poch : dim;

        const uint32_t C_sp_addr = C_sp_addr_start + (poch / dim) * batches * orows * ocols + b * orows * ocols;

        mvout(output + ((b * pool_out_row_dim * pool_out_col_dim)*out_stride + poch) * sizeof(elem_dram_t),
          ((uint64_t)channels << 32) | C_sp_addr);
      }
    }

    // gemmini_extended_config_st(out_channels * sizeof(elem_t), act, scale);
    config(
      (activation << 2) |
      2,
      ((uint64_t)(acc_scale_t_to_acc_scale_t_bits(acc_scale)) << 32) |
      out_stride * sizeof(elem_dram_t));
  }
}

template <class Tr>
void gemmini_t<Tr>::loop_conv_ws_config_1(reg_t rs1, reg_t rs2) {
  gemmini_state.loop_conv_ws_batch_size = rs1 & 0xFFFF;
  gemmini_state.loop_conv_ws_in_row_dim = (rs1 >> 16) & 0xFFFF;
  gemmini_state.loop_conv_ws_in_channels = (rs1 >> 32) & 0xFFFF;
  gemmini_state.loop_conv_ws_out_channels = (rs1 >> 48) & 0xFFFF;

  gemmini_state.loop_conv_ws_out_row_dim = rs2 & 0xFFFF;
  gemmini_state.loop_conv_ws_pool_out_row_dim = (rs2 >> 16) & 0xFFFF;
  gemmini_state.loop_conv_ws_out_col_dim = (rs2 >> 32) & 0xFFFF;
  gemmini_state.loop_conv_ws_stride = (rs2 >> 48) & 0xFF;
  gemmini_state.loop_conv_ws_padding = (rs2 >> 56) & 0xFF;
}

template <class Tr>
void gemmini_t<Tr>::loop_conv_ws_config_2(reg_t rs1, reg_t rs2) {
  gemmini_state.loop_conv_ws_kernel_dim = (rs1 >> 48) & 0xFFFF;
  gemmini_state.loop_conv_ws_pool_out_col_dim = (rs1 >> 32) & 0xFFFF;
  gemmini_state.loop_conv_ws_pool_size = (rs1 >> 16) & 0xFFFF;
  gemmini_state.loop_conv_ws_pool_stride = (rs1 >> 8) & 0xFF;
  gemmini_state.loop_conv_ws_pool_padding = rs1 & 0xFF;

  gemmini_state.loop_conv_ws_batches = (rs2 >> 48) & 0xFFFF;
  gemmini_state.loop_conv_ws_porows = (rs2 >> 32) & 0xFFFF;
  gemmini_state.loop_conv_ws_pocols = (rs2 >> 16)  & 0xFFFF;
  gemmini_state.loop_conv_ws_pochs = rs2 & 0xFFFF;
}

template <class Tr>
void gemmini_t<Tr>::loop_conv_ws_config_3(reg_t rs1, reg_t rs2) {
  gemmini_state.loop_conv_ws_krows = (rs1 >> 48) & 0xFFFF;
  gemmini_state.loop_conv_ws_kcols = (rs1 >> 32) & 0xFFFF;
  gemmini_state.loop_conv_ws_kchs = (rs1 >> 16) & 0xFFFF;
  gemmini_state.loop_conv_ws_lpad = rs1 & 0xFFFF;

  gemmini_state.loop_conv_ws_rpad = (rs2 >> 48) & 0xFFFF;
  gemmini_state.loop_conv_ws_upad = (rs2 >> 32) & 0xFFFF;
  gemmini_state.loop_conv_ws_dpad = (rs2 >> 24) & 0xFF;
  gemmini_state.loop_conv_ws_plpad = (rs2 >> 16) & 0xFF;
  gemmini_state.loop_conv_ws_in_col_dim = rs2 & 0xFFFF;
}

template <class Tr>
void gemmini_t<Tr>::loop_conv_ws_config_4(reg_t rs1, reg_t rs2) {
  gemmini_state.loop_conv_ws_orows = (rs1  >> 48) & 0xFFFF;
  gemmini_state.loop_conv_ws_prad = (rs1 >> 32) & 0xFFFF;
  gemmini_state.loop_conv_ws_pupad = (rs1 >> 21) & 0xFF;
  gemmini_state.loop_conv_ws_pdpad = (rs1 >> 10) & 0xFF;
  gemmini_state.loop_conv_ws_kernel_dilation = rs1 & 0xFF;

  gemmini_state.loop_conv_ws_in_stride = (rs2 >> 48) & 0xFFFF;
  gemmini_state.loop_conv_ws_weight_stride = (rs2 >> 32) & 0xFFFF;
  gemmini_state.loop_conv_ws_out_stride = (rs2 >> 16) & 0xFFFF;
  gemmini_state.loop_conv_ws_ocols = rs2 & 0xFFFF;
}

template <class Tr>
void gemmini_t<Tr>::loop_conv_ws_config_5(reg_t rs1, reg_t rs2) {
  gemmini_state.loop_conv_ws_weights = rs1;
  gemmini_state.loop_conv_ws_output = rs2;
}

template <class Tr>
void gemmini_t<Tr>::loop_conv_ws_config_6(reg_t rs1, reg_t rs2) {
  gemmini_state.loop_conv_ws_bias = rs1;
  gemmini_state.loop_conv_ws_input = rs2;
}

template <class Tr>
reg_t gemmini_t<Tr>::CUSTOMFN(XCUSTOM_ACC)(rocc_insn_t insn, reg_t xs1, reg_t xs2) {
  if (!gemmini_state.resetted) {
    reset();
  }
  const auto &st = gemmini_state;
  if (insn.funct == loop_ws_funct && (((xs2 >> 9) & 1) || st.kmix || st.akmix || st.mx_scales_used || st.loop_ws_A_sc))
    require_formats();
  if (insn.funct == mx_load_lut_funct || insn.funct == loop_ws_config_luts_funct) require(cfg.lut, "feature lut");
  if (insn.funct == vpu_exec_funct || insn.funct == spad_requant_funct) require(cfg.vpu, "feature vpu");
  if (perf.on_cmd(p, insn.funct, xs1, xs2)) return 0;   // perf mode: timed, data work skipped (gemmini_perf.cc)
  if (gemmini_state.op_in_progress)
    counter_increment_random();

  // RTL LoopMatmul clears the A-scale reuse record on any command that is not a loop command.
  {
    const unsigned f = insn.funct;
    const bool loop_cmd = (f >= loop_ws_funct && f <= loop_ws_config_strides_DC_funct) ||
                          f == loop_ws_config_spad_AB_funct || f == loop_ws_config_spad_C_funct ||
                          f == loop_ws_config_scales_funct || f == loop_ws_config_scale_strides_funct ||
                          f == loop_ws_config_luts_funct || f == loop_ws_config_kmix_funct ||
                          f == loop_ws_config_kmask_funct || f == loop_ws_config_kmix_a_funct;
    if (!loop_cmd) gemmini_state.mx_asc_valid[0] = gemmini_state.mx_asc_valid[1] = false;
  }

  if (insn.funct == mvin_funct) {
    mvin(xs1, xs2, 0);
  } else if (insn.funct == mvin2_funct) {
    mvin(xs1, xs2, 1);
  } else if (insn.funct == mvin3_funct) {
    mvin(xs1, xs2, 2);
  } else if (insn.funct == mvout_funct) {
    mvout(xs1, xs2);
  } else if (insn.funct == preload_funct) {
    preload(xs1, xs2);
  } else if (insn.funct == config_funct) {
    config(xs1, xs2);
  } else if (insn.funct == compute_preloaded_funct) {
    compute(xs1, xs2, true);
  } else if (insn.funct == compute_accumulated_funct) {
    compute(xs1, xs2, false);
  } else if (insn.funct == loop_ws_config_bounds_funct) {
    loop_ws_config_bounds(xs1, xs2);
  } else if (insn.funct == loop_ws_config_addrs_AB_funct) {
    loop_ws_config_addrs_AB(xs1, xs2);
  } else if (insn.funct == loop_ws_config_addrs_DC_funct) {
    loop_ws_config_addrs_DC(xs1, xs2);
  } else if (insn.funct == loop_ws_config_strides_AB_funct) {
    loop_ws_config_strides_AB(xs1, xs2);
  } else if (insn.funct == loop_ws_config_strides_DC_funct) {
    loop_ws_config_strides_DC(xs1, xs2);
  } else if (insn.funct == loop_ws_funct) {
    const bool mx_spad = (xs2 >> 9) & 0x1;
    if (mx_spad) {
      if (gemmini_state.loop_ws_A_sc != 0) {
        const auto quad = [&](uint8_t f, bool alt, bool lut) { return f == 1 || f == 2 || (f == 0 && (alt || lut)); };
        const reg_t TWa = quad(gemmini_state.mx_act_fmt, gemmini_state.mx_fp8_altfmt, gemmini_state.mx_lut_a_loaded) ? 2 * dim : dim;
        const reg_t TWb = quad(gemmini_state.mx_wgt_fmt, gemmini_state.mx_wgt_altfmt, gemmini_state.mx_lut_b_loaded) ? 2 * dim : dim;
        mx_loop_managed_scales(gemmini_state.loop_ws_I, gemmini_state.loop_ws_J, gemmini_state.loop_ws_K, TWa, TWb,
                               gemmini_state.mx_loop_slot);
      }
      if (gemmini_state.loop_ws_A_lut != 0 || gemmini_state.loop_ws_B_lut != 0)
        mx_loop_managed_luts(gemmini_state.loop_ws_I, gemmini_state.loop_ws_J);
      mx_loop_ws_spad(xs1, xs2);
    } else if (gemmini_state.kmix || gemmini_state.akmix) {
      mx_loop_ws_dram_kmix(xs1, xs2);
    } else if (gemmini_state.mx_scales_used || gemmini_state.loop_ws_A_sc != 0) {
      mx_loop_ws_dram(xs1, xs2);
    } else {
      loop_ws(xs1, xs2);
    }
    // each LOOP_WS takes the next LoopMatmul slot
    gemmini_state.mx_loop_slot ^= 1;
    gemmini_state.loop_ws_A_sc = gemmini_state.loop_ws_B_sc = 0;
    gemmini_state.loop_ws_A_lut = gemmini_state.loop_ws_B_lut = 0;
  } else if (insn.funct == mvout_spad_funct) {
    mvout_spad(xs1, xs2);
  } else if (insn.funct == loop_ws_config_spad_AB_funct) {
    loop_ws_config_spad_AB(xs1, xs2);
  } else if (insn.funct == loop_ws_config_spad_C_funct) {
    loop_ws_config_spad_C(xs1, xs2);
  } else if (insn.funct == mxquant_config_mvout_funct) {
    mxquant_config_mvout(xs1, xs2);
  } else if (insn.funct == mx_load_scales_funct) {
    mx_load_scales(xs1, xs2);
  } else if (insn.funct == mx_read_smem_funct) {
    mx_read_smem(xs1, xs2);
  } else if (insn.funct == mx_load_lut_funct) {
    mx_load_lut(xs1, xs2);
  } else if (insn.funct == loop_ws_config_scales_funct) {
    loop_ws_config_scales(xs1, xs2);
  } else if (insn.funct == loop_ws_config_luts_funct) {
    gemmini_state.loop_ws_A_lut = xs1;
    gemmini_state.loop_ws_B_lut = xs2;
  } else if (insn.funct == loop_ws_config_kmix_funct) {
    gemmini_state.kmix = true;
    gemmini_state.kmix_B = xs1;
    gemmini_state.kmix_B_stride = xs2 & 0xFFFFFFFFULL;
    gemmini_state.kmix_fp6 = (uint8_t)(xs2 >> 62);
  } else if (insn.funct == loop_ws_config_kmask_funct) {
    gemmini_state.kmask[0] = xs1;
    gemmini_state.kmask[1] = xs2;
  } else if (insn.funct == loop_ws_config_kmix_a_funct) {
    gemmini_state.akmix = true;
    gemmini_state.akmix_A = xs1;
    gemmini_state.akmix_fp6 = (uint8_t)(xs2 >> 62);
  } else if (insn.funct == loop_ws_config_scale_strides_funct) {
    loop_ws_config_scale_strides(xs1, xs2);
  } else if (insn.funct == vpu_exec_funct) {
    vpu_exec(xs1, xs2);
  } else if (insn.funct == spad_requant_funct) {
    spad_requant(xs1, xs2);
  } else if (insn.funct == mx_lut_disable_funct) {
    gemmini_state.mx_lut_en = 0;
    gemmini_state.mx_lut_a_loaded = 0; gemmini_state.mx_lut_b_loaded = 0;
  } else if (insn.funct == loop_conv_ws_config_1_funct) {
    loop_conv_ws_config_1(xs1, xs2);
  } else if (insn.funct == loop_conv_ws_config_2_funct) {
    loop_conv_ws_config_2(xs1, xs2);
  } else if (insn.funct == loop_conv_ws_config_3_funct) {
    loop_conv_ws_config_3(xs1, xs2);
  } else if (insn.funct == loop_conv_ws_config_4_funct) {
    loop_conv_ws_config_4(xs1, xs2);
  } else if (insn.funct == loop_conv_ws_config_5_funct) {
    loop_conv_ws_config_5(xs1, xs2);
  } else if (insn.funct == loop_conv_ws_config_6_funct) {
    loop_conv_ws_config_6(xs1, xs2);
  } else if (insn.funct == loop_conv_ws_funct) {
    loop_conv_ws(xs1, xs2);
  } else if (insn.funct == counter_op_funct) {
    return counter_operation(xs1);
  }
  //==========================================================================
  // gemmini-cisc opcodes
  //==========================================================================
  /*
  else if (insn.funct == config_cisc_ex_funct) {
    config(xs1, xs2);
  }
  else if (insn.funct == config_addr_AB_funct) {
    gemmini_state.a_addr = xs1;
    gemmini_state.b_addr = xs2;
  }
  else if (insn.funct == config_addr_CD_funct ){
    gemmini_state.c_addr = xs1;
    gemmini_state.d_addr = xs2;
  }
  else if (insn.funct == config_size0_funct ){
    gemmini_state.m = xs1;
    gemmini_state.n = xs2;
  }
  else if (insn.funct == config_size1_funct ){
    gemmini_state.k = xs1;
  }
  else if (insn.funct == config_repeating_bias_funct){
    gemmini_state.repeating_bias = (bool)xs1;
  }
  else if (insn.funct == config_reset_funct) {
    reset();
  }
  else if (insn.funct == compute_cisc_funct) {
    compute_cisc();
  }
  */
  //==========================================================================
  else if (insn.funct == flush_funct) {
    dprintf("GEMMINI: flush\n");
  } else if (insn.funct == fence_funct) {
    dprintf("GEMMINI: fence\n");
  } else {
    dprintf("GEMMINI: encountered unknown instruction with funct: %d\n", insn.funct);
    illegal_instruction(*p);
  }
  gemmini_state.op_in_progress = (insn.funct != flush_funct);
  return 0;
}

#if defined(HAS_MVIN_SCALE) || defined(HAS_MVIN_ACC_SCALE)
template <class Tr>
auto gemmini_t<Tr>::scale_t_to_scale_t_bits(scale_t scale) -> scale_t_bits {
    union {
        scale_t scale;
        scale_t_bits bits;
    } un;

    un.scale = scale;
    return un.bits;
}

template <class Tr>
auto gemmini_t<Tr>::scale_t_bits_to_scale_t(scale_t_bits bits) -> scale_t {
    union {
        scale_t scale;
        scale_t_bits bits;
    } un;

    un.bits = bits;
    return un.scale;
}
#endif

template <class Tr>
acc_scale_t_bits gemmini_t<Tr>::acc_scale_t_to_acc_scale_t_bits(acc_scale_t scale) {
    union {
        acc_scale_t scale;
        acc_scale_t_bits bits;
    } un;

    un.scale = scale;
    return un.bits;
}

template <class Tr>
acc_scale_t gemmini_t<Tr>::acc_scale_t_bits_to_acc_scale_t(acc_scale_t_bits bits) {
    union {
        acc_scale_t scale;
        acc_scale_t_bits bits;
    } un;

    un.bits = bits;
    return un.scale;
}

// Applying activation from PE post-shifted output to scratchpad (for OS dataflow)
// or from accumulator to DRAM (after shifting, for WS dataflow)
template <class Tr>
auto gemmini_t<Tr>::apply_activation(elem_t value, enum gemmini_enums_t::Activation act) -> elem_t {
  if (act == gemmini_enums_t::RELU) {
    return value > 0 ? static_cast<elem_t>(value) : static_cast<elem_t>(0);
  } else {
    return static_cast<elem_t>(value);
  }
}

template <class Tr>
auto gemmini_t<Tr>::apply_activation_sys(elem_t value) -> elem_t {
  return apply_activation(value, gemmini_state.sys_act);
}

template <class Tr>
auto gemmini_t<Tr>::apply_activation_acc(elem_t value) -> elem_t {
  return apply_activation(value, gemmini_state.acc_act);
}

template <class acc_t>
acc_t apply_igelu(acc_t q, acc_t qb, acc_t qc) {
  const acc_t q_sign = q < 0 ? -1 : 1;
  const acc_t q_clipped = abs(q) > (-qb) ? (-qb) : abs(q);
  const acc_t q_poly = (q_clipped + qb)*(q_clipped + qb) + qc;
  const acc_t q_erf = q_sign * q_poly;

  return q * (q_erf + qc);
}

template <class acc_t>
acc_t apply_iexp(acc_t q, acc_t qb, acc_t qc, acc_t qln2, acc_t qln2_inv) {
  constexpr bool is_float = std::is_floating_point<acc_t>::value;
  acc_t z;
  if constexpr (is_float) {
    z = (acc_t) (-q * qln2_inv) / (1 << 16);
  } else {
    z = (acc_t) (-q * qln2_inv) >> 16;
  }
  const acc_t qp = q + z * qln2;
  const acc_t q_exp = (qp + qb) * (qp + qb) + qc;
  if constexpr (is_float) {
    return q_exp / std::pow(2, z);
  } else {
    return q_exp >> z;
  }
}

template <class Tr>
auto gemmini_t<Tr>::apply_pre_activation_acc(acc_t value) -> acc_t {
  if (gemmini_state.acc_act == gemmini_enums_t::IGELU) {
    return apply_igelu(value, gemmini_state.igelu_qb, gemmini_state.igelu_qc);
  } else if (gemmini_state.acc_act == gemmini_enums_t::LAYERNORM) {
    const auto stat_id = gemmini_state.norm_stat_id;
    const auto norm_mean = gemmini_state.norm_mean[stat_id];
    const auto norm_inv_stddev = gemmini_state.norm_inv_stddev[stat_id];
    return (value - norm_mean) * norm_inv_stddev;
  } else if (gemmini_state.acc_act == gemmini_enums_t::SOFTMAX) {
    const auto stat_id = gemmini_state.norm_stat_id;
    const auto norm_max = gemmini_state.norm_max[stat_id];
    const auto norm_inv_sum_exp = gemmini_state.norm_inv_sum_exp[stat_id];
    return acc_scale(apply_iexp(value - norm_max, gemmini_state.igelu_qb, gemmini_state.igelu_qc,
        gemmini_state.qln2, gemmini_state.qln2_inv), norm_inv_sum_exp);
  } else {
    return value;
  }
}

template <class Tr>
bool gemmini_t<Tr>::apply_norm(const acc_t * x, size_t len, enum gemmini_enums_t::NormCmd cmd) {
  // The return value is whether or not the command should write to main memory

  const auto stat_id = gemmini_state.norm_stat_id;

  auto& norm_sum = gemmini_state.norm_sum[stat_id];
  auto& norm_count = gemmini_state.norm_count[stat_id];
  auto& norm_mean = gemmini_state.norm_mean[stat_id];
  auto& norm_inv_stddev = gemmini_state.norm_inv_stddev[stat_id];
  auto& norm_max = gemmini_state.norm_max[stat_id];
  auto& norm_running_max = gemmini_state.norm_running_max[stat_id];
  auto& norm_inv_sum_exp = gemmini_state.norm_inv_sum_exp[stat_id];
  auto& norm_reset = gemmini_state.norm_reset[stat_id];

  if (norm_reset) {
    norm_sum = 0;
    norm_count = 0;
    norm_running_max = -2147483648;
  }

  norm_reset = cmd == gemmini_enums_t::RESET || cmd == gemmini_enums_t::MEAN || cmd == gemmini_enums_t::INV_STDDEV;

  if (cmd == gemmini_enums_t::SUM || cmd == gemmini_enums_t::MEAN) {
    for (size_t i = 0; i < len; i++)
      norm_sum += x[i];
    norm_count += len;
  } else if (cmd == gemmini_enums_t::VARIANCE || cmd == gemmini_enums_t::INV_STDDEV) {
    for (size_t i = 0; i < len; i++)
      norm_sum += (x[i] - norm_mean)*(x[i] - norm_mean);
    norm_count += len;
  } else if (cmd == gemmini_enums_t::MAX) {
    for (size_t i = 0; i < len; i++) {
      norm_running_max = x[i] > norm_running_max ? x[i] : norm_running_max;
    }
  } else if (cmd == gemmini_enums_t::SUM_EXP || cmd == gemmini_enums_t::INV_SUM_EXP) {
    norm_max = norm_running_max;
    for (size_t i = 0; i < len; i++) {
      norm_sum += apply_iexp(x[i] - norm_max, gemmini_state.igelu_qb, gemmini_state.igelu_qc,
          gemmini_state.qln2, gemmini_state.qln2_inv);
    }
  }

  if (cmd == gemmini_enums_t::MEAN) {
    norm_mean = norm_sum / norm_count;
  } else if (cmd == gemmini_enums_t::INV_STDDEV) {
    acc_t variance = norm_sum / norm_count;
    acc_t norm_stddev = sqrt((double)variance);
    if (variance == 0) norm_stddev = 1;
    norm_inv_stddev = (acc_scale_t)1.0 / (acc_scale_t)norm_stddev;
  } else if (cmd == gemmini_enums_t::INV_SUM_EXP) {
    norm_running_max = -2147483648;
    norm_inv_sum_exp = ((acc_scale_t) 127.0) / norm_sum;
  }

  return cmd == gemmini_enums_t::RESET;
}

template <class Tr>
auto gemmini_t<Tr>::non_terminating_norm_cmd(enum gemmini_enums_t::NormCmd cmd) -> enum gemmini_enums_t::NormCmd {
  if (cmd == gemmini_enums_t::RESET)
    cmd = gemmini_enums_t::RESET;
  else if (cmd == gemmini_enums_t::MEAN)
    cmd = gemmini_enums_t::SUM;
  else if (cmd == gemmini_enums_t::INV_STDDEV)
    cmd = gemmini_enums_t::VARIANCE;
  else if (cmd == gemmini_enums_t::INV_SUM_EXP)
    cmd = gemmini_enums_t::SUM_EXP;
  return cmd;
}

template <class Tr>
auto gemmini_t<Tr>::mvin_scale(elem_t value, scale_t scale) -> elem_t {
  acc_t scaled = Tr::mvin_scale(value, scale);

  if constexpr (!Tr::is_float) {
    // Saturate and cast element
    const auto elem_t_max = std::numeric_limits<elem_t>::max();
    const auto elem_t_min = std::numeric_limits<elem_t>::min();
    scaled = scaled > elem_t_max ? elem_t_max : (scaled < elem_t_min ? elem_t_min : scaled);
  }

  return scaled;
}

template <class Tr>
auto gemmini_t<Tr>::mvin_scale_acc(acc_t value, scale_acc_t scale) -> acc_t {
  acc_t scaled = Tr::mvin_scale_acc(value, scale);

  if constexpr (!Tr::is_float) {
    // Saturate and cast element
    const auto elem_t_max = std::numeric_limits<acc_t>::max();
    const auto elem_t_min = std::numeric_limits<acc_t>::min();
    scaled = scaled > elem_t_max ? elem_t_max : (scaled < elem_t_min ? elem_t_min : scaled);
  }

  return scaled;
}

template <class Tr>
auto gemmini_t<Tr>::acc_scale(acc_t value, acc_scale_t scale) -> elem_t {
  acc_t scaled = Tr::acc_scale(value, scale);

  if constexpr (!Tr::is_float) {
    // Saturate and cast element
    const auto elem_t_max = std::numeric_limits<elem_t>::max();
    const auto elem_t_min = std::numeric_limits<elem_t>::min();
    scaled = scaled > elem_t_max ? elem_t_max : (scaled < elem_t_min ? elem_t_min : scaled);
  }

  return scaled;
}

template <class Tr>
auto gemmini_t<Tr>::sys_shift(acc_t value, unsigned int shift) -> elem_t {
  acc_t shifted = Tr::shift(value, shift);

  if constexpr (!Tr::is_float) {
    // Saturate and cast element
    const auto elem_t_max = std::numeric_limits<elem_t>::max();
    const auto elem_t_min = std::numeric_limits<elem_t>::min();
    shifted = shifted > elem_t_max ? elem_t_max : (shifted < elem_t_min ? elem_t_min : shifted);
  }

  return shifted;
}

template <class Tr>
auto gemmini_t<Tr>::elem_t_bits_to_elem_t(elem_t_bits x) -> elem_t {
  if constexpr (Tr::bf16) return bf16_bits_to_f32(x);
  union {
    elem_t_bits b;
    elem_t f;
  } un;

  un.b = x;
  return un.f;
}

template <class Tr>
auto gemmini_t<Tr>::elem_t_to_elem_t_bits(elem_t x) -> elem_t_bits {
  if constexpr (Tr::bf16) return f32_to_bf16_bits(x);
  union {
    elem_t_bits b;
    elem_t f;
  } un;

  un.f = x;
  return un.b;
}

template <class Tr>
auto gemmini_t<Tr>::acc_t_bits_to_acc_t(acc_t_bits x) -> acc_t {
  union {
    acc_t_bits b;
    acc_t f;
  } un;

  un.b = x;
  return un.f;
}

template <class Tr>
auto gemmini_t<Tr>::acc_t_to_acc_t_bits(acc_t x) -> acc_t_bits {
  union {
    acc_t_bits b;
    acc_t f;
  } un;

  un.f = x;
  return un.b;
}

template <class Tr>
void gemmini_t<Tr>::counter_increment(unsigned int counter_id) {
  for (size_t i = 0; i < NUM_COUNTERS; i++) {
    if (gemmini_state.counter_config[i] == counter_id) {
      gemmini_state.counter_val[i]++;
      break;
    }
  }
}
template <class Tr>
void gemmini_t<Tr>::counter_increment_random() {
  // So basically, once any Gemmini command is executed, the counter will increments every time a Gemmini command got called
  // until we hit a counter reset
  for (size_t i = 0; i < NUM_COUNTERS; i++) {
    gemmini_state.counter_val[i] += rand() & 0x1ff; // So that the increment < 512
  }
  for (size_t i = 0; i < NUM_EXTERNAL_COUNTERS; i++) {
    gemmini_state.counter_external[i] = rand() & 0xf; // So that the increment < 16
  }
}

template <class Tr>
static reg_t gemmini_custom(processor_t* p, insn_t insn, reg_t pc) {
  gemmini_t<Tr>* gemmini = static_cast<gemmini_t<Tr>*>(p->get_extension("gemmini"));
  rocc_insn_union_t u;
  state_t* state = p->get_state();
  gemmini->set_processor(p);
  u.i = insn;
  reg_t xs1 = u.r.xs1 ? state->XPR[insn.rs1()] : -1;
  reg_t xs2 = u.r.xs2 ? state->XPR[insn.rs2()] : -1;
  reg_t xd = gemmini->CUSTOMFN(XCUSTOM_ACC)(u.r, xs1, xs2);
  if (u.r.xd) {
    state->log_reg_write[insn.rd() << 4] = {xd, 0};
    state->XPR.write(insn.rd(), xd);
  }
  return pc+4;
}

template <class Tr>
std::vector<insn_desc_t> gemmini_t<Tr>::get_instructions(const processor_t &p)
{
  std::vector<insn_desc_t> insns;
  push_custom_insn(insns, ROCC_OPCODE3, ROCC_OPCODE_MASK, ILLEGAL_INSN_FUNC, gemmini_custom<Tr>);
  perf.on_register(p, insns);   // perf / both: fence + rdcycle see modelled time; CPU-store tracing from here
  return insns;
}

template <class Tr>
std::vector<disasm_insn_t*> gemmini_t<Tr>::get_disasms(const processor_t *p)
{
  std::vector<disasm_insn_t*> insns;
  return insns;
}
