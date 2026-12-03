#ifndef GEMMINI_PARAMS_H
#define GEMMINI_PARAMS_H

#include <stdint.h>
#include <limits.h>
#include <array>

#define XCUSTOM_ACC 3
#define ADDR_LEN 32
#define MAX_BYTES 64
#define HAS_MVIN_SCALE
#define MVIN_SCALE_IDENTITY 1.0

typedef float acc_scale_t;
typedef uint32_t acc_scale_t_bits;

#ifdef __cplusplus
#define SAME_TYPE(x) decltype(x)
#else
#define SAME_TYPE(x) typeof(x)
#endif

#define ROUND_NEAR_EVEN(x) \
    ({ const SAME_TYPE(x) x_ = (x); \
         const long long i = x_; \
         const long long next = x_ < 0 ? x_ - 1 : x_ + 1; \
         SAME_TYPE(x) rem = x_ - i; \
         rem = rem < 0 ? -rem : rem; \
         SAME_TYPE(x) result = rem < 0.5 ? i : (rem > 0.5 ? next : ( \
                     i % 2 == 0 ? i : next)); \
         result; })

// Rounding right shift equation: https://riscv.github.io/documents/riscv-v-spec/#_vector_fixed_point_rounding_mode_register_vxrm
#define ROUNDING_RIGHT_SHIFT_BITS(x, shift) \
((shift) > 0 ? (((x) >> (shift)) + \
    (((shift) == 0 ? 0 : (((x) >> ((shift)-1)) & 1)) & \
         ((((shift) <= 1 ? 0 : ((x) & ((1 << ((shift)-1)) - 1))) != 0) | (((x) >> (shift)) & 1)))) : ((x) << (-(shift))))

// Element / accumulator types of a config `type`; the model is a template over these.
// mx: int8 elements (MX operands are their raw bytes), int32 accumulator
struct int8_types {
  static constexpr bool is_float = false, bf16 = false;
  typedef int8_t elem_t;
  typedef uint8_t elem_t_bits;
  typedef elem_t elem_dram_t;   // element as stored in DRAM
  typedef int32_t acc_t;
  typedef uint32_t acc_t_bits;
  typedef float scale_t;
  typedef uint32_t scale_t_bits;
  typedef int32_t scale_acc_t;
  static constexpr elem_t elem_t_max = 127, elem_t_min = -128;

  static elem_t mvin_scale(elem_t x, scale_t scale) {
    float y = ROUND_NEAR_EVEN((x) * (scale)); return y > elem_t_max ? elem_t_max : (y < elem_t_min ? elem_t_min : (elem_t)y);
  }
  static acc_t mvin_scale_acc(acc_t x, scale_acc_t) { return x; }
  static acc_t acc_scale(acc_t x, acc_scale_t scale) {
    float y = ROUND_NEAR_EVEN((x) * (scale)); return y > INT8_MAX ? INT8_MAX : (y < INT8_MIN ? INT8_MIN : (acc_t)y);
  }
  static acc_t shift(acc_t x, unsigned int shift) { return ROUNDING_RIGHT_SHIFT_BITS(x, shift); }
};

// bf16: the non-MX BF16 baseline. 256 KB spad, 64 KB FP32 acc; elements are BF16-exact floats, BF16 bits in DRAM.
struct bf16_types {
  static constexpr bool is_float = true, bf16 = true;
  typedef float elem_t;
  typedef uint16_t elem_t_bits;
  typedef elem_t_bits elem_dram_t;
  typedef float acc_t;
  typedef uint32_t acc_t_bits;
  typedef float scale_t;
  typedef uint32_t scale_t_bits;
  typedef float scale_acc_t;
  static constexpr elem_t elem_t_max = 3.3895313892515355E38, elem_t_min = -3.3895313892515355E38;

  static elem_t mvin_scale(elem_t x, scale_t scale) { return x * scale; }
  static acc_t mvin_scale_acc(acc_t x, scale_acc_t scale) { return x * scale; }
  static acc_t acc_scale(acc_t x, acc_scale_t scale) { return x * scale; }
  static acc_t shift(acc_t x, unsigned int shift) { return x / (1 << shift); }
};

#define HAS_FIRST_LAYER_OPTIMIZATIONS

// Per mesh row {exp, frac} of the product / accumulator (ConfigsMx.scala); a GEMMINI_PARAMS file overrides it.
static inline void default_mesh_precision(bool bf16, int dim, std::array<int, 2> *prod, std::array<int, 2> *acc) {
  for (int r = 0; r < dim; r++) {
    const int pf = bf16 ? 7 : 3, af = bf16 || dim <= 8 || r >= 15 ? 7 : r < 8 ? 4 : r < 10 ? 5 : 6;
    prod[r][0] = pf == 7 ? 8 : 4; prod[r][1] = pf;
    acc[r][0] = af == 7 ? 8 : 4; acc[r][1] = af;
  }
}

#endif // GEMMINI_PARAMS_H
