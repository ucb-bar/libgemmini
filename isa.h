#ifndef GEMMINI_ISA_H
#define GEMMINI_ISA_H

// RoCC funct codes (custom-3)

static constexpr unsigned config_funct = 0;
static constexpr unsigned mvin_funct = 2;
static constexpr unsigned mvin2_funct = 1;
static constexpr unsigned mvin3_funct = 14;
static constexpr unsigned mvout_funct = 3;
static constexpr unsigned compute_preloaded_funct = 4;
static constexpr unsigned compute_accumulated_funct = 5;
static constexpr unsigned preload_funct = 6;
static constexpr unsigned flush_funct = 7;
static constexpr unsigned loop_ws_funct = 8;
static constexpr unsigned loop_ws_config_bounds_funct = 9;
static constexpr unsigned loop_ws_config_addrs_AB_funct = 10;
static constexpr unsigned loop_ws_config_addrs_DC_funct = 11;
static constexpr unsigned loop_ws_config_strides_AB_funct = 12;
static constexpr unsigned loop_ws_config_strides_DC_funct = 13;

static constexpr unsigned loop_conv_ws_funct = 15;
static constexpr unsigned loop_conv_ws_config_1_funct = 16;
static constexpr unsigned loop_conv_ws_config_2_funct = 17;
static constexpr unsigned loop_conv_ws_config_3_funct = 18;
static constexpr unsigned loop_conv_ws_config_4_funct = 19;
static constexpr unsigned loop_conv_ws_config_5_funct = 20;
static constexpr unsigned loop_conv_ws_config_6_funct = 21;

static constexpr unsigned clkgate_en_funct              = 22;
static constexpr unsigned mvout_spad_funct              = 23;
static constexpr unsigned loop_ws_config_spad_AB_funct  = 24;
static constexpr unsigned loop_ws_config_spad_C_funct   = 25;
static constexpr unsigned mxquant_config_mvout_funct    = 26;
static constexpr unsigned mx_load_scales_funct          = 27;
static constexpr unsigned mx_read_smem_funct            = 28;
static constexpr unsigned mx_load_lut_funct             = 29;
static constexpr unsigned mx_lut_disable_funct          = 30;
static constexpr unsigned loop_ws_config_scales_funct   = 31;
static constexpr unsigned loop_ws_config_scale_strides_funct = 32;
static constexpr unsigned vpu_exec_funct                = 33;
static constexpr unsigned spad_requant_funct            = 34;
static constexpr unsigned loop_ws_config_luts_funct     = 35;
static constexpr unsigned loop_ws_config_kmix_funct     = 36;
static constexpr unsigned loop_ws_config_kmask_funct    = 37;
static constexpr unsigned loop_ws_config_kmix_a_funct   = 39;

static constexpr unsigned fence_funct = 127;

// gemmini-cisc
static constexpr unsigned config_cisc_ex_funct        = 10;
static constexpr unsigned config_addr_AB_funct        = 11;
static constexpr unsigned config_addr_CD_funct        = 12;
static constexpr unsigned config_size0_funct          = 13;
static constexpr unsigned config_size1_funct          = 14;
static constexpr unsigned config_repeating_bias_funct = 15;
static constexpr unsigned config_reset_funct          = 16;
static constexpr unsigned compute_cisc_funct          = 17;
static constexpr unsigned counter_op_funct            = 126;

#endif
