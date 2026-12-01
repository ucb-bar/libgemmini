MxGemmini Spike Model
====================================

libgemmini models MxGemmini in Spike: bit-exact MX matrix, LUT and VPU instructions, with an optional cycle-level timing model of the accelerator and its memory system.

**Configs.** One library per mesh size; a config's formats and units are selected at run time with `GEMMINI_CONFIG=fp8+fp4+fp6+lut+vpu` (default: all), and using a disabled one stops with an error.

| Feature | Enables |
|---|---|
| `fp8` | E4M3 / E5M2 operands and outputs |
| `fp4` | E2M1 operands and outputs |
| `fp6` | E3M2 / E2M3 operands and outputs, single rate (widened to E4M3) |
| `lut` | quad-rate FP6 / FP8 through the QuantLut (`MX_LOAD_LUT`) |
| `vpu` | `VPU_EXEC` and `SPAD_REQUANT` |

*Each feature matches the RTL config's formats, QuantLut and VPU.*

**Features**
- Precision: `GEMMINI_PARAMS=<gemmini_params_*.h>` takes a config's per-mesh-row precision from its generated header.
- Modes: `GEMMINI_MODE=func` (default) runs the math only, `perf` the timing only, `both` the two together.
- Timing: `fence` and `rdcycle` see modelled cycles, so a kernel's own cycle counts are the model's.
- Parameters: hardware configuration in `config/perf_config.h`, measured latencies in `config/perf_measured.h`.
- Overrides: `GEMMINI_PERF_SET="rs.ex_entries=8,mem.dram_latency=30"`, and `GEMMINI_PERF_DUMP_CONFIG=1` prints the result.

**Examples** (`chipyard/GemminiConfigs.scala` in gemmini)

| RTL config | Spike |
|---|---|
| `MxGemminiRocketConfig` | `--extension=gemmini` |
| `MxNoLutGemminiRocketConfig` | `GEMMINI_CONFIG=fp8+fp4+fp6+vpu`, `--extension=gemmini` |
| `MxE4M3OnlyGemminiRocketConfig` | `GEMMINI_CONFIG=fp8+lut+vpu GEMMINI_PERF_SET=mem.bus_bytes=16`, `--extension=gemmini` |
| `MxDim32AllGemminiRocketConfig` | `GEMMINI_PERF_SET=mem.bus_bytes=16`, `--extension=gemmini_dim32` |
| `BF16Dim16GemminiRocketConfig` | `--extension=gemmini_bf16_dim16` |

```shell
make && make install
GEMMINI_MODE=both spike --extension=gemmini ../gemmini-rocc-tests/build_rocc/mx/matmul_tiled_fp8_64x64-baremetal
```

Gemmini Spike ISA Functional Model Extensions
=============================================

This repository builds libgemmini.so, which can be dynamically linked into Spike to support executing custom Gemmini instructions.

To use this, first install a recent version of [spike](https://github.com/riscv-software-src/riscv-isa-sim), and set the `$RISCV` environment variable to the install location.

Usage:
```
make
make install
spike --extension=gemmini <custom_gemmini_program>
```

To see Gemmini commit logs, use the `--log-commits` flag in `spike`.
