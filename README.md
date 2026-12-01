MxGemmini Spike Model
====================================

libgemmini models MxGemmini in Spike: bit-exact MX matrix, LUT and VPU instructions, with an optional cycle-level timing model of the accelerator and its memory system.

**Configs.** Each RTL config in `chipyard/GemminiConfigs.scala` (gemmini) has a file `configs/<config>.yaml` with its mesh size, formats and units, per-row mesh precision and timing parameters. Select it with `GEMMINI_CONFIG=<config>` (default: `MxGemminiRocketConfig`) and the `--extension` for its mesh: `gemmini` (16×16), `gemmini_dim8`, `gemmini_dim32` or `gemmini_bf16_dim{8,16,32}`.

| Feature | Enables |
|---|---|
| `fp8` | E4M3 / E5M2 operands and outputs |
| `fp4` | E2M1 operands and outputs |
| `fp6` | E3M2 / E2M3 operands and outputs, single rate (widened to E4M3) |
| `lut` | quad-rate FP6 / FP8 through the QuantLut (`MX_LOAD_LUT`) |
| `vpu` | `VPU_EXEC` and `SPAD_REQUANT` |

*Values of the `features` list; an instruction that needs a missing feature stops with an error.*

```yaml
# MxE4M3OnlyGemminiRocketConfig (mx.mxE4M3Only, 128-bit system bus)
dim: 16
features: [fp8, lut, vpu]
mesh_precision:                # per mesh row: product / accumulator float eXmY
  - {rows: 0-7,   prod: e4m3, acc: e4m4}
  - {rows: 8-9,   prod: e4m3, acc: e4m5}
  - {rows: 10-14, prod: e4m3, acc: e4m6}
  - {rows: 15,    prod: e4m3, acc: e8m7}
perf:                          # config/perf_config.h parameters
  mem.bus_bytes: 16
```

**Features**
- Precision: `mesh_precision` sets each mesh row's product and accumulator format, as `ConfigsMx.scala` does.
- Modes: `GEMMINI_MODE=func` (default) runs the math only, `perf` the timing only, `both` the two together.
- Timing: `fence` and `rdcycle` see modelled cycles, so a kernel's own cycle counts are the model's.
- Parameters: hardware configuration in `config/perf_config.h`, measured latencies in `config/perf_measured.h`; a config's `perf` section sets any of them.
- Overrides: `GEMMINI_CONFIG=<path>.yaml` loads any file, `GEMMINI_PERF_SET="rs.ex_entries=8,mem.dram_latency=30"` changes parameters, and `GEMMINI_PERF_DUMP_CONFIG=1` prints the result.

**Examples** (`configs/`)

| `GEMMINI_CONFIG` | `--extension` |
|---|---|
| `MxGemminiRocketConfig` | `gemmini` |
| `MxNoLutGemminiRocketConfig` | `gemmini` |
| `MxE4M3OnlyGemminiRocketConfig` | `gemmini` |
| `MxDim32AllGemminiRocketConfig` | `gemmini_dim32` |
| `MxE4M3Fp4E3M2LutBf16Dim32GemminiBoomBw2IF128Config` | `gemmini_dim32` |
| `BF16Dim16GemminiRocketConfig` | `gemmini_bf16_dim16` |

```shell
make && make install
GEMMINI_CONFIG=MxE4M3OnlyGemminiRocketConfig GEMMINI_MODE=both spike --extension=gemmini ../gemmini-rocc-tests/build_rocc/mx/matmul_tiled_fp8_64x64-baremetal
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
