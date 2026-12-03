MxGemmini Spike Model
====================================

libgemmini models MxGemmini in Spike: bit-exact MX matrix, LUT and VPU instructions, with an optional cycle-level timing model of the accelerator and its memory system.

**Hardware parameters.** A YAML file describes the hardware: mesh size (`dim`: a power of 2 from 8 to 64; 8, 16 and 32 are checked against RTL), type (`mx`, or `bf16` for the non-MX BF16 baseline: BF16 PEs, FP32 acc, VPU, no MX formats), MX formats, features, per-row mesh precision and timing parameters. One library, `libgemmini.so`, runs any file without a rebuild: `GEMMINI_PARAMS=<path>.yaml spike --extension=mxgemmini` (`--extension=gemmini` is the same model). Without a file every format and feature is on. RTL configs are meant to be generated from these files, so a file describes hardware that can be built.

| Key | Values |
|---|---|
| `formats` | `fp4`, `e3m2`, `e2m3`, `e4m3`, `e5m2`: the MX operand formats |
| `features` | `lut` (QuantLut, quad-rate FP6 / FP8), `vpu` (`VPU_EXEC`, `SPAD_REQUANT`), `asym` (act and weight significand widths may differ, e.g. E4M3 × FP4) |

*An instruction that needs a format or feature the file leaves out stops with an error naming it.*

```yaml
dim: 16
type: mx
formats: [e4m3]
features: [lut, vpu]
mesh_precision:                # per mesh row: product / accumulator float eXmY
  - {rows: 0-7,   prod: e4m3, acc: e4m4}
  - {rows: 8-9,   prod: e4m3, acc: e4m5}
  - {rows: 10-14, prod: e4m3, acc: e4m6}
  - {rows: 15,    prod: e4m3, acc: e8m7}
perf:                          # config/perf_config.h parameters
  mem.bus_bytes: 16
```

**Features**
- Precision: `mesh_precision` sets each mesh row's product and accumulator format.
- Asym: significand widths are FP4 2, E3M2 / E5M2 3, E4M3 / E2M3 4; E4M3 × E2M3 needs no `asym`, E4M3 × FP4 does.
- Modes: `GEMMINI_MODE=func` (default) runs the math only, `perf` the timing only, `both` the two together.
- Timing: `fence` and `rdcycle` see modelled cycles, so a kernel's own cycle counts are the model's.
- Parameters: timing parameters in `config/perf_config.h`, measured latencies in `config/perf_measured.h`; a file's `perf` section sets any of them.
- Overrides: `GEMMINI_PERF_SET="rs.ex_entries=8,mem.dram_latency=30"` changes parameters, and `GEMMINI_PERF_DUMP_CONFIG=1` prints the result.

**Examples** (`params/`, named by their parameters)
- `mx_d16_fp4_e3m2_e4m3_lut_vpu.yaml`: 16×16, FP4 + E3M2 + E4M3, QuantLut, VPU
- `mx_d16_allfmt_asym_lut_vpu_bus128.yaml`: all five formats in any act × weight pair, 128-bit system bus
- `mx_d32_fp4_e3m2_e4m3_asym_lut_vpu_bf16pe_acc2_if128.yaml`: 32×32, BF16 PE arithmetic, 2 acc banks, 128 reads in flight
- `bf16_d16.yaml`: 16×16 BF16 baseline, no MX

```shell
make && make install
GEMMINI_PARAMS=params/mx_d16_e4m3_lut_vpu_bus128.yaml GEMMINI_MODE=both spike --extension=mxgemmini ../gemmini-rocc-tests/build_rocc/mx/matmul_tiled_fp8_64x64-baremetal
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
