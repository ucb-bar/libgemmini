MxGemmini Spike Model
====================================

libgemmini models MxGemmini in Spike: bit-exact MX matrix, LUT and VPU instructions, with an optional cycle-level timing model.

**Hardware.** One library, `libgemmini.so`, models any hardware described by a YAML file: `GEMMINI_PARAMS=<file>.yaml spike --extension=mxgemmini`. The file sets the PE-array size (`dim`, 8 to 64), the type (`mx`, or full `bf16` for the non-MX baseline) and the keys below.

| Key | Values |
|---|---|
| `formats` | `fp4` `e3m2` `e2m3` `e4m3` `e5m2` (or `act_formats` / `wgt_formats` per operand) |
| `dual_throughput` | formats that can run 2 per lane through the LUT projections, e.g. `[e3m2, e4m3]` (or `act_` / `wgt_dual_throughput`); FP4 always does |
| `features` | `lut` (LUT projection), `vpu` (VPU, `SPAD_REQUANT`), `asym` (act and weight widths may differ) |
| `mesh_precision` | per mesh row product / accumulator float, e.g. `{rows: 0-7, prod: e4m3, acc: e4m4}` |
| `spad_kib` `acc_kib` | scratchpad / accumulator capacity, in `spad_banks` / `acc_banks` banks; rows follow from `dim` |
| `lut_codebooks` | LUT weight codebooks, for software built for this hardware |
| `perf` | timing parameters from `config/perf_config.h` |


**This model matches the MxGemmini RTL, and therefore it supports:**
- PE mode: chosen at run time from the operand formats and the LUT instructions, as in the RTL.
- Modes: `GEMMINI_MODE=func` (default) runs the functional simulator, `perf` the timing model, `both` the two.
- Timing: `fence` and `rdcycle` see modelled cycles.
- Overrides: `GEMMINI_PERF_SET="mem.dram_latency=30"` changes a timing parameter.

**Examples** (`params/`)

| File | Hardware |
|---|---|
| `mx_d16_fp4_e3m2x2_e4m3_lut_vpu.yaml` | 16×16, FP4 + E3M2 (dual throughput) + E4M3, LUT projection, VPU |
| `mx_d16_e4m3x2_lut_vpu_bus128.yaml` | 16×16, E4M3 at single or dual throughput, 128-bit bus |
| `mx_d16_allfmtx2_asym_lut_vpu_bus128.yaml` | 16×16, all formats, every PE mode |
| `mx_d32_fp4_e3m2x2_e4m3_wgt-e4m3x2_asym_lut_vpu_bf16pe_acc2_if128.yaml` | 32×32, dual-throughput E4M3 weights only, BF16 PEs |
| `bf16_d16.yaml` | 16×16 BF16 baseline, no MX |

```shell
make && make install
GEMMINI_PARAMS=params/mx_d16_e4m3x2_lut_vpu_bus128.yaml GEMMINI_MODE=both spike --extension=mxgemmini ../gemmini-rocc-tests/build_rocc/mx/matmul_tiled_fp8_64x64-baremetal
```


*The last commit before the MxGemmini release is `5b1254a`.*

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
