# Strata AMD Loops

**Author:** Patryk Gumny  
**Upstream:** [Niko1221/Strata](https://github.com/Niko1221/Strata)  
**Engine:** Strata 0.1.70 with the AMD loop-adapter fork  
**Targets:** AMD RDNA3 / RDNA3.5 - `gfx1100`, `gfx1151`  
**Platforms:** Windows 11, Linux  
**ROCm:** 10.x (validated on 10.2.0a20260930)

An optimized AMD fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) that adds ROCm/HIP support for the looped Qwen3.8-Flash-Next adapter.

The fork keeps the upstream engine and tooling, and adds the AMD execution path needed to run the recurrent-depth adapter on Radeon GPUs. It does not change the adapter weights, base model weights, tokenizer, sampler or acceptance policy.

## Targets

- Windows 11 x64
- Linux
- AMD RDNA3 / RDNA3.5, `gfx1100` and `gfx1151`
- ROCm 10.x

See [`docs/AMD-LOOPS.md`](docs/AMD-LOOPS.md) for the fork-specific runtime notes.

## Changes

Two RDNA packed-mode paths are default-on when their shape preconditions hold:

- `STRATA_LOOP_PAIR` - same-input compatible rank-16 GDN A/B, QSA K/V and shared gate/up projections share dispatches.
- `STRATA_LOOP_VECTOR_A` - aligned rank-16 packed FP16 A loads use the vectorized path.

Both keep the original fallback for unmatched shapes, ranks, dtypes, aliases or shared-scratch conflicts. Opt out with:

```text
STRATA_LOOP_PAIR=0
STRATA_LOOP_VECTOR_A=0
```

`STRATA_LOOP_RDNA=reference` still disables the packed RDNA path entirely.

The fork contains no CPU-specific worker, affinity or pool defaults.

## Build - Windows

Requirements: Visual Studio 2022 C++ tools, Python 3.10+, CMake/Ninja, and an existing ROCm 10.x TheRock SDK.

```powershell
$env:STRATA_HIP_ARCHS = 'gfx1100'
$env:ROCM_VENV       = 'D:\path\to\rocm-venv'
$env:STRATA_ROCM_KEEP = '1'
$env:STRATA_NO_VISION = '1'
$env:BUILD_DIR       = "$PWD\build-hip"
$env:DIST_DIR        = "$PWD\dist"

cmd /c '.\terminal\tools\hip\build_windows.bat tests'
ctest --test-dir $env:BUILD_DIR --output-on-failure --timeout 900 -j 2
```

For a single architecture, set `STRATA_HIP_ARCHS` to just that GPU. For `gfx1151`, use `gfx1151`; do not spoof it as `gfx1100`.

## Build - Linux

```bash
ROCM_PATH=/opt/rocm \
STRATA_HIP_ARCHS='gfx1100' \
bash tools/packaging/build_loop_rdna_linux.sh
```

Use a ROCm SDK that supports the exact OS point release and GPU.

## Run

Use the engine's normal server/config path. The looped adapter is enabled with:

```text
--loop-adapter /path/to/ckpt_final.safetensors
--loop-passes 2
```

The adapter is an overlay; it does not modify the base model.

Useful runtime switches:

| Switch | Meaning |
|---|---|
| `STRATA_LOOP_RDNA=fp16` | Packed FP16 RDNA path |
| `STRATA_LOOP_RDNA=fp32` | Packed FP32 |
| `STRATA_LOOP_RDNA=reference` | Reference path |
| `STRATA_LOOP_PAIR=0` | Disable paired projections |
| `STRATA_LOOP_VECTOR_A=0` | Disable vectorized A loads |
| `STRATA_LOOP_TILE` | Prefill tile |
| `STRATA_LOOP_SPLIT_K` | Decode split-K |
| `STRATA_LOOP_WMMA=1` | Native WMMA prefill experiment |
| `STRATA_LOOP_WMMA_SPLIT_K` | WMMA split-K |
| `STRATA_LOOP_WMMA_MIN_ROWS` | WMMA row threshold |

WMMA and non-default tiles are experimental. Validate them on the exact GPU and model before using them in production.

## Repository layout

```text
engine/                 C++ / HIP / CPU engine
terminal/               Server, CLI, setup and tools
docs/                   Upstream docs plus AMD loop notes
app/                    Desktop app sources
vllm_looped_qwen38/     vLLM plugin
tools/                  Packaging and research tools
```

## White paper

The adapter-transfer study is in the companion repository:

- Repository: `cross-fine-tune-adapter-transfer`
- Paper: "Cross-Fine-Tune Adapter Transfer"
- Author: Patryk Gumny

It reports the GPQA Diamond four-arm comparison, token budgets, per-domain results and deployment cautions.

## Notes

- `gfx1151` is supported by the RDNA path but was not validated on this machine.
- WMMA and alternative tile/split settings are opt-in and not proven defaults.
- The adapter is model- and checkpoint-sensitive in effect even when the tensor geometry loads. Validate per model.

## Attribution and license

This is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata), which is MIT licensed. See [`LICENSE`](LICENSE) and [`notices/`](notices).

The AMD loop-adapter execution, fork defaults and this fork's documentation are by **Patryk Gumny**.

## Citation

```text
Gumny, Patryk. Strata AMD Loops. 2026.
Fork of Niko1221/Strata with AMD ROCm/HIP adapter support.
```
