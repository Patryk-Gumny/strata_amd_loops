# AMD loop-adapter notes

**Author:** Patryk Gumny

This tree is a GPU-only variant of the AMD loop-adapter path. It does not use
CPU-specific worker counts, affinity masks or i9 assumptions.

## Changes

Two RDNA packed-mode paths are default-on when their shape preconditions hold:

1. `STRATA_LOOP_PAIR` — same-input compatible rank-16 GDN A/B, QSA K/V and
   shared gate/up projections share dispatches.
2. `STRATA_LOOP_VECTOR_A` — aligned rank-16 packed FP16 A loads use the
   vectorized path.

Both keep the original fallback for unmatched shapes, aliases, ranks, dtypes or
shared-scratch conflicts.

Opt out:

```text
STRATA_LOOP_PAIR=0
STRATA_LOOP_VECTOR_A=0
```

Unset means on. `STRATA_LOOP_RDNA=reference` still disables the packed RDNA path
entirely.

## Build and test

Windows:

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

Linux:

```bash
ROCM_PATH=/opt/rocm \
STRATA_HIP_ARCHS='gfx1100' \
bash tools/packaging/build_loop_rdna_linux.sh
```

## Scope

- No CPU-specific default.
- No handoff, cache-policy or prefill CPU-share change.
- No default tile8, WMMA, publication-thread or host-route change.
- WMMA and non-default tile/split settings are experimental.

## Attribution

AMD loop-adapter changes and documentation by **Patryk Gumny**. The base engine
is the MIT-licensed [Niko1221/Strata](https://github.com/Niko1221/Strata) fork and
its contributors; see `LICENSE` and `notices/`.
