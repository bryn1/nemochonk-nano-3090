# NInfer · NemoChonk-3090

**High-throughput, lossless inference for `Mistral 5 Nano` (`NemoChonk-Nano-95B-A7B-Preview`) tuned specifically for a single 24 GB RTX 3090 (`sm_86`) and 32 GB system RAM.**

Forked from [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all). Our focus is pushing real interactive and long-context (`256K`) decode speeds as high as possible on consumer 24 GB / 32 GB hardware **without sacrificing intelligence** (no dropping active experts, no quality-degrading KV/weight hacks past baseline perplexity).

> **Target hardware:** NVIDIA RTX 3090 (`24 GB` VRAM, Ampere `sm_86`) · `32 GB` system RAM (`~30.7 GiB` usable on Linux) · NVMe SSD  
> **Target model:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`MXFP4`, `95.2B` total / ~`7B` active, `28` routed MoE layers × `512` experts, top-10, `262,144` max context used here)

---

## Why 3090 + 32 GB RAM needs its own path

Running a 95B MXFP4 MoE model (`~58 GiB` v4 artifact on disk, `~45 GiB` of routed experts alone) on **24 GB VRAM + 32 GB RAM** hits a nasty memory squeeze that doesn't show up on 48 GB cards or 64–128 GB hosts:

1. **Both VRAM and RAM overflow:** `24 GB` VRAM holds only ~`35–38%` of routed experts, and `30.7 GiB` usable RAM cannot hold the entire ~`45 GiB` expert table alongside OS buffers and runtime state.
2. **Naive pinning duplicates hot experts and thrashes NVMe:** Without disjoint VRAM/RAM placement and hot-slot locking, VRAM evictions spill back to disk (`157–208 GiB` of NVMe reads in a short 10-prompt bench).
3. **Dense weights + static 256K KV starve the expert cache:** 12-bit/BF16 dense projections, a ~`1.2 GiB` output head, and a statically backed `1,366 MiB` 256K KV allocation steal gigabytes that should hold routed experts on GPU.
4. **Decode kernel & CPU/GPU sync ceilings:** Register-spilled 6-bit unpacks, low-occupancy sparse down-projections (`latent=768`), and futex/mutex wakeups in the CPU expert pool limit both zero-miss compute speed and hybrid CPU+PCIe miss handling.

---

## What we're doing & how it works

Our changes live as clean topic commits stacked on `iamwavecut/ninfer-all` `2026-12-18.8` (`b037463c9`):

1. **Disjoint 32 GB RAM pinning + VRAM hot-expert lock (`--expert-lock`, PR 1 `f19a485ec`, refined in `b2632a8de`)**
   - `order_pinned_experts` pins host experts in routing-profile order matching `ExpertDelivery::prime`'s exact tie-breaks, skipping the experts expected in VRAM so the `32 GB` host tier holds the *next* hottest tier instead of duplicating VRAM slots.
   - `--expert-lock` pins profile-hot VRAM experts that have no host RAM copy (`Pending`, never victimized), cutting short-bench NVMe reads from `157 GiB` down to `8.7–19 GiB` with zero arithmetic change.
2. **Load-time 6/8-bit dense & Q6 output head (`--dense-bits mixed --lm-head-q6`, PR 2 `3b5e0162b` + `b2632a8de`)**
   - Re-quantizes non-expert matrices directly from the v4 artifact at load into compact 32-weight block row layouts and immediately drops source BF16 host memory (zero host overcommit).
   - `mixed` keeps GDN mixers, DSA indexers, and MTP linear at 8-bit while packing dense, shared MLP, latent, and attention projections (plus `output/weight` with `--lm-head-q6`, freeing another `576 MiB`) at 6-bit — increasing GPU expert capacity without hurting perplexity.
3. **Ampere `sm_86` decode & hybrid CPU/GPU speedups (`7dec020b0`)**
   - Rewrote the 6-bit `Columns<3>` loader (`projection.cu`) to use aligned `uint2` loads with hardware `__funnelshift_r` extraction and tuned `__launch_bounds__`, eliminating register/stack spills (`2.5–3.8×` faster isolated dense projections — the largest single throughput win).
   - Added a finer `Tile=16` (`64`-thread) narrow kernel (`experts.cu`) for sparse missing-expert down-projections, dropping one-pair down-projection latency from `32.1 µs` to `20.7 µs` across the 3090's 82 SMs.
   - Removed `mutex_` / `condition_variable::notify_all()` syscalls on the spinning `CpuSpinPool` fast path (`56` futex wakes/token eliminated) and removed per-layer vector allocations in `CpuExperts::compute` decode calls (Ryzen 5 5500 computes ~50% of misses alongside PCIe DMA).
4. **Adaptive 32K-step KV-to-expert lending (`--expert-cache-adaptive`, `2c90f3bed`)**
   - Reserves the full `--max-context` virtual address range via `GrowableRegion` so CUDA Graphs remain valid, while backing physical KV memory in `32,768`-token increments.
   - Unused KV suffix memory is lent to the elastic GPU expert cache (`4,982 → 5,518` total decode slots with `--lm-head-q6`), then recalled automatically in `32K` steps when longer prompts or restored contexts need it.
5. **Agent-friendly prefix retention on 32 GB (`--expert-host-mib 26200 --host-cache-mib 512`)**
   - Instead of disabling host KV caching (`0`), sets a tight `512 MiB` pinned host checkpoint store alongside `26,200 MiB` of pinned host experts so background tool/approval/cron calls do not wipe an active 15K–30K agent session's prefix state.

---

## Benchmarks & quality gate (RTX 3090 24 GB + Ryzen 5 5500 + 32 GB DDR4)

Measured at **256K (`262,144`) context** on WaveCut's updated MXFP4 v4 artifact (`58G`), greedy decode, `2×400` token prompts + held-out prompts (`5,946`-token `ppl_big.txt` gate `<= 5.015`):

| Build / Config | Context | Main bench | Held-out | Code | Slots | `ppl_big.txt` (Wide / Narrow) | Status |
|---|---|---|---|---|---|---|---|
| Stock `ninfer-all` `2026-12-17.4` | 64K / 500K | `20.36` / `15.18` | — | `12.2` (@500K) | 3,860 / 2,354 | `5.0030` | Superseded |
| Stock `ninfer-all` `2026-12-18.8` (`b037463c9`) | 64K | `36.5` | `33.0` | — | 4,722 | `5.01516` | Baseline (`157 GiB` disk) |
| PR 1 + PR 2 (`3b5e0162b`, `--dense-bits mixed`) | 256K | `52.5–53.3` | `52.3–53.1` | `40.7–44.6` | 4,981 | `5.01198` / `5.01233` | Validated |
| **`opt/crank-3090` (`2c90f3bed`, `+ --lm-head-q6 --expert-cache-adaptive`)** | **256K** | **`71.36 tok/s`** | **`66.78 tok/s`** | **`59.20`** | **5,518** | **`5.01119` / `5.01128`** | Candidate (full suite running) |

> **Rejected on 3090 + 32 GB (tested & discarded):**  
> - **MTP (`--spec mtp`, 6 draft/min-p configs):** `41.2–46.0 tok/s` despite `52.8–75.3%` draft acceptance — verifying speculative tokens amplifies PCIe/NVMe expert miss transfers beyond what acceptance buys back.  
> - **`--kv-dtype rk4v4`:** PPL rose to `5.023517`, failing our `<= 5.015` intelligence gate.

---

## Building for RTX 3090 (`sm_86`) on Linux

Follow [`docs/build-linux.md`](docs/build-linux.md) with `-DCMAKE_CUDA_ARCHITECTURES=86`:

```bash
cmake -S . -B build-sm86 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DNINFER_BUILD_APPS=ON
cmake --build build-sm86 --parallel
```

> [!IMPORTANT]
> **Ubuntu CUDA 12/13 ABI trap:** If `/usr/lib/x86_64-linux-gnu/` still holds CUDA 12.x host libraries (`libcudart.so.12`, `libcublas.so.12`) alongside CUDA 13.3 headers, CMake may link `libcudart.so.12`. Because CUDA 13 changed `cudaDeviceProp`, the mixed linkage shifts struct fields (`multiProcessorCount` reads `1` SM instead of `82`, `sharedMemPerBlockOptin` reads `4 GiB`) and breaks route profiles and shared memory allocation. Pass explicit overrides pointing at `/usr/local/cuda-13.3/lib64/` (`CUDA_cudart_LIBRARY`, `CUDA_cudart_static_LIBRARY`, `CUDA_cublas_LIBRARY`, `CUDA_cublas_static_LIBRARY`, `CUDA_cublasLt_LIBRARY`, `CUDA_cublasLt_static_LIBRARY`, `CUDA_culibos_LIBRARY`) and verify with `ldd build-sm86/apps/ninfer-serve | grep cudart`.

---

## Recommended 3090 + 32 GB launch config

Make sure `LimitMEMLOCK=infinity` (`ulimit -l unlimited`) is set so pinned host allocations succeed. Recommended OS settings for hybrid CPU+GPU execution: `performance` CPU governor, `sudo nvidia-smi -pm 1`, and RAM XMP enabled in BIOS if your DDR4 sticks are clocked down to JEDEC 2133 MT/s.

```bash
./build-sm86/apps/ninfer-serve \
  /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer \
  --model-id NemoChonk-Nano-95B-A7B \
  --max-concurrency 1 \
  --host 0.0.0.0 --port 8080 \
  --expert-residency host \
  --expert-host-mib 26200 \
  --host-cache-mib 512 \
  --expert-lock \
  --dense-bits mixed \
  --lm-head-q6 \
  --expert-cache-adaptive \
  --structured-output \
  --max-context 262144
```

*(Using `--host-cache-mib 0` with `--expert-host-mib 27000` squeezes ~800 MiB more experts into RAM for single-stream benchmarks, at the cost of evicting your prompt prefix cache whenever another request hits `:8080`.)*

---

## Repository branches

- `nemochonk-3090` — default landing branch (latest NemoChonk-3090 tree + this README)
- `opt/crank-3090` — full active optimization stack (`pr1` + `pr2` + decode kernels + `--lm-head-q6` + `--expert-cache-adaptive`)
- `pr1-expert-lock-pinning` — standalone upstream PR candidate (`f19a485ec`)
- `pr2-dense-bits` — stacked upstream PR candidate (`3b5e0162b`)
- `master` — untouched mirror of upstream `iamwavecut/ninfer-all`

## Upstream & License

All core engine architecture, prefill spans, MXFP4/GDN/DSA kernels, and upstream docs (`docs/`) come from [**iamwavecut/ninfer-all**](https://github.com/iamwavecut/ninfer-all), continuing [NInfer](https://github.com/Neroued/ninfer) through the `NInfer-3090` line.

Licensed under **Apache-2.0**, matching upstream.
