# NInfer · NemoChonk-3090

**High-throughput, lossless-quality inference for `Mistral 5 Nano` (`NemoChonk-Nano-95B-A7B-Preview`) tuned for any single 24 GB RTX 3090 (`sm_86`) with a 32 GB system RAM target.**

Forked from [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all). Our focus is pushing real interactive and long-context (`256K`) decode speeds as high as possible on consumer 24 GB / 32 GB hardware **without sacrificing intelligence** (no dropping active experts, full reasoning preserved, strict perplexity gate `<= 5.015`).

> **Target hardware:** Any NVIDIA RTX 3090 (`24 GB` VRAM, Ampere `sm_86`) · `32 GB` system RAM target (`~30.7 GiB` usable on Linux; scales up cleanly to `64 GB+` hosts) · NVMe SSD  
> **Target model:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`MXFP4`, `95.2B` total / ~`7B` active, `28` routed MoE layers × `512` experts, top-10, `262,144` max context)

---

## Why 3090 + 32 GB RAM needs its own path

Running a 95B MXFP4 MoE model (`~58 GiB` v4 artifact on disk, `~45 GiB` of routed experts alone) on **24 GB VRAM + 32 GB RAM** hits a double memory squeeze that doesn't show up on 48 GB cards or 64–128 GB hosts:

1. **Both VRAM and RAM overflow:** `24 GB` VRAM holds only ~`35–38%` of routed experts, and `~30.7 GiB` usable RAM cannot hold the entire ~`45 GiB` expert table alongside OS buffers and runtime state.
2. **Naive pinning duplicates hot experts and thrashes NVMe:** Without disjoint VRAM/RAM placement and hot-slot locking, VRAM evictions spill back to disk (`157–208 GiB` of NVMe reads in a short 10-prompt bench).
3. **Dense weights + static 256K KV starve the expert cache:** 12-bit/BF16 dense projections, a ~`1.2 GiB` output head, and a statically backed `1,366 MiB` 256K KV allocation steal gigabytes that should hold routed experts on GPU.
4. **Decode kernel & CPU/GPU sync ceilings:** Register-spilled 6-bit unpacks, low-occupancy sparse down-projections (`latent=768`), and futex wakeups in the CPU expert pool limit both zero-miss compute speed and hybrid CPU+PCIe miss handling.

---

## What we're doing & how it works

Our changes live as clean topic commits stacked on `iamwavecut/ninfer-all` `2026-12-18.8` (`b037463c9`):

1. **Disjoint 32 GB RAM pinning + VRAM hot-expert lock (`--expert-lock`, PR 1 `f19a485ec`, aligned in `b2632a8de`)**
   - `order_pinned_experts` pins host experts in routing-profile order matching `ExpertDelivery::prime`'s exact tie-breaks, skipping the experts expected in VRAM so the `32 GB` host tier holds the *next* hottest tier instead of duplicating VRAM slots (`4,138` of `4,496` persistent profile experts locked in VRAM, `358` host-pinned, zero stranded hot experts).
   - `--expert-lock` pins profile-hot VRAM experts that have no host RAM copy (`Pending`, never victimized), cutting short-bench NVMe reads from `157–208 GiB` down to `8.7–19 GiB` with zero arithmetic change.
2. **Load-time 6/8-bit dense & Q6 output head (`--dense-bits mixed --lm-head-q6`, PR 2 `3b5e0162b` + `b2632a8de`)**
   - Re-quantizes non-expert matrices directly from the v4 artifact at load into compact 32-weight block row layouts and immediately drops source BF16 host memory (zero host overcommit).
   - `mixed` keeps GDN mixers, DSA indexers, and MTP linear at 8-bit while packing dense, shared MLP, latent, and attention projections (plus `output/weight` with `--lm-head-q6`, shrinking head storage to `624 MiB` and freeing `576 MiB`) at 6-bit — increasing GPU expert capacity without hurting perplexity.
3. **Ampere `sm_86` decode & hybrid CPU/GPU speedups (`7dec020b0`)**
   - Rewrote the 6-bit `Columns<3>` loader (`projection.cu`) to use two aligned 32-bit loads with hardware `__funnelshift_r` extraction and `__launch_bounds__(256, 2)`, eliminating register/stack spills (`128` registers, `0` stack; isolated projections `2.5–3.8×` faster: `4096×3072` `52.60 → 16.66 µs`, `18432×3072` `242.77 → 63.28 µs`).
   - Added a finer `Tile=16` (`64`-thread) narrow kernel (`experts.cu`) strictly for the sparse missing-expert down-projection (`n=1`), dropping one-pair latency from `32.08 µs` to `20.71 µs`.
   - Removed `mutex_` / `condition_variable::notify_all()` syscalls on the spinning `CpuSpinPool` fast path and streamlined CPU decode task partitioning (`cpu_experts.cpp`).
4. **Adaptive 32K-step KV-to-expert lending (`--expert-cache-adaptive`, `2c90f3bed`)**
   - Reserves the full `--max-context` virtual address range via `GrowableRegion` so CUDA Graphs stay valid, while backing physical KV memory in `32,768`-token increments.
   - Unused KV suffix memory is lent to the elastic GPU expert cache (`4,982 → 5,518` total decode slots with `--lm-head-q6` = `14,336 MiB`), then recalled automatically in `32K` steps when longer prompts or restored contexts need it (with locked experts prioritized ahead of pageable slots).
5. **Agent-friendly prefix retention on 32 GB (`--expert-host-mib 26200 --host-cache-mib 512`)**
   - Sets a tight `512 MiB` pinned host checkpoint store alongside `26,200 MiB` of pinned host experts so background tool/approval/cron calls do not wipe an active multi-turn session's prefix state (validated restoring `10,052` tokens / `81.16 MB` H2D across interruptions).

---

## Verified benchmarks & quality gates (deployed `2c90f3bed`)

Measured at **256K (`262,144`) context** on WaveCut's updated MXFP4 v4b artifact (`58 GiB`), greedy decode, `2×400` token prompts + held-out prompts on RTX 3090 (`366 W`) + Ryzen 5 5500 (`2133 MT/s` DDR4) + 32 GB RAM (`5,946`-token `ppl_big.txt` gate `<= 5.015`):

| Build / Config | Context | Main bench | Held-out | Code | Thinking | Slots | `ppl_big.txt` (Wide / Narrow) | Status |
|---|---|---|---|---|---|---|---|---|
| Stock `ninfer-all` `2026-12-17.4` | 64K / 500K | `20.36` / `15.18` | — | `12.2` (@500K) | `11.9` (@500K) | 3,860 / 2,354 | `5.0030` | Superseded |
| Stock `ninfer-all` `2026-12-18.8` (`b037463c9`) | 64K | `36.5` | `33.0` | — | — | 4,722 | `5.01516` | Baseline (`157 GiB` disk) |
| PR 1 + PR 2 (`3b5e0162b`, `--dense-bits mixed`) | 256K | `52.47` | `52.27` | `44.55` | `49.35` | 4,982 | `5.011980` | Validated fallback |
| **Deployed `opt/crank-3090` (`2c90f3bed`)** | **256K** | **`69.70 tok/s`** | **`66.03 tok/s`** | **`56.20`** | **`60.10`** | **5,518** | **`5.011191` / `5.011284`** | **Live & validated** |

### Additional deployed `2c90f3bed` metrics
- **Per-prompt `2×400` breakdown:** Code `56.20` · Thinking `60.10` · French `70.95` · Story `80.00` · Chinese `81.25` tok/s (min/max `53.4 / 81.4`). Held-out: Math `56.8` · Agent `63.3` · Medicine `71.0` · Japanese `73.0` tok/s.
- **Long-context & prefill:** `64K` prefill **`2.71k tok/s`**; **`214,855`-token** probe **`2.64k tok/s` prefill / `66.2 tok/s` decode** (recall/coherence PASS).
- **Cache, I/O & footprint (`2×400` main):** `84.8%` expert hit rate (`82.1%` held-out), `239.2 GiB` moved (`vs 285.1 GiB`), `92,983` `cpu_routes` (`vs 114,295`), `29.69 GiB` RSS / `218 MiB` swap at bench end. Full `2×400` validation still read **`18.04 GiB`** from disk (`4.90–6.23 GiB` on `1×256` screens; tight 32 GB RAM does not eliminate NVMe reads).
- **Isolated Nsight + host trace deltas (PR2 → `2c90f3bed`):** Pure GPU compute `14.68 → 10.18 ms/tok` (`project_kernel` `8.693 → 5.062 ms`, `head` `1.539 → 0.756 ms`), H2D memcpy `113.86 → 97.16 MB/tok` (`9.094 → 7.737 ms`), host futex syscalls `20.92 → 17.74 / tok`. Live agent traffic at `96K–154K` context observes `56–59 tok/s` decode and `2.3–2.6k tok/s` prefill.
- **Verification suite on deployed binary:** `eval_quality.py` `9/9`, `[TOOL_CALLS]` + JSON-Schema probes PASS (`3/3`), `64K` & `~215K` recall PASS, host-cache interruption (`10,052` tokens reused / `81.16 MB` H2D) PASS, `ctest` (`mistral5_kernels`, `expert_delivery`, `cli_options`) `3/3`, `compute-sanitizer synccheck` `0` errors *(disclosure: `racecheck` hit NinFer's 120 s host-service watchdog / target instrumentation error and did not complete cleanly)*.

> **Rejected on 3090 + 32 GB (tested & discarded):**  
> - **MTP (`--spec mtp`, `draft=1..2`, `--draft-min-p 0.4..0.7`):** `41.24–46.04 tok/s` despite `52.8–75.3%` acceptance — verifying draft rounds amplifies PCIe/NVMe expert transfers past acceptance gains.  
> - **`--kv-dtype rk4v4`:** PPL rose to `5.023517`, failing the `<= 5.015` intelligence gate.  
> - **`--lm-head-q8` (`66.38 / 66.12` screen):** Slower and slightly higher wide PPL (`5.014366`) than `--lm-head-q6` (`5.011191`).  
> - **Blended custom routing profile (`69.42` main / `66.75` held-out):** Helped code (`63.85`) but hurt thinking (`52.85`) vs WaveCut's embedded profile (`71.36 / 66.78` screen).

---

## RTX 3090 Portability & 32 GB Target Design

This repository is **portable across any RTX 3090 (`sm_86`) Linux/Windows build and any x86-64 CPU**:

- **Zero machine-specific paths or CPU hardcodes:** No local model paths, hostnames, SM-count constants, or CPU-brand compiler flags (`-mtune` is not used). `CpuExperts` auto-detects AVX2/AVX-512 and dynamically balances CPU vs PCIe misses by measured speed; GPU memory/cache layout is sized via `cudaMemGetInfo()` at startup. Also compatible with newer Ampere/Ada/Blackwell GPUs (`-DCMAKE_CUDA_ARCHITECTURES=...`).
- **Tuned for a 32 GB system RAM ceiling (`~30.7 GiB` usable):**
  - `--expert-host-mib 26200 --host-cache-mib 512` leaves headroom for the `1.5 GiB` mapped token embedding and OS/runtime pages (`~29.7 GiB` RSS).
  - **Pinning auto-estimate (`src/models/mistral5/model.cpp`):** Estimates non-expert device allocations (`kFixed = 5344 MiB` + `5248 B/token`) assuming `--kv-dtype fp8` and `--max-concurrency 1` so host RAM pinning avoids duplicating VRAM slots. If you change `--kv-dtype` (e.g. `bf16`) or concurrency, pass `--expert-cache-mib` explicitly so host pinning assumes the real cache size.
  - **`--expert-cache-adaptive` scope:** Currently requires `--max-concurrency 1` without `--spec mtp` or `--tensor-parallel`.
- **If you have `64 GB+` system RAM:** You can pin the entire ~`45 GiB` expert table (`--expert-host-mib 48000`) and raise `--host-cache-mib` (`4096–8192`) to eliminate all NVMe expert misses while keeping every `sm_86` kernel, Q6/mixed weight, and KV-lending speedup.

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

Make sure `LimitMEMLOCK=infinity` (`ulimit -l unlimited`) is set so pinned host allocations succeed. Recommended OS settings for hybrid CPU+GPU execution: `performance` CPU governor and `sudo nvidia-smi -pm 1`.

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
