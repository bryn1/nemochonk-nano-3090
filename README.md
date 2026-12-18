# NInfer · NemoChonk-3090

**High-throughput, lossless-quality inference for `Mistral 5 Nano` (`NemoChonk-Nano-95B-A7B-Preview`) tuned for any single 24 GB RTX 3090 (`sm_86`) with a 32 GB system RAM target.**

Forked from [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all). Our focus is pushing real interactive and long-context (`256K`) decode speeds as high as possible on consumer 24 GB / 32 GB hardware **without sacrificing intelligence** (no dropping active experts, full reasoning preserved, strict perplexity gate `<= 5.015`).

> **Target hardware:** Any NVIDIA RTX 3090 (`24 GB` VRAM, Ampere `sm_86`) · `32 GB` system RAM target (`~30.7 GiB` usable on Linux; scales up cleanly to `64 GB+` hosts) · NVMe SSD  
> **Target model:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`MXFP4`, `95.2B` total / ~`7B` active, `28` routed MoE layers × `512` experts, top-10, `262,144` max context)

---

## Why 3090 + 32 GB RAM needs its own path

Running a 95B MXFP4 MoE model (`~58 GiB` v4 artifact on disk, `~45 GiB` of routed experts alone) on **24 GB VRAM + 32 GB RAM** hits a double memory squeeze that doesn't show up on 48 GB cards or 64–128 GB hosts:

1. **Both VRAM and RAM overflow:** `24 GB` VRAM holds ~`39–40%` of routed experts, and `~30.7 GiB` usable RAM cannot hold the entire ~`45 GiB` expert table alongside OS buffers and runtime state.
2. **Naive pinning duplicates hot experts and thrashes NVMe:** Without disjoint VRAM/RAM placement and hot-slot locking, VRAM evictions spill back to disk (`157–208 GiB` of NVMe reads in a short 10-prompt bench).
3. **Dense weights + static 256K KV + prefill buffers starve the expert cache:** 12-bit/BF16 dense projections, a ~`1.2 GiB` output head, oversized prompt-span buffers, and statically backed `1,366 MiB` 256K KV allocations steal gigabytes that should hold routed experts on GPU.
4. **Decode kernel & CPU/GPU sync ceilings:** Register-spilled 6-bit unpacks, low-occupancy sparse down-projections (`latent=768`), sequential router barriers, and futex sleeps in file-read/CPU pools limit both zero-miss compute speed and hybrid CPU+PCIe miss handling.

---

## What we're doing & how it works

Clean topic commits stacked on `iamwavecut/ninfer-all` `2026-12-18.8` (`b037463c9`):

1. **Disjoint 32 GB RAM pinning + VRAM hot-expert lock (`--expert-lock`, `f19a485ec`, aligned in `b2632a8de` + `0c731e004`)**
   - `order_pinned_experts` pins host experts in routing-profile order matching `ExpertDelivery::prime`'s exact tie-breaks, skipping experts expected in VRAM so the `32 GB` host tier holds the *next* hottest tier instead of duplicating VRAM slots (`4,259` of `4,678` persistent profile experts locked in VRAM, zero stranded hot experts).
   - `--expert-lock` pins profile-hot VRAM experts that have no host RAM copy (`Pending`, never victimized), cutting short-bench NVMe reads from `157–208 GiB` down to `8.7–19 GiB` (and `10.3–10.6 GiB` in full `2×400` runs with `0c731e004`) with zero arithmetic change.
2. **Load-time 6/8-bit dense & Q6 output head (`--dense-bits mixed --lm-head-q6`, `3b5e0162b` + `b2632a8de`)**
   - Re-quantizes non-expert matrices directly from the v4 artifact at load into compact 32-weight block row layouts and immediately drops source BF16 host memory (zero host overcommit).
   - `mixed` keeps GDN mixers, DSA indexers, and MTP linear at 8-bit while packing dense, shared MLP, latent, and attention projections (plus `output/weight` with `--lm-head-q6`, shrinking head storage to `624 MiB` and freeing `576 MiB`) at 6-bit.
3. **Ampere `sm_86` decode kernels (`7dec020b0` + `0c731e004`)**
   - Rewrote 6-bit `Columns<3>` loads (`projection.cu`) to use aligned 32-bit loads + `__funnelshift_r`, then added lossless BF16 `4×1` `project_1_fast_kernel` (`__ldcs`, `uint4` Q8, contiguous Q6 `eval16`) and a 16-lane half-warp `project_1_q6_768_kernel` (`cols==768`), driving `project_kernel` from `8.693 → 5.062 → 4.388 ms/tok` (isolated `4096×3072` `52.60 → 16.66 µs`, `18432×3072` `242.77 → 63.28 µs`).
   - Added a `Tile=16` (`64`-thread) sparse-stage narrow kernel (`experts.cu`, `n=1`) with `__ldcs` streaming loads (`32.08 → 20.71 µs` per missing pair).
   - Replaced `route_kernel`'s multi-pass loop (`kernels.cu`) with a 1-barrier bit-exact warp-local top-10 + warp-0 merge.
4. **Low-latency CPU experts, batched I/O & tighter host RAM (`7dec020b0` + `0c731e004`)**
   - Eliminated `mutex_`/`notify_all()` on the spinning `CpuSpinPool` fast path, added waiter-tracked `_mm_pause()` spinning (`kSpinLimit = 250000`) ahead of futex sleeps in `file_read_pool.cpp`, batched DMA + unpinned CPU reads into one `FileReadPool::read()` with streaming DMA H2D (`expert_delivery.cu`), and switched `cpu_rows_avx2.cpp` to `vpshufb` signed-int LUT + deferred block scale + `_mm_prefetch`.
   - Cut `staging_bytes` (`128 → 32 MiB`) and added `::malloc_trim(0)` after `load()`, allowing `--expert-host-mib 26500` alongside `--host-cache-mib 512`.
5. **Fine-grained `2 MiB` KV-to-expert lending & VRAM reclaim (`--expert-cache-adaptive`, `2c90f3bed` + `0c731e004`)**
   - Reserves full `--max-context` virtual address space via `GrowableRegion` (keeping CUDA Graphs valid) while backing physical KV in **`256`-token (`2 MiB` VMM granule) steps** instead of static `262K` or `32K` jumps.
   - Reclaimed `424 MiB` of permanent decode VRAM by capping `plan_span()` at `8,192` tokens (`streams` `576 → 288 MiB`) and lowering `index_rows` (`264 → 128 MiB`), bringing expert cache from **`4,982` → `5,518` → `5,700` slots (`14,916 MiB`)** and aligning `model.cpp` `kFixed = 4960 MiB`.
6. **Agent-friendly prefix retention on 32 GB (`--expert-host-mib 26500 --host-cache-mib 512`)**
   - Keeps a `512 MiB` pinned host checkpoint store alongside `26,500 MiB` of pinned host experts so background tool/approval/cron requests do not wipe an active multi-turn session's prefix cache (`10,052 / 10,156 = 99.8%` restored, `81.16 MB` H2D in `cache2.py`).

---

## Verified benchmarks & quality gates (deployed `0c731e004`)

Measured at **256K (`262,144`) context** on WaveCut's updated MXFP4 v4b artifact (`58 GiB`), greedy decode, `2×400` token prompts + held-out prompts on RTX 3090 (`366 W`) + Ryzen 5 5500 (`2133 MT/s` DDR4) + 32 GB RAM (`5,946`-token `ppl_big.txt` gate `<= 5.015`):

| Build / Config | Context | Main bench | Held-out | Code | Thinking | Slots | `ppl_big.txt` (Wide / Narrow) | Status |
|---|---|---|---|---|---|---|---|---|
| Stock `ninfer-all` `2026-12-17.4` | 64K / 500K | `20.36` / `15.18` | — | `12.2` (@500K) | `11.9` (@500K) | 3,860 / 2,354 | `5.0030` | Superseded |
| Stock `ninfer-all` `2026-12-18.8` (`b037463c9`) | 64K | `36.5` | `33.0` | — | — | 4,722 | `5.01516` | Baseline (`157 GiB` disk) |
| PR 1 + PR 2 (`3b5e0162b`, `--dense-bits mixed`) | 256K | `52.47` | `52.27` | `44.55` | `49.35` | 4,982 | `5.011980` | Fallback |
| `opt/crank-3090` (`2c90f3bed`, `+ Q6 head + 32K KV loan`) | 256K | `69.70` | `66.03` | `56.20` | `60.10` | 5,518 | `5.011191` / `5.011284` | Fallback |
| **Deployed `opt/crank-3090-p2` (`0c731e004`)** | **256K** | **`72.99 / 73.56 tok/s`** | **`75.94 tok/s`** | **`56.65 / 58.30`** | **`55.15 / 56.20`*** | **5,700** | **`5.011191` / `5.004707`** | **Live & validated** |

*\*`thinking` showed cold-round-1 → warm-round-2 variance (`43.1–46.1` → `66.3–67.2 tok/s`).*

### Additional deployed `0c731e004` metrics
- **Per-prompt `2×400` breakdown (`final3b-26500`):** Code `58.30` (`[51.9, 64.7]`) · Thinking `56.20` (`[46.1, 66.3]`) · French `79.00` · Story `86.85` · Chinese `87.45` tok/s (min/max `46.1 / 88.0`; round-2 mean `77.32 tok/s`). Held-out (`2×400`): Math `66.75` · Agent `70.60` · Medicine `81.50` · Japanese `84.90` tok/s.
- **Long-context & prefill:** `64K` prefill **`2.65–2.78k tok/s`** (`64K` recall decode **`76.8 tok/s`** vs `68.1`); **`214,855`-token** probe **`2.63k tok/s` prefill / `73.3 tok/s` decode** (vs `66.2`, recall/coherence PASS).
- **Cache, I/O & footprint (`2×400` main):** `5,700` slots (`14,916 MiB`, `4,259` of `4,678` locked), `85.2%` expert hit rate (`84.3%` held-out), `228.9–229.3 GiB` moved (vs `239.2`), **`10.32–10.59 GiB` disk read** (down `-41–43%` from `18.04 GiB`), `29.38–29.40 GiB` RSS / `606–626 MiB` swap (`755 MiB` at `215K`).
- **Nsight trace delta (`2c90f3bed → 0c731e004`, 62 decode tokens):** Decode wall `25.884 → 22.432 ms/tok`, kernel sum `24.039 → 19.970 ms/tok`, `wait_phase` `13.860 → 10.612 ms/tok`, `project_kernel` `5.062 → 4.388 ms/tok`, H2D memcpy `97.16 → 90.44 MB/tok` (`7.737 → 7.163 ms/tok`).
- **Verification suite on deployed binary:** `eval_quality.py` `9/9`, `[TOOL_CALLS]` + JSON-Schema PASS (`3/3`), `64K` & `~215K` recall PASS, `cache2.py` host-cache interruption PASS (`10,052 / 10,156 = 99.8%`, `81.16 MB` restored; `cache.py` hit `8,192 / 10,050 = 81.5%` because anchors align to the `8,192`-token span), `ctest` (`mistral5_kernels`, `expert_delivery`, `cli_options`) `3/3`, `compute-sanitizer synccheck` `0` errors *(disclosure: `racecheck` hit the 180 s timeout — header only)*.

> **Rejected on 3090 + 32 GB (tested & discarded):**  
> - **MTP & `--adaptive-mtp` (fixed `draft=1..2`, `--draft-min-p 0.4..0.7`, adaptive 1–3 with elastic KV):** `41.2–66.2 tok/s` main / `60.9–65.9` held-out (`24.9–32.9 GiB` disk read) — draft verification and `~586 MiB` MTP overhead overwhelm PCIe Gen 3 / 32 GB RAM.  
> - **`io_uring` buffered (`63.03 / 64.78`) & `O_DIRECT` (`66.95 / 62.98`, `34.07 GiB` disk):** Both trailed `FileReadPool`'s spin-polled `pread` path (`70.84 / 69.72`).  
> - **`__dp4a` projections (`71.04 / 70.85`), `__dp4a` narrow experts (`72.05 / 70.33`), AVX2 INT8 `maddubs` (`72.39 / 72.42`):** All trailed lossless `4×1` BF16 + `vpshufb` (`73.65 / 72.90`).  
> - **`--kv-dtype rk4v4`:** PPL rose to `5.023517` (`> 5.015` gate). **`sk4v4` (`#1003`) & `--expert-route-bias` (`#983`):** Skipped (recall flip / lossy).  
> - **`--lm-head-q8` (`66.38 / 66.12` screen):** Slower and higher wide PPL (`5.014366`) than `--lm-head-q6` (`5.011191`).  
> - **Blended custom routing profile (`69.42` main / `66.75` held-out):** Helped code but hurt thinking vs WaveCut's embedded profile.  
> - **`SPAN_CHUNKS=2` + `SCORE_MIB=64`:** Collapsed 64K prefill `2.76k → 1.92k tok/s`.

---

## RTX 3090 Portability & 32 GB Target Design

This repository is **portable across any RTX 3090 (`sm_86`) Linux/Windows build and any x86-64 CPU**:

- **Zero machine-specific paths or CPU hardcodes:** No local model paths, hostnames, SM-count constants, or CPU-brand compiler flags (`-mtune` is not used). `CpuExperts` auto-detects AVX2/AVX-512 and dynamically balances CPU vs PCIe misses by measured speed; GPU memory/cache layout is sized via `cudaMemGetInfo()` at startup. Also compatible with newer Ampere/Ada/Blackwell GPUs (`-DCMAKE_CUDA_ARCHITECTURES=...`).
- **Tuned for a 32 GB system RAM ceiling (`~30.7 GiB` usable):**
  - `--expert-host-mib 26500 --host-cache-mib 512` fits alongside the `1.5 GiB` mapped token embedding, `32 MiB` staging, and OS pages (`~29.4 GiB` RSS).
  - **Pinning auto-estimate (`src/models/mistral5/model.cpp`):** Estimates non-expert device allocations (`kFixed = 4960 MiB` + `5248 B/token`) assuming `--kv-dtype fp8` and `--max-concurrency 1` so host RAM pinning avoids duplicating VRAM slots. If you change `--kv-dtype` (e.g. `bf16`) or concurrency, pass `--expert-cache-mib` explicitly so host pinning assumes the real cache size.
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
  --expert-host-mib 26500 \
  --host-cache-mib 512 \
  --expert-lock \
  --dense-bits mixed \
  --lm-head-q6 \
  --expert-cache-adaptive \
  --structured-output \
  --max-context 262144
```

*(Using `--host-cache-mib 0` with `--expert-host-mib 27000` squeezes ~500 MiB more experts into RAM for single-stream benchmarks, at the cost of evicting your prompt prefix cache whenever another request hits `:8080`.)*

---

## Repository branches

- `nemochonk-3090` — default landing branch (latest NemoChonk-3090 tree + this README)
- `opt/crank-3090-p2` — deployed pass-2 optimization stack (`0c731e004`: `4×1` BF16 / `768`-col Q6, 1-barrier `route_kernel`, `vpshufb` AVX2, `FileReadPool` spin, `2 MiB` KV steps, `8192` span, `32 MiB` staging)
- `opt/crank-3090` — pass-1 optimization stack (`2c90f3bed`: `pr1` + `pr2` + Q6 head + `32K` KV loan)
- `pr1-expert-lock-pinning` — standalone upstream PR candidate (`f19a485ec`)
- `pr2-dense-bits` — stacked upstream PR candidate (`3b5e0162b`)
- `master` — untouched mirror of upstream `iamwavecut/ninfer-all`

## Upstream & License

All core engine architecture, prefill spans, MXFP4/GDN/DSA kernels, and upstream docs (`docs/`) come from [**iamwavecut/ninfer-all**](https://github.com/iamwavecut/ninfer-all), continuing [NInfer](https://github.com/Neroued/ninfer) through the `NInfer-3090` line.

Licensed under **Apache-2.0**, matching upstream.
