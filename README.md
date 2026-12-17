# LuciRust

Fast local LLM inference for AMD's R9700 and Ryzen AI MAX+, alone or together in one machine, with a CUDA build for NVIDIA.

Based on [Luce-Org/lucebox](https://github.com/Luce-Org/lucebox) (Apache-2.0) at `8dacf50`.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-e8e8ed?style=for-the-badge&labelColor=090909)](LICENSE)

[Models](#models) · [**Quick start**](#quick-start) · [Hardware](#hardware) · [Docs](#documentation)

## Features

- Speculative decoding on every model: DFlash2 for Qwen 3.8 27B, MTP for Flash-Next and LuceQwen4 35B Fast, DSpark for DeepSeek and Inkling 2 Mini
- Two chips as one machine: attention, KV cache and the busiest experts on the R9700, the other experts on the Ryzen AI MAX+
- Paged attention and continuous batching for several users
- A prefix cache built for coding agents
- [PFlash](#long-prompts): long prompts compressed before prefill
- [KVFlash](#long-prompts): KV cache paged to system memory for long contexts
- HIP kernels tuned for RDNA4 (`gfx1201`) and RDNA3.5 (`gfx1151`), plus a CUDA build for NVIDIA
- OpenAI Chat Completions and Responses, and the Anthropic Messages API, so Claude Code, Codex, OpenCode, Open WebUI and similar clients connect directly
- Image input on Qwen 3.8 27B and DeepSeek V4 and V4.1, and image generation with MOSS-Image
- Launch profiles for each model, picked from the GPUs it finds

## Models

| Model | Runs on | Files |
|---|---|---|
| Qwen 3.8 27B | R9700, up to 8 users | [target](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/main/Qwen3.8-27B-UD-IQ4_XS.gguf), [drafter](https://huggingface.co/Lucebox/Qwen3.8-27B-DFlash2-GGUF/blob/main/Qwen3.8-27B-DFlash2-Q8_0.gguf) |
| Qwen 3.8 27B Vision | R9700, up to 8 users | [target](https://huggingface.co/Lucebox/Qwen3.8-27B-IQ4_XS-fast-GGUF/blob/main/Qwen3.8-27B-IQ4_XS-pure.gguf), [vision](https://huggingface.co/Lucebox/Qwen3.8-27B-IQ4_XS-fast-GGUF/blob/main/Qwen3.8-27B-mmproj-Q8_0.gguf) |
| [Qwen 3.8 Flash-Next](server/docs/QWEN4EXP.md) | R9700 + Ryzen AI MAX+, or the Ryzen AI MAX+ alone, up to 4 users | [target](https://huggingface.co/Lucebox/Qwen3.8-Flash-Next-GGUF/blob/main/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf), [MTP](https://huggingface.co/Lucebox/Qwen3.8-Flash-Next-GGUF/blob/main/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf) |
| [DeepSeek V4.1 Flash](server/docs/DS41.md) | R9700 + Ryzen AI MAX+ | [target](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF/blob/main/DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf), drafter for [128 GB](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF/blob/main/DeepSeek-V4.1-Flash-1017-DSpark-draft-MXFP4-Q8.gguf) or [192 GB](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF/blob/main/DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf) |
| [DeepSeek V4 Flash](server/docs/DS4.md) | Ryzen AI MAX+ | [target](https://huggingface.co/Lucebox/DeepSeek-V4-Flash-0731-ROCmFP3/blob/main/DeepSeek-V4-Flash-0731-ROCMFPX-MIX-STRIX.gguf), [drafter](https://huggingface.co/Lucebox/DeepSeek-V4-Flash-0731-DSpark-GGUF/blob/main/DeepSeek-V4-Flash-0731-DSpark-draft-Q4RMFP4-denseF16.gguf) |
| [LuceLoop 26B Fast](share/model_cards/inkling-2-mini.json) *(built on Inkling 2 Mini)* | R9700 + Ryzen AI MAX+, R9700, or Ryzen AI MAX+ alone | [IQ4_NL](https://huggingface.co/Lucebox/LuceLoop-26B-Fast-GGUF/blob/main/LuceLoop-26B-Fast-IQ4_NL.gguf), [16 GB](https://huggingface.co/Lucebox/LuceLoop-26B-Fast-GGUF/blob/main/LuceLoop-26B-Fast-IQ4_NL-16GB.gguf), [DSpark](https://huggingface.co/Lucebox/LuceLoop-26B-Fast-GGUF/blob/main/mtp.safetensors) |
| LuceQwen4 35B Fast *(built on Qwen4-35B-A3B)* | R9700 (256K), or R9700 + Ryzen AI MAX+ (up to 10 × 256K) | [UD-Q4_K_XL](https://huggingface.co/Lucebox/LuceQwen4-35B-Fast-GGUF/tree/main/UD-Q4_K_XL) ([shard 1](https://huggingface.co/Lucebox/LuceQwen4-35B-Fast-GGUF/blob/main/UD-Q4_K_XL/LuceQwen4-35B-Fast-UD-Q4_K_XL-00001-of-00002.gguf), [PLE shard 2](https://huggingface.co/Lucebox/LuceQwen4-35B-Fast-GGUF/blob/main/UD-Q4_K_XL/LuceQwen4-35B-Fast-UD-Q4_K_XL-00002-of-00002.gguf)) |
| [MOSS-Image 5B](optimizations/image_gen/README.md) | R9700 | [model](https://huggingface.co/Comfy-Org/MOSS-Image/blob/main/diffusion_models/moss_image_sft_bf16.safetensors) |

Every model runs on both the 128 GB and the 192 GB Ryzen AI MAX+. The Qwen and DeepSeek models take PFlash, and the Qwen models KVFlash. The model files are published by upstream on Hugging Face; this fork has not re-measured their speed.

## Hardware

LuciRust is built for two AMD chips, alone or in the same machine:

- Radeon AI PRO R9700 (RDNA4, `gfx1201`), 32 GB
- Ryzen AI MAX+ 395 or 495 (RDNA3.5 iGPU, `gfx1151`), 128 or 192 GB of unified memory

Together, the R9700 runs what every token touches and the iGPU holds what doesn't fit on the card:

| Model | On the R9700 | On the Ryzen AI MAX+ |
|---|---|---|
| Qwen 3.8 Flash-Next | attention, KV cache, dense layers, MTP drafter | the routed experts, 72 GiB |
| DeepSeek V4.1 Flash, 128 GB | dense layers, drafter, about 10 GiB of the busiest experts | the next busiest experts; the rest stream from the SSD |
| DeepSeek V4.1 Flash, 192 GB | dense layers, drafter, about 12 GiB of the busiest experts | every other expert, about 150 GiB |
| Inkling 2 Mini | dense layers, KV cache, DSpark drafter, 74% of MoE experts, 79% of output head | 26% of MoE experts and 21% of output head in parallel (or full model alone via `--profile inkling2-halo`) |
| LuceQwen4 35B Fast | all active weights, GDN states, embedded MTP, 256K KV (10.7 GiB PLE mapped in RAM) | free for a second model, or up to 10 × 256K KV overflow slots |
| Qwen 3.8 27B | the whole model and its drafter | free for a second model |

The R9700 can sit in a PCIe slot or an OCuLink dock; a x4 link is enough. The CUDA build runs on NVIDIA GPUs from Volta onward, and the HIP build also runs on the RX 7900 XT and XTX.

## Quick start

You need Linux with ROCm 7.2 or newer. Only have one of the two chips? See [one chip or another card](#one-chip-or-another-card).

**1. Build for both chips.**

```bash
git clone --recurse-submodules https://github.com/dartsoer-netizen/LuciRust.git
cd LuciRust
cmake -S server -B server/build-hip -DCMAKE_BUILD_TYPE=Release \
  -DLUCE_GPU_BACKEND=hip -DLUCE_HIP_ARCHITECTURES="gfx1201;gfx1151"
cmake --build server/build-hip --target luce_server -j"$(nproc)"
```

For Flash-Next, LuceLoop 26B Fast, and LuceQwen4 35B Fast, add `-DGGML_HIP_GRAPHS=ON`.

**2. Give the iGPU its memory.** By default Linux lets the iGPU use only part of the RAM. Add these to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, then `sudo update-grub` and reboot:

```text
# 128 GB: 96 GiB for the iGPU
amdgpu.gttsize=98304 ttm.pages_limit=25165824

# 192 GB: 176 GiB for the iGPU
amdgpu.gttsize=180224 ttm.pages_limit=46137344
```

**3. Check the GPU order.**

```bash
./server/build-hip/luce_server --list-devices
```

The profiles expect the R9700 as `hip:0` and the iGPU as `hip:1`. External cards sometimes show up the other way round; if so, prefix the commands below with `HIP_VISIBLE_DEVICES=1,0`.

**4. Start a model.** The server picks the profile that matches your GPUs and listens on port 8080.

```bash
# Qwen 3.8 Flash-Next: attention and the MTP drafter on the R9700, experts on the iGPU
hf download Lucebox/Qwen3.8-Flash-Next-GGUF \
  UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{1,2,3,4}-of-00004.gguf \
  MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf --local-dir models/flash-next
./server/build-hip/luce_server \
  models/flash-next/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --draft models/flash-next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --profile qwen-next-r9700-strix
```

```bash
# DeepSeek V4.1 Flash, 128 GB: busiest experts on the R9700, more on the iGPU, the rest on the SSD
hf download Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF \
  DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf \
  DeepSeek-V4.1-Flash-1017-DSpark-draft-MXFP4-Q8.gguf --local-dir models/ds41
ulimit -l unlimited
./server/build-hip/luce_server models/ds41/DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf \
  --draft models/ds41/DeepSeek-V4.1-Flash-1017-DSpark-draft-MXFP4-Q8.gguf

# DeepSeek V4.1 Flash, 192 GB: busiest experts on the R9700, every other expert on the iGPU
hf download Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF \
  DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf \
  DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf --local-dir models/ds41
./server/build-hip/luce_server models/ds41/DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf \
  --draft models/ds41/DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf
```

```bash
# Qwen 3.8 27B: the model and its DFlash2 drafter on the R9700
hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-IQ4_XS.gguf --local-dir models
hf download Lucebox/Qwen3.8-27B-DFlash2-GGUF Qwen3.8-27B-DFlash2-Q8_0.gguf --local-dir models
./server/build-hip/luce_server models/Qwen3.8-27B-UD-IQ4_XS.gguf \
  --draft models/Qwen3.8-27B-DFlash2-Q8_0.gguf
```

```bash
# DeepSeek V4 Flash: on the iGPU
hf download Lucebox/DeepSeek-V4-Flash-0731-ROCmFP3 \
  DeepSeek-V4-Flash-0731-ROCMFPX-MIX-STRIX.gguf --local-dir models
hf download Lucebox/DeepSeek-V4-Flash-0731-DSpark-GGUF \
  DeepSeek-V4-Flash-0731-DSpark-draft-Q4RMFP4-denseF16.gguf --local-dir models
./server/build-hip/luce_server models/DeepSeek-V4-Flash-0731-ROCMFPX-MIX-STRIX.gguf \
  --draft models/DeepSeek-V4-Flash-0731-DSpark-draft-Q4RMFP4-denseF16.gguf \
  --target-device auto --profile ds4-strix
```

```bash
# LuceLoop 26B Fast (independent Lucebox derivative built on Inkling 2 Mini; not affiliated with Thinking Machines Lab):
# auto-picks R9700 + iGPU, R9700 alone, or iGPU alone; auto-discovers mtp.safetensors beside the GGUF
hf download Lucebox/LuceLoop-26B-Fast-GGUF \
  LuceLoop-26B-Fast-IQ4_NL.gguf mtp.safetensors --local-dir models/luceloop-26b-fast
./server/build-hip/luce_server models/luceloop-26b-fast/LuceLoop-26B-Fast-IQ4_NL.gguf
```

```bash
# LuceQwen4 35B Fast (built on Qwen4-35B-A3B): single R9700 with 256K Q8_0 KV, mmap PLE (auto-discovered shard 2), and embedded MTP
hf download Lucebox/LuceQwen4-35B-Fast-GGUF \
  --include "UD-Q4_K_XL/*" --local-dir models/luceqwen4-35b-fast
LUCEBOX_HIP_GRAPHS=1 ./server/build-hip/luce_server \
  models/luceqwen4-35b-fast/UD-Q4_K_XL/LuceQwen4-35B-Fast-UD-Q4_K_XL-00001-of-00002.gguf \
  --target-device hip:0 --cache-type-k q8_0 --cache-type-v q8_0 --max-ctx auto
```

Try it:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a Python LRU cache."}],"max_tokens":256}'
```

For more than one user, add:

| Model | Flags |
|---|---|
| Qwen 3.8 27B | `--paged-attention --max-concurrency 8 --kv-pool-tokens 204800` |
| Qwen 3.8 Flash-Next | `--max-concurrency 4` |
| DeepSeek V4.1 Flash | `--paged-attention --max-concurrency 4 --ds4-prefill sparse` in place of `--draft` |
| LuceQwen4 35B Fast | `--expert-device hip:1 --max-concurrency 10` |

### One chip or another card

On an R9700 alone, run the 27B as above. On a Ryzen AI MAX+ alone, run Flash-Next without `--profile` and DeepSeek V4 as above; DeepSeek V4.1 fits on the iGPU alone with 192 GB. [Recommended setups](server/docs/RECOMMENDED_SETUPS.md) has every single-chip launch.

Inkling 2 Mini fits a 16 GB card with the mixed-quant [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) GGUF: `--profile none --target-device hip:0 --max-ctx 65536`. Measured on an RX 9070 XT (`gfx1201`, 16 GB) at `45661f8b` with ROCm 10.2, Release build with `-DGGML_HIP_GRAPHS=ON`, greedy, no drafter (`--no-draft`), 64 output tokens. "Graphs off" is the same build run with `GGML_CUDA_DISABLE_GRAPHS=1`.

| Prompt | HIP graphs | Prefill, first long prompt | Prefill, later long prompts | Decode |
|---|---|---|---|---|
| 16,384 tokens | on | 2,620 tok/s | 3,056 tok/s | 80.9 tok/s |
| 16,384 tokens | off | 2,621 tok/s | 3,044 tok/s | 75.2 tok/s |
| 32,768 tokens | on | 2,546 tok/s | 2,870 tok/s | 76.1 tok/s |
| 32,768 tokens | off | 2,540 tok/s | 2,610 tok/s¹ | 71.1 tok/s |

The first long prompt in a process saves a prefix snapshot, so it prefills in chunks; later ones use the faster wavefront prefill.

Each row is one fresh server process with five requests, each prompt exactly the stated length: "first" is request 1, "later" the mean of requests 2–5, decode the mean of all five. [`scripts/bench_inkling2_mini.py`](scripts/bench_inkling2_mini.py) runs one row:

```bash
python3 scripts/bench_inkling2_mini.py --server server/build-hip/luce_server \
  --model Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --prompt-tokens 16384 --graphs on
```

¹ Requests 2 and 3 prefilled at 2,873 and 2,869 tok/s, requests 4 and 5 at 2,359 and 2,339 tok/s, on the same prefill path; the cause was not found.

With an RX 7900 XT or XTX next to the iGPU, add `gfx1100` to the build and set the devices yourself (`--target-device hip:0 --expert-device hip:1`). An NVIDIA card can split a model's layers with the iGPU through the [mixed CUDA and HIP build](server/docs/MIXED_BACKEND.md).

### Docker

Build the image locally, then put the model in `server/models/` and its drafter in `server/models/draft/`. `luce_server` flags like `--profile` go after the image name.

```bash
# AMD, both chips
LUCE_HIP_ARCHES="gfx1201;gfx1151" docker buildx bake rocm-local --load
docker run --rm --device /dev/kfd --device /dev/dri \
  --group-add video --group-add render --security-opt seccomp=unconfined \
  -p 8000:8080 -v "$PWD/server/models:/opt/lucebox-hub/server/models" \
  lucebox-hub:rocm

# NVIDIA (`make build LUCE_CUDA_ARCHES=120` builds for one architecture, much faster)
make build
docker run --rm --gpus all -p 8000:8080 \
  -v "$PWD/server/models:/opt/lucebox-hub/server/models" \
  lucebox-hub:cuda12
```

For compose, see the header of [`server/scripts/entrypoint.sh`](server/scripts/entrypoint.sh).

## Long prompts

PFlash reads a long prompt with a small model first and gives the main model only the parts that matter for the question. KVFlash keeps part of the KV cache on the GPU and the rest in system memory, so decode speed holds as the context grows.

```bash
hf download unsloth/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-BF16.gguf --local-dir models/pflash
hf download Lucebox/pflash seg-scoring-head.gguf segment-probe.gguf request-probe.gguf seg-reranker.gguf \
  --local-dir models/pflash

# PFlash: add to any launch above (segment-probe, request-probe, seg-reranker auto-discover beside head)
PFLASH_SCORING_HEAD_GGUF=models/pflash/seg-scoring-head.gguf \
./server/build-hip/luce_server <model and flags as above> \
  --prefill-drafter models/pflash/Qwen3.5-0.8B-BF16.gguf

# KVFlash: sizes itself from free GPU memory
./server/build-hip/luce_server <model and flags as above> \
  --prefill-drafter models/pflash/Qwen3.5-0.8B-BF16.gguf --kvflash auto
```

With both chips, `--prefill-drafter-device hip:1` runs the small model on the iGPU. PFlash needs all four files; it starts at 8K tokens and `--pflash off` turns it off. Every setting is in the [PFlash reference](server/docs/PFLASH_CONFIGURATION.md).

## Coding agents

The server speaks the OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) APIs, so coding agents connect directly to `http://127.0.0.1:8080`. See the [API reference](server/docs/API.md).

## Documentation

| Topic | Guide |
|---|---|
| Model and hardware profiles | [Recommended setups](server/docs/RECOMMENDED_SETUPS.md) |
| DeepSeek V4.1 Flash | [DeepSeek V4.1 guide](server/docs/DS41.md) |
| DeepSeek V4 Flash | [DeepSeek V4 guide](server/docs/DS4.md) |
| Qwen 3.8 Flash-Next | [Flash-Next guide](server/docs/QWEN4EXP.md) |
| Long prompts | [PFlash reference](server/docs/PFLASH_CONFIGURATION.md), [prefix cache](server/docs/PREFIX_CACHE.md) |
| Images | [Image input](docs/image-input.md), [MOSS-Image](optimizations/image_gen/README.md) |
| APIs | [API reference](server/docs/API.md) |
| Flags and environment | [Server parameters](server/README.md#server-parameter-reference), [environment](server/docs/ENVIRONMENT.md) |
| CUDA, HIP and two-chip placement | [Mixed-backend guide](server/docs/MIXED_BACKEND.md) |
| How the server is built | [Architecture](server/docs/ARCHITECTURE.md), [engine components](server/docs/ENGINE_COMPONENTS.md) |

[`optimizations/`](optimizations/) holds the research the engine grew out of: the [Megakernel](optimizations/megakernel/), [Spark](optimizations/spark/), and the first [PFlash](optimizations/pflash/) and [KVFlash](optimizations/kvflash/) experiments.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), and open an [issue](https://github.com/dartsoer-netizen/LuciRust/issues) for bugs and proposals.

## Credits

LuciRust is a fork of [Luce-Org/lucebox](https://github.com/Luce-Org/lucebox), licensed under Apache-2.0. To cite the upstream engine:

```bibtex
@software{lucebox_2026,
  title  = {Lucebox: Speculative inference for heterogeneous consumer hardware},
  author = {Lucebox},
  url    = {https://github.com/Luce-Org/lucebox},
  year   = {2026}
}
```
