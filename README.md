<h1 align="center">Engram Engine</h1>

<h3 align="center">
A bare-metal C++20 &amp; CUDA LLM inference engine for consumer NVIDIA GPUs, built on Seppia.
</h3>

<p align="center">
| <a href="#built-on-seppia"><b>Built on Seppia</b></a> | <a href="#hardware"><b>Hardware</b></a> | <a href="#models"><b>Models</b></a> | <a href="#benchmarks"><b>Benchmarks</b></a> | <a href="#server--ui"><b>Server &amp; UI</b></a> | <a href="#kv-cache-quantization--l1l2l3-tiering"><b>KV Cache</b></a> | <a href="#quickstart"><b>Quickstart</b></a> | <a href="#build"><b>Build</b></a> | <a href="docs/CLI.md"><b>CLI</b></a> | <a href="#license"><b>License</b></a> |
</p>

**Engram Engine** is a single-binary LLM inference engine: no Python, no PyTorch, no external runtime stack. It focuses on running large MoE models on 24 GiB cards, with the RTX 3090 (`sm_86`) as its main target.

> [!NOTE]
> The project is in beta. The command is `engram` and its environment variables start with `ENGRAM_`. Model packs keep the original `.seppia` format of the upstream engine, so existing files still load.

## Built on Seppia

Engram Engine is a modified version of [**Seppia**](https://github.com/sfumato-ai/seppia), the inference engine created by **Sfumato AI** (ScrapeGraphAI Inc.). The core runtime, the kernels, the server and the published benchmarks are their work.

**A huge thank you to the Seppia team and all its contributors** for building such a fast engine and sharing its source code. Engram Engine would not exist without them.

Engram Engine adds, on top of Seppia:

- an `rtr` MoE expert format for NemoChonk, with its loader, repacking code and CUDA kernels;
- additional kernels for `IQ` GGUF experts and non-gated MoE experts;
- a self-contained RTX 30-series build with CUDA linked statically ([`Dockerfile.sm86`](deploy/docker/Dockerfile.sm86)) and its [GitHub Actions workflow](.github/workflows/docker-sm86.yml).

This is an independent project, not affiliated with or endorsed by Sfumato AI.

## Hardware

Engram Engine is developed on this personal workstation:

| Component | Details |
|---|---|
| **CPU** | Intel Core i7-10700KF, 8 cores / 16 threads, 3.80 GHz |
| **RAM** | 32 GB DDR4 (4 × 8 GB Kingston and Corsair), running at 2400 MT/s |
| **GPU** | NVIDIA GeForce RTX 2060, 6 GB VRAM (`sm_75`) |
| **OS** | Windows 11 Pro with WSL2 |

The RTX 2060 is below the minimum supported architecture (`sm_86`), so this README reports no inference speed for this workstation. The figures under [Benchmarks](#benchmarks) were measured by the Seppia team on other machines.

## Models

- **Targeted model families:**
  - **Qwen4** ([`Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) — NVFP4, FP8, GGUF, Safetensors, EXL3; MTP, DFlash2, Vision)
  - **Qwen3.5 / Qwen3.6** ([`Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) — NVFP4, FP8, GGUF, Safetensors; DFlash2, Vision)
  - **Mistral 5 / NemoChonk** ([`NemoChonk-Nano-95B-A7B`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) — MXFP4, GGUF; MTP, Vision, Hybrid Spilled MoE)
  - **Inkling-2** ([`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) — NVFP4, MXFP8, EXL3, GGUF; DSpark, DFlash2)
  - **DeepSeek V4.1** and **Muse Glimmer 1.5** (families present in the source code, no figures published here)
- **Supported GPUs:** NVIDIA RTX 30 / 40 / 50 series (`sm_86` Ampere, `sm_89` Ada Lovelace, `sm_120` / `sm_120a` Blackwell, RTX PRO 6000, and `sm_121` DGX Spark). Build with `--preset sm121` for DGX Spark (or `-DCMAKE_CUDA_ARCHITECTURES=80` for A100). `sm_75` (Turing / RTX 20 / T4) is not supported.

> [!IMPORTANT]
> **Licensing (`BUSL-1.1`, licensed by Sfumato AI):** Free for personal, academic, evaluation, and commercial use under **$1M** revenue/funding. Running at **>= $1M** or offering a **hosted API**? **[Book a 15-min call](https://calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license)** · **[enterprise@scrapegraphai.com](mailto:enterprise@scrapegraphai.com)** · [ENTERPRISE.md](ENTERPRISE.md)

---

## Benchmarks

> **Source:** every figure in this section, and in the Concurrency and KV Cache sections, was measured and published by the **Seppia team** on their own machines with Seppia `v0.8.0` or earlier. They have not been re-measured with Engram Engine.

All `v0.8.0` runs use CUDA Graphs + Mega-Graph on, `0` register spills across `sm_86`/`sm_89`/`sm_120a` (`cu128` & `cu134`), `0.00 MiB` VRAM leak, `temperature=0.0`, and [`Francesco/llm-serving-bench`](https://huggingface.co/datasets/Francesco/llm-serving-bench) `v3.3` ([`benchmark/bench.py`](benchmark/bench.py), full JSONs in [`benchmark/metrics.json`](benchmark/metrics.json)). All throughput numbers are **tok/s**.

### Qwen4-35B-A3B — RTX 4090 (`sm_89`, 24 GiB, `UD-IQ4_XS`)

| Mode | KV | Ctx | All Short+Code | Math | Code (HE) | Agent | 16K Prefill | 224K Prefill | 224K Decode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Hybrid DFlash2+Suffix`** | `int8` | 262K | **579.4** | 793.3 | **1,108.4** | 443.8 | 19,342 | 17,231 | 461.6 |
| **`Hybrid DFlash2+Suffix`** | `seal2` | 512K | 564.0 | **835.0** | 904.8 | **483.3** | 18,817 | 16,025 | **470.5** |
| **Native `MTP`** | `int8` | 262K | 468.6 | 559.7 | 823.4 | 411.8 | 19,538 | 17,360 | 416.1 |
| **Plain** | `int8` | 262K | 253.7 | 256.5 | 257.1 | 240.4 | **19,723** | **17,752** | 229.2 |
| `Strata 0.1.75.1` `MTP` | `int8` | 262K | 313.6 | 331.0 | 429.1 | 285.0 | 8,850 | 8,448 | 233.4 |

### Qwen4-35B-A3B — RTX 3090 (`sm_86`, 24 GiB, 350 W, `UD-IQ4_XS`)

| Mode | KV | Ctx | All Short+Code | Math | Code (HE) | Agent | 16K Prefill | 224K Prefill | 224K Decode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Hybrid DFlash2+Suffix`** | `int8` | 262K | **455.5** | **659.8** | **790.5** | **350.2** | **9,395** | **8,080** | **386.0** |
| **`Hybrid DFlash2+Suffix`** | `seal2` | 512K | 436.0 | 639.5 | 719.8 | 347.8 | 8,904 | 7,362 | 329.4 |
| **Native `MTP`** | `int8` | 262K | 361.9 | 418.5 | 635.0 | 317.0 | 8,984 | 7,789 | 273.0 |
| **Plain** | `int8` | 262K | 207.1 | 209.1 | 209.5 | 198.4 | 9,132 | 7,879 | 189.0 |
| `Strata 0.1.76` `MTP` | `int8` | 262K | 231.0 | 239.4 | 302.8 | 221.6 | 4,985 | 4,274 | 182.3 |
| `llama.cpp b12977` Plain | `q8_0` | 262K | 101.8 | 114.7 | 88.2 | 76.1 | 3,290 | 2,716 | 36.4 |

### Qwen4-35B-A3B — RTX PRO 6000 Blackwell (`sm_120a`, 96 GiB)

| Checkpoint | Dense | KV | 8K Prefill | 32K Prefill | 64K Prefill | 131K Prefill | 131K Warm TTFT |
|---|---|---|---:|---:|---:|---:|---:|
| **`NVFP4`** | **`mxfp8`** | `fp8` | **39,116** | **38,745** | **37,946** | **36,242** | 30.4 ms |
| **`NVFP4`** | `fp8` | `fp8` | 37,934 | 37,711 | 36,771 | 35,237 | **29.9 ms** |
| Official `FP8` | **`mxfp8`** | `fp8` | 37,583 | 36,649 | 35,551 | 34,047 | 38.5 ms |
| Official `FP8` | `fp8` | `fp8` | 36,517 | 35,580 | 34,564 | 33,151 | 35.6 ms |

*`--quant dense=mxfp8` uses native `sm_120` cuBLASLt `VEC32_UE8M0` block-scaled FP8 prefill (`+3%` faster, `5.6x` lower KL vs BF16) while keeping `lm_head` in `fp8`.*

### 12 GiB & 16 GiB GPUs (On-Device Expert LRU Cache)

Pass `--vram-budget auto` (`kv=seal2`, `--ctx 131072`) to spill excess MoE experts to pinned host RAM via the in-graph GPU LRU cache ([`src/kernels/moe/cache.cu`](src/kernels/moe/cache.cu)): **16 GiB** hits **`470.9 tok/s`** (`95–98%` hit rate, `15.2 GiB` peak), **12 GiB** hits **`280.9 tok/s`** (`83–91%` hit rate, `11.2 GiB` peak) on RTX 3090 with bit-exact logits.

> **Host RAM floor:** The GPU expert LRU cache + PLE table pin ~16 GiB of host RAM (`32+ GiB` system RAM recommended on Linux, `48–64 GiB` on Windows due to stricter WDDM pin limits). On tighter hosts, cap pinned memory with `ENGRAM_HOST_PIN_LIMIT_MB` to avoid unexpected zero-copy PCIe fallback.

### Inkling-2-Mini (`NVFP4 + MXFP8`, `kv=seal2`, `dense=int8`, `ctx=262K`)

| GPU | Plain Short | `DSpark` Short | `DFlash2` Short | `DFlash2` Code | `DFlash2` Math | 4K Prefill |
|---|---:|---:|---:|---:|---:|---:|
| **RTX PRO 6000** | 283.6 | 402.4 | **472.6** | **496.6** | **597.9** | 19,906 |
| **RTX 4090** | 207.9 | 290.3 | **337.3** | **368.8** | **436.5** | 14,202 |
| **RTX 3090** | 156.2 | 223.3 | **246.0** | **265.2** | **314.7** | 6,460 |

---

## Server & UI

One command serves OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages` for Claude Code), Prometheus `/metrics`, `/admin`, and an offline built-in Chat UI with live GPU/tok/s telemetry at `http://127.0.0.1:8003`:

- **Structured Outputs (`on` by default):** Vendored [XGrammar](https://github.com/mlc-ai/xgrammar) + zero-spill GPU logit bitmask enforces `json_object` and `json_schema` without breaking `<think>` or speculative verification (`--structured-outputs off` disables).
- **Thinking Guardrails:** `--thinking-answer-reserve 512` and `--thinking-loop-guard on` prevent empty answers and reasoning loops with zero fast-path overhead until the exact budget horizon.
- **API Auth & ZDR:** `--api-key` / `--api-key-file` / `ENGRAM_API_KEY` (constant-time check on `/v1/*`, OpenAI `Bearer` & Anthropic `x-api-key`), plus `--zdr` for zero-retention serving.
- **Ops CLI:** `engram doctor [--json]`, `engram warmup --preset opencode --kv-disk auto`, and `engram suffix-build` (see [docs/CLI.md](docs/CLI.md)).

---

## Concurrency

The server runs continuous batching (`--max-batch auto|1..64`), multi-slot speculative decoding, CUDA-graphed batched decode, and prefix-cache slot sharing. Measured aggregate throughput on **1× RTX PRO 6000 Blackwell** (`DFlash2`, `kv=int8`):

| Checkpoint | `C=1` | `C=4` | `C=8` | `C=64` |
|---|---:|---:|---:|---:|
| **`Qwen4-35B-A3B NVFP4`** | **531.8 tok/s** | **1,056.8 tok/s** | **1,395.5 tok/s** | **2,911.8 tok/s** |
| **Official `FP8`** | 494.7 tok/s | — | 1,128.2 tok/s | 2,428.0 tok/s |

*Control cache isolation per tenant with `--cache-isolation {global,tenant,off}` and chunked-prefill latency budgets with `--itl-target-ms N`.*

---

## KV Cache: Quantization & L1/L2/L3 Tiering

### All KV Formats (`--quant kv=<fmt>`)

Elastic CUDA VMM (`--kv-grow`, on by default) maps only active context pages physically at boot. Qwen4's 20.5B PLE n-gram table streams from host RAM at `0.00 GiB` VRAM (`--ple-io {auto,ram,mmap,direct}`).

| Format | Bits / Val | KV @ 1M (Inkling2) | 4K Mean KL ↓ | Top-1 Match ↑ | Spec Violations | Best For |
|---|---:|---:|---:|---:|---:|---|
| `bf16` | 16.00 | 32.00 GiB | `0.000000` | `100.00%` | 0 | Exact reference |
| `fp8` | 8.00 | 16.00 GiB | `0.003400` | `94.12%` | — | Blackwell / Ada FP8-TC prefill (scaled FP8 on Qwen4) |
| `int8` | 8.13 | 16.25 GiB | `0.006289` | `97.06%` | — | RTX 3090 / 4090 high-precision default |
| `k8v4` | 6.06 | 12.13 GiB | `0.003474` | `94.12%` | — | Balanced 24 GiB mixed precision (Inkling-2-Mini only; Qwen4 uses `int8`/`fp8`/`seal*`) |
| `tq4` | 4.06 | 8.13 GiB | `0.002057` | `97.06%` | 1 | TurboQuant 4-bit |
| `tq3` | 3.06 | 6.13 GiB | `0.011500` | `97.06%` | 2 | TurboQuant 3-bit |
| `seal4` | 4.41 | 8.82 GiB | `0.001062` | `100.00%` | 0 | Lossless-grade 4-bit [SealKV](docs/sealkv.md) |
| `seal42` | 3.41 | 6.82 GiB | `0.003492` | `100.00%` | 0 | Mixed 4-bit K / 2-bit V [SealKV](docs/sealkv.md) |
| `seal3` | 3.41 | 6.82 GiB | `0.002047` | `97.06%` | 0 | High-density 1M context |
| **`seal2`** | **2.41** | **4.82 GiB** | `0.004645` | `97.06%` | **0** | Max context (`512K–1M+` on 24 GiB, `12/16 GiB` cards) |

*4K logit fidelity measured via `engram validate` against `kv=bf16` on RTX 4090 (`Inkling-2-Mini`, `dense=int8`); also supports `int4` (`4.06` b/v) and `fp4` (`4.50` b/v). Per-model support: Qwen4 (`bf16, fp8, int8, seal4, seal42, seal3, seal2`), Inkling-2-Mini (all 12). Full scaling curves in [docs/sealkv.md](docs/sealkv.md).*

### L1 / L2 / L3 Multi-Tier Prefix Caching

Engram Engine automatically tiers shared conversation and agent prefixes (both paged full-attention KV blocks and GDN recurrent checkpoints) across three layers:

| Tier | Backing Store | Flag / Budget | Behavior |
|---|---|---|---|
| **L1 — GPU VRAM** | Paged KV pool (`--kv-grow`) | Active `--ctx` | Instant prefix reuse (`~30–39 ms` warm TTFT at 131K–242K) |
| **L2 — Pinned Host RAM** | Pinned host LRU slab | `--kv-host-budget auto\|SIZE\|off` | Async DMA park/restore across sessions & multi-turn chats |
| **L3 — NVMe Disk** | Fingerprinted on-disk store | `--kv-disk auto\|DIR`, `--kv-disk-budget 16G` | Persists across restarts; pre-warm with `engram warmup --preset opencode --kv-disk auto` |

---

## Quickstart

Build the self-contained RTX 30-series binary with Docker (only the NVIDIA driver is needed to run it), or see [Build](#build):

```bash
docker build -f deploy/docker/Dockerfile.sm86 --target binary -o dist .
./dist/engram doctor
```

The commands below assume `engram` is on your `PATH`. `MODEL` resolves local paths, `$ENGRAM_MODELS/<name>` (`~/.engram/models`, `~/.cache/engram/models`), or HuggingFace cache IDs (`org/repo`, `org/repo@rev`):

```bash
# RTX 5090 / RTX PRO 6000 (NVFP4 + Hybrid DFlash2+Suffix + Scaled FP8 KV)
hf download nvidia/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./DFlash2
engram serve nvidia/Qwen4-35B-A3B-NVFP4 \
  --drafter hybrid --drafter-path ./DFlash2 --quant dense=fp8,kv=fp8 --ctx 140000 --port 8003

# RTX 3090 / RTX 4090 (24 GiB GGUF UD-IQ4_XS + Hybrid DFlash2+Suffix)
hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-IQ4_XS*" --local-dir ./UD-IQ4_XS
engram serve ./UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter hybrid --drafter-path ./DFlash2 --quant kv=int8 --embed-host --port 8003

# Inkling-2-Mini (Hybrid DSpark + SealKV 2-bit)
hf download thinkingmachines/Inkling-2-Mini
engram serve thinkingmachines/Inkling-2-Mini --drafter hybrid --quant kv=seal2,dense=int8,vision=int8 --port 8003
```

---

## Build

Requires CMake 3.28+, Ninja, C++20 compiler, and CUDA Toolkit 12.4+ (`sm_120a`: CUDA 12.8+, L2 hints: CUDA 13.4+). From the repository root:

```bash
cmake --preset sm86 && cmake --build --preset sm86 -j   # presets: sm86 (3090), sm89 (4090), sm120 (5090/PRO 6000), dev (all)
cmake --workflow --preset cpu-tests                     # zero-GPU unit & serve tests
```

Docs: [CLI Reference](docs/CLI.md) · [Design](DESIGN.md) · [Modules](docs/MODULES.md) · [Batched Decode](docs/specs/batched_decode.md) · [SealKV](docs/sealkv.md) · [Perf Engineering](docs/PERF_ENGINEERING.md) · [Coding Style](docs/CODING_STYLE.md)

<details>
<summary><strong>References &amp; Credits</strong></summary>

- **Base engine:** [Seppia](https://github.com/sfumato-ai/seppia) by Sfumato AI
- **Models & Drafters:** [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) · [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) · [tela](https://github.com/sfumato-ai/tela)
- **Kernels & Systems:** [SealKV](https://arxiv.org/abs/2612.02036) · [TurboQuant](https://arxiv.org/abs/2504.19874) · [FlashAttention-2/3](https://arxiv.org/abs/2407.08608) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [Hyper-Connections](https://arxiv.org/abs/2409.19606) · [DFlash](https://arxiv.org/abs/2602.06036) · [SuffixDecoding](https://arxiv.org/abs/2411.04975) · [CUTLASS](https://github.com/NVIDIA/cutlass) · [Marlin](https://arxiv.org/abs/2408.11743) · [XGrammar](https://github.com/mlc-ai/xgrammar) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [Strata](https://github.com/Niko1221/Strata) · [vLLM](https://github.com/vllm-project/vllm) · [SGLang](https://github.com/sgl-project/sglang)
- **Vendored C/C++:** `stb_image`, `cpp-httplib`, `nlohmann/json`, `spdlog`, `utf8proc`, `libwebp`, `XGrammar` (see [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt))

</details>

---

## License

Engram Engine is a derivative work of Seppia and stays under the same license; see [NOTICE](NOTICE) for the copyright notices and the list of changes. Licensed by **ScrapeGraphAI Inc. (Sfumato AI)** under **[BUSL-1.1](LICENSE)** (converts to Apache-2.0 after 4 years). Free for personal, academic, evaluation, and commercial use under **$1M** total finances (60-day grace period). Commercial licenses for `>= $1M` production or hosted APIs: [enterprise@scrapegraphai.com](mailto:enterprise@scrapegraphai.com) · [Book a call](https://calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CLA.md](CLA.md).
