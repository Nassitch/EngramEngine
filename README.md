<h1 align="center">Engram Engine</h1>

<p align="center">
A custom C++20 &amp; CUDA LLM inference engine for consumer NVIDIA GPUs, built on <a href="https://github.com/sfumato-ai/seppia">Seppia</a>.
</p>

**Engram Engine** runs large MoE language models on a single home GPU. It is one executable, with no Python and no PyTorch, and its main target is the RTX 3090 (24 GB).

- **API server:** compatible with OpenAI and Anthropic clients, with a built-in chat UI.
- **Fast decoding:** speculative decoding (MTP, DFlash2, DSpark) and CUDA Graphs.
- **Long context:** KV cache quantized down to 2 bits, with overflow to RAM and NVMe.
- **Smaller GPUs:** MoE experts that do not fit in VRAM are kept in system RAM.

> The project is in beta.

## Built With

Engram Engine is a custom engine, built and tuned for this machine:

| Component | Model |
|---|---|
| **CPU** | Intel Xeon E5-2695 v4 (18 cores / 36 threads) |
| **RAM** | 32 GB DDR4 ECC |
| **GPU** | NVIDIA GeForce RTX 3090 (24 GB) |
| **SSD** | 500 GB NVMe, PCIe 3.0 |
| **OS** | Ubuntu Server 26.04 |

An RTX 30 series card or newer is required.

## Performance

Qwen4-35B-A3B (`UD-IQ4_XS`) on one **RTX 3090**, in tokens per second:

| Mode | Overall | Math | Code | Agent | 16K prefill |
|---|---:|---:|---:|---:|---:|
| **DFlash2 + Suffix** | **455.5** | **659.8** | **790.5** | **350.2** | **9,395** |
| MTP | 361.9 | 418.5 | 635.0 | 317.0 | 8,984 |
| No drafter | 207.1 | 209.1 | 209.5 | 198.4 | 9,132 |

What the measurements show for each component:

| Component | Effect |
|---|---|
| **GPU memory** | With the same RTX 3090 limited to 16 GB, the engine reaches 470.9 tok/s; limited to 12 GB, 280.9 tok/s. Both use the compact `seal2` KV cache, so they are not directly comparable with the table above. |
| **RAM** | Holds the experts that do not fit in VRAM, about 16 GB. 32 GB or more is recommended on Linux, 48 to 64 GB on Windows. |

*These figures were measured by the Seppia team with Seppia `v0.8.0` or earlier, on their own RTX 3090. They have not yet been repeated on the machine above. Raw data for the first table: [`benchmark/metrics.json`](benchmark/metrics.json).*

## Models

| Family | Reference model |
|---|---|
| **Qwen4** | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| **Qwen3.5 / 3.6** | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) |
| **NemoChonk** | [NemoChonk-Nano-95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| **Inkling-2** | [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| **DeepSeek / Muse** | DeepSeek V4.1, Muse Glimmer 1.5 |

GGUF and Safetensors files are supported; the exact formats depend on the model family.

## Quickstart

Build the executable with Docker. Only the NVIDIA driver is needed to run it:

```bash
docker build -f deploy/docker/Dockerfile.sm86 --target binary -o dist .
./dist/engram doctor
```

Download a model and start the server:

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-IQ4_XS*" --local-dir ./UD-IQ4_XS
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./DFlash2

./dist/engram serve ./UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter hybrid --drafter-path ./DFlash2 --quant kv=int8 --embed-host --port 8003
```

Then open `http://127.0.0.1:8003`. On a card with less than 24 GB, use `--quant kv=seal2` and a smaller context such as `--ctx 131072`; the experts that do not fit in VRAM move to RAM automatically.

To build without Docker (CMake 3.28+, Ninja, CUDA Toolkit 12.4+):

```bash
cmake --preset sm86 && cmake --build --preset sm86 -j
```

More: [CLI reference](docs/CLI.md) · [Design](DESIGN.md) · [Development](docs/DEVELOPMENT.md) · [Contributing](CONTRIBUTING.md)

## Thanks to Seppia

Engram Engine is a modified version of [**Seppia**](https://github.com/sfumato-ai/seppia), created by **Sfumato AI** (ScrapeGraphAI Inc.). The core of the engine is their work: **a huge thank you to the whole team and its contributors.**

Engram Engine adds the `rtr` expert format for NemoChonk, new kernels for `IQ` GGUF experts, and a self-contained RTX 30 series build. It is an independent project, not affiliated with or endorsed by Sfumato AI.

## License

[Business Source License 1.1](LICENSE), the same as Seppia. Free for personal and research use, and for commercial use under $1M total finances, except for offering a competing hosted inference service. See [LICENSE](LICENSE) for the exact terms, [NOTICE](NOTICE) for copyrights and [ENTERPRISE.md](ENTERPRISE.md) for commercial licenses.
