# Engram Engine · Module Map, File Names & Namespaces (Blueprint v4)

Engram Engine builds explicit `STATIC` targets for core, edit, lora, nn, models, and most kernel libraries (with `engram_library()` used only on flat non-model utility folders; `*_120a.cu` is filtered out of `engram_kernels_moe` into a dedicated `CUDA_ARCHITECTURES 120a-real` / `CUDA_SEPARABLE_COMPILATION OFF` object library when CUDA Toolkit >= 12.8 and `sm_120a` is enabled; `ENGRAM_HAS_SM120A=1` is exported `PUBLIC` on `engram_core_cuda` so both `engram_gpu_cuda` and `engram_kernels_moe` agree). Every `.h` file is 100% NVCC-free; `__device__`/PTX templates live strictly in `.cuh` (included only by `.cu`). Pure-host CUDA API wrappers compile as `.cpp` against `CUDA::cudart` (zero `nvcc` overhead). Calls go strictly downward — zero cycles.

---

## 1. Static-Library Dependency DAG

All CPU libraries link `engram_core_host` (`perf.h` has zero `include/engram/` deps; `convert.h`/`gguf.h` share header-only `weights::Storage`). `engram_kernels_blas` (`CUDA::cublasLt`) is linked by `engram_lora`, `engram_nn`, and transitively by `engram_models_common` / `engram_model_inkling2` / `engram_model_qwen4` (never by `attn`, `dense`, `moe`, `gdn`, `control`, or `head`). All `*_cuda` and `engram_kernels_*` targets link `engram_core_cuda`.

```text
engram (single CLI binary: src/cli)
  ├── engram_serve (src/serve + generated web_ui.h)         [CUDA-free]
  │     ├── engram_engine_host (src/engine: fake, options, scheduler, session) [CUDA-free]
  │     │     ├── engram_gpu_host (src/gpu/profile.cpp)     [CUDA-free]
  │     │     ├── engram_tier_host (src/tier: disk, slab)   [CUDA-free]
  │     │     ├── engram_models_registry_host               [CUDA-free: registry.cpp — acyclic registry above family hosts]
  │     │     │     ├── engram_model_inkling2_host          [CUDA-free: load_host, names, probe, prompt]
  │     │     │     │     ├── engram_models_common_host     [CUDA-free: dflash2/config, exl3_host, expert_tier_policy, host_table, logprob_math, nvfp4_reorder, qcache, spec/{policy,suffix}, spill/{host,avx2,avx512}]
  │     │     │     │     │     └── engram_edit_host (src/edit/parse.cpp) [CUDA-free]
  │     │     │     │     └── engram_lora_host (src/lora: keys, stack, stack_parse) [CUDA-free]
  │     │     │     ├── engram_model_qwen35_host            [CUDA-free: probe, prompt]
  │     │     │     ├── engram_model_qwen4_host             [CUDA-free: ple, probe, prompt]
  │     │     │     ├── engram_model_deepseek_host          [CUDA-free: engram_host, names, probe, prompt]
  │     │     │     └── engram_model_nemochonk_host         [CUDA-free: load_host, names, probe, prompt]
  │     │     ├── engram_models_common_host                 [CUDA-free: model-agnostic common host runtime]
  │     │     └── engram_weights (src/weights)              [CUDA-free]
  │     ├── engram_text (src/text)                          [CUDA-free]
  │     └── engram_image (src/image)                        [CUDA-free]
  ├── engram_text
  ├── engram_image
  └── engram_engine_cuda (src/engine: live, validate)       [CUDA .cpp]
        ├── engram_engine_host
        ├── engram_edit (src/edit/upload.cpp)               [CUDA .cpp]
        ├── engram_tier_cuda (src/tier: host_ram, make)     [CUDA .cpp: hugepage DMA + event fence]
        ├── engram_gpu_cuda (src/gpu: device, cluster_probe) [CUDA: gpu::read() Facts; inherits ENGRAM_HAS_SM120A]
        ├── engram_models_common (src/models/common)        [explicit target: dflash2, hybrid, logprob_capture, spec, spill, vision, header-only GraphCache]
        ├── engram_model_inkling2 (src/models/inkling2)     [explicit target: Inkling-2-Mini + vision/draft kernels]
        ├── engram_model_qwen35 (src/models/qwen35)         [explicit target: Qwen3.5 + MTP]
        ├── engram_model_qwen4 (src/models/qwen4)           [explicit target: Qwen4-35B-A3B + MTP + PLE]
        ├── engram_model_deepseek (src/models/deepseek)     [explicit target: DeepSeek + DSpark + Engram + vision kernels]
        └── engram_model_nemochonk (src/models/nemochonk)   [explicit target: Nemochonk + MTP + GDP + vision kernels]
              ├── engram_model_{inkling2,qwen35,qwen4,deepseek,nemochonk}_host
              ├── engram_models_registry_host
              ├── engram_models_common
              ├── engram_lora (src/lora/fold.cu)            [explicit target: GPU LoRA/DoRA/Kron/LoHa fold]
              ├── engram_nn (src/nn)                        [explicit target: ctx, tensor, norm, linear, mlp, embedding, attn, moe, head]
              └── engram_kernels_{attn,blas,control,dense,gdn,head,moe,norm,rope}
                    ├── engram_kernels_common               [STATIC: src/kernels/common/l2.cu + .cuh headers]
                    └── engram_core_cuda                    [CUDA .cpp: arena, graph, heap, memory, uploader]
                          └── engram_core_host              [CUDA-free leaf: zero include/engram/ deps]
```

**CPU-only build (`ENGRAM_ENABLE_CUDA=OFF`, preset `cpu-tests`):** builds every CUDA-free library (`engram_core_host`, `engram_edit_host`, `engram_weights`, `engram_gpu_host`, `engram_tier_host`, `engram_lora_host`, `engram_models_common_host`, `engram_model_{inkling2,qwen35,qwen4,deepseek,nemochonk}_host`, `engram_models_registry_host`, `engram_text`, `engram_image`, `engram_engine_host`, `engram_serve`) and all pure-CPU `tests/cpu/<domain>/*.cpp` + `tests/fuzz/fuzz_corpus_replay.cpp` targets with zero `#ifdef ENGRAM_ENABLE_CUDA` hacks and zero CUDA headers. Each test links ONLY the library it tests.

---

## 2. Public Headers (`include/engram/`, 100% NVCC-Free, 1:1 Namespace Bijection)

### Kernel-Safe POD Headers (Zero `<filesystem>`, `<string>`, `<vector>`, `<memory>`)
| File | Namespace | Key Types & Verbs |
|---|---|---|
| `include/engram/types.h` | `engram` | `Stream`, `BasicDeviceSpan<Ptr>` (default `rows = 0`), `DeviceSpan`, `ConstDeviceSpan`, `lookup_name()`, `lookup_value()` |
| `include/engram/model_config.h` | `engram` | `RopeKind`, trivially copyable `ModelConfig` (runtime geometry + `inkling2_mini()` preset) |
| `include/engram/kv.h` | `engram::kv` | `Format`, `Spec`, `CacheView` (plain C arrays, 16B-aligned base pointers), `spec()`, `is_low_bit()`, `blocks()`, `k_bytes()`, `v_bytes()`, `aux_bytes()`, `visit_bytes()`, `total_bytes()`, `name_of()`, `parse()` |
| `include/engram/weights.h` | `engram::weights` | `Container`, `Storage`, `DenseFormat`, `ExpertFormat`, `GateUpLayout`, `Dense` (`group_elems = 0`), `Expert`, `storage_bytes(type, row_elems, rows)`, `name_of()`, `parse_dense()`, `parse_expert()` |
| `include/engram/gpu_facts.h` | `engram::gpu` | `Facts` (`std::array<char, 128> name`, exact `cc == 120` `has_block_scaled_mma`, multi-CTA `has_clusters`, CUDA 12.8 `has_graph_conditionals`), `AttnPath`, `DenseM1Path`, `MoeDownPath`, `MoeMmaPath`, `PrefillGemmPath`, `SlidingPrefillPath`, `GatesRouterPath` (default `non_coop`), `L2HintMode`, `PdlMode`, `Paths` |
| `include/engram/edit_visit.h` | `engram::edit` | `AblationKind`, `Visit` (`<= 40 B`, `ablation_params` `[weight, offset, floor, detector_threshold]`) |

### Host-Only Seam Headers
| File | Namespace | Key Types & Verbs |
|---|---|---|
| `include/engram/weights_policy.h` | `engram::weights` | `LayerOverrides` (`dense`, `wproj`, `wo`), `Policy` (`wproj[24]`, `wo[24]`, `w13_expert[24]`, `w2_expert[24]`), `parse_overrides()`, `resolve()`, `summarize()`, `hash()` |
| `include/engram/gpu.h` | `engram::gpu` | `Support`, `Preset`, `CtxMode`, `CtxLimit`, `PathOverrides`, `Precision`, `Overrides`, `Profile`, `read()`, `is_supported()`, `pick()`, `describe()`, `fit_ctx()`, `name_of()`, `parse()` |
| `include/engram/edit.h` | `engram::edit` | `Kind`, `name_of()`, `Settings`, move-clearing `Plan` (`hash`, `attn[48]`, `mlp[48]`), `load()` |
| `include/engram/draft.h` | `engram::draft` | `Kind`, `Mode`, `Settings`, `Proposal` (`max_tokens`, `host_count`, `logits_stride_elems` % 4 == 0, fixed-address lifetime), `SharedWeights`, `Drafter` (`proposal_buffers()`, `fingerprint_hash()`, `advance()`, `finish_round()`), `name_of()`, `parse()`, `make()` |
| `include/engram/tier.h` | `engram::tier` | `Kind`, `Location`, `HostMode`, `Fingerprint` (serialized field-by-field), `Entry`, `Meta`, `PrefixMatch`, `Usage`, `Stats`, `Settings`, `Store` (D2H/H2D `cuda::Event` + `cudaStreamWaitEvent` + `restore_bytes` sync + full-entry strict-prefix), `make()` |
| `include/engram/engine.h` | `engram` | `CancelToken`, `TokenConstraint`, `Sampling`, `PromptImage`, `Prompt`, `ReuseMode`, `FinishReason`, `TokenLogprob`, `WarmStats`, `GenerateStats`, `LiveStats`, `PleIoPreference`, `Options`, `Engine`, `open_engine()` |

---

## 3. Source Tree (`src/`, Explicit Targets, Zero Stutter)

### `src/core/` (host targets) — `engram_core_host` (100% CUDA-free leaf, zero `include/engram/` deps in `perf.h`)
| File | Namespace | One-Line Job |
|---|---|---|
| `check.h` | `engram` | `ENGRAM_UNREACHABLE()`, `ENGRAM_CHECK()` host boundary invariant macros |
| `convert.h` | `engram` | Exact `bf16_to_f32`, `f32_to_bf16`, `f16_to_f32`, `f32_to_f16` (uses unified `weights::Storage` — no duplicate `DType`) |
| `math.h` | `engram::math` | `align_up()`, `ceil_div()`, `splitmix64()` |
| `parse.h` | `engram::parse` | `fail()`, `ascii_lower()`, `named()`, `name_of()`, `bytes()` |
| `string_map.h` | `engram` | Transparent heterogeneous `StringHash` and `StringMap<V>` for zero-alloc `string_view` lookups |
| `bump.h` | `engram` | Dual-pass `Bump::measure()` / `over()` / `fork()` / `take_max()` |
| `layout.h`, `layout.cpp` | `engram::layout` | `Slot`, `Placement`, `pack_slots()` greedy largest-first lifetime interval packer |
| `log.h`, `log.cpp` | `engram::log` | Atomic single-`fwrite` structured `<word> key=value` stderr logger + `spdlog` init |
| `perf.h`, `perf.cpp` | `engram::perf` | Zero-seam `[engram:perf]` telemetry `Gate`/`Summary`/`State` (incl. `moe_mma` guard) + header-only NVTX3 `Range` |
| `os.h`, `os/direct_io_internal.h`, `os/{direct_io,fs,mapped,mem,proc,term}.cpp` | `engram::os`, `engram::env` | `MappedFile` (RAII `mmap` + direct/cached I/O), `DirectWriter` (`io_uring`/Win32 Overlapped), `AsyncPrefaulter`, `open_file_write`/`sync_file`/`atomic_replace`, cgroup v1/v2 `HostMemInfo`, `env::{str,integer,integer_or,floating,floating_or,flag}` |
| `safetensors.h`, `safetensors.cpp` | `engram::safetensors` | Zero-copy mmap `File` + sharded `Bundle` (`index.json`) with transparent `string_view` lookup |
| `gguf.h`, `gguf.cpp` | `engram::gguf` | Model-agnostic GGUF v3 zero-copy mmap `File` (13 KV types, alignment default 32, row-checked offsets, `ggml_type` 40 -> `nvfp4_ggml`) |
| `checkpoint.h`, `checkpoint.cpp` | `engram::checkpoint` | Unified `Bundle` over Safetensors or GGUF exposing `find()`, `require()`, `read_bytes()`, `read_f32()` |

### `src/core/` (CUDA targets) — `engram_core_cuda` (100% `.cpp`, zero `nvcc`, single `engram::cuda` namespace)
| File | Namespace | One-Line Job |
|---|---|---|
| `cuda_check.h` | `engram::cuda` | `CUDA_CHECK()`, `check()`, semantic cold-path `Stream` drains `sync_download()`, `sync_setup()`, `drain_teardown()` |
| `stream.h` | `engram::cuda` | RAII `OwnedStream` and `Event` (`cudaEventDisableTiming`) + `Event` drains `sync_download()`, `sync_stage()`, `sync_setup()`, `sync_diagnostic()`, `drain_teardown()` |
| `heap.h`, `heap.cpp` | `engram::cuda` | CUDA VMM `Heap` querying `cuMemGetAllocationGranularity(MINIMUM)` + VA pre-reservation |
| `arena.h`, `arena.cpp` | `engram::cuda` | Single-allocation `Arena` consuming `layout::pack_slots()` |
| `memory.h`, `memory.cpp` | `engram::cuda` | RAII `DeviceBuffer`, `PinnedHost`, `MappedHost`, budget-checked `try_pin()` / `try_map()` (stream-ordered async ops only) |
| `graph.h`, `graph.cpp` | `engram::cuda` | RAII `Graph` + CUDA 12.8 conditional `SWITCH` node handles (`capture()`, `launch(stream)`, move-only) |
| `uploader.h`, `uploader.cpp` | `engram::cuda` | Batched `Uploader` (2×64 MiB pinned bounce buffers + 4-thread `pread` pool for Safetensors & GGUF) |

### Seam & Adaptation Modules (`weights/`, `gpu/`, `tier/`, `lora/`, `edit/`)
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/weights/{policy.cpp,repack_moe.{h,cpp}}` | `engram_weights` [CPU] | `engram::weights` | `parse_overrides()`, `resolve()`, `summarize()`, `hash()`, plus host in-place/batched `16x256` `s8tc` MoE super-tile repacking (`repack_moe_s8tc_host_*`) |
| `src/gpu/profile.cpp` | `engram_gpu_host` [CPU] | `engram::gpu` | Pure CPU `is_supported()`, `pick()`, `describe()`, `fit_ctx()` |
| `src/gpu/{device.cpp,cluster_probe.cu}` | `engram_gpu_cuda` [CUDA] | `engram::gpu` | `gpu::read()` querying all `Facts` once at startup (exact `cc == 120` `ENGRAM_HAS_SM120A`, cluster size `>= 2`, CUDA 12.8 `SWITCH`) |
| `src/tier/{budget.h,prefix.h,slab.{h,cpp},disk.{h,cpp}}` | `engram_tier_host` [CPU] | `engram::tier` | Auto host-RAM budget calculator (`budget.h`), `Slab` first-fit gap allocator, LRU eviction, prefix matching, and NVMe disk KV parking tier |
| `src/tier/{host_ram.cpp,make.cpp}` | `engram_tier_cuda` [CUDA `.cpp`] | `engram::tier` | `HostRam` (2 MiB hugepage pinned slab + per-entry `cuda::Event` fence + optional `spill_tier`) & `tier::make()` |
| `src/lora/{lora.h,stack_types.h,keys.cpp,stack.cpp,stack_parse.cpp}` | `engram_lora_host` [CPU] | `engram::lora` | Model-agnostic LoRA/DoRA/Kronecker/LoHa adapter key parsing & multi-adapter stacking |
| `src/lora/{fold.cu,lora_internal.cuh}` | `engram_lora` [CUDA] | `engram::lora` | GPU weight folding for dense and MoE LoRA adapters |
| `src/edit/{edit.h,parse.cpp}` | `engram_edit_host` [CPU] | `engram::edit` | Activation ablation & steering Safetensors parser (`ParsedPlan`) |
| `src/edit/upload.cpp` | `engram_edit` [CUDA `.cpp`] | `engram::edit` | Packs parsed ablation/steering vectors into a single 16B-aligned `cuda::DeviceBuffer` |

### `src/kernels/` — Pure Compute Primitives (Zero Alloc, Zero Sync, Zero Mutable `__device__` Mailboxes)
Every kernel header exposes a `Workspace` struct + CPU-callable `WorkspaceBytes { scratch_bytes, counter_bytes } workspace_bytes(const gpu::Facts&, const gpu::Paths&, ...)` so transient scratch packs with phase lifetimes while persistent zero-initialized atomic CTA counters get non-aliasing `[0, inf)` lifetime in `layout::pack_slots()`.
| Subfolder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `common/{l2.cu,l2.h,arch.cuh,attr_cache.h,convert.cuh,dispatch.cuh,exl3_device.cuh,expert_types.h,fp8x.cuh,l2.cuh,mma.cuh,pdl.cuh,quant_blocks.cuh,s8tc_moe_layout.h,topk.cuh,tree_spec.h}` | `engram_kernels_common` [`STATIC`] | `engram::kernels` | L2 cache helpers (`l2.cu`), unified PDL (`pdl_wait_fenced`), MMA (`m16n8k16`/`ldmatrix`/`movmatrix`), BF16/INT8 converts, per-arch FP8, `16x256` `s8tc` MoE super-tile layout (`s8tc_moe_layout.h`), EXL3 & GGUF K-quant block decoders |
| `blas/{blas.h,blas.cpp}` | `engram_kernels_blas` [CUDA `.cpp`] | `engram::kernels::blas` | ONE cached cuBLASLt `Plan` cache + `gemm()` + `check()` (`CUDA::cublasLt` linked here only) |
| `attn/{attn.h,gqa_qsa.h,common.cuh,kv_codec.cuh,seal_codec.cuh,gqa_common.cuh,decode_*.cu,prefill*.cu,gqa_*.cu,qsa_indexer.cu,seal_pack.cu,dispatch.cpp}` | `engram_kernels_attn` | `engram::kernels::attn` | Seam 2: BF16/FP8, low-bit (`int8`/`k8v4`/`int4`/`fp4`/`tq4`/`tq3`), SealKV (`seal4`/`seal42`/`seal3`/`seal2`), and Qwen4 GQA + QSA sparse attention |
| `dense/{dense.h,small_gemm.h,weight_tile.cuh,gate_common.cuh,reduce.cuh,gemv.cu,dequant.cu,exl3_dense.cu,mix.cu,gates.cu,router.cu,rows.cu,s8tc.cu,s8tc_tiles.cuh,small_gemm.cu}` | `engram_kernels_dense` | `engram::kernels::dense` | Seam 5: `WeightTile<Fmt>` decode GEMV/proj/head, EXL3 dense, `s8tc` INT8 TC GEMM, `dequant_rows()`, `mix` (fused ablation+steer), `gates`, `router`, `embed`, prefill row ops |
| `moe/{moe.h,cache.h,moe_device.cuh,up.cu,down.cu,exl3_moe.cu,lora.cu,repack.cu,route.cu,s8tc.cu,wgemm.cu,cache.cu}` (+ optional `{up,down}_120a.cu`) | `engram_kernels_moe` | `engram::kernels::moe` | Seam 5: decode `up`/`down` (`fp8_block` native HF block-128 FP8, NVFP4, MXFP8, K-quants, IQ4_XS), zero-VRAM `16x256` coalesced `s8tc` super-tiles (`repack.cu`, `s8tc.cu`), EXL3 MoE, fused MoE LoRA, prefill `route`, grouped `wgemm`, and on-device GPU per-expert LRU slot cache (`cache.cu`) |
| `gdn/{gdn.h,gdn_device.cuh,conv1d.cu,norm_gated.cu,prefill.cu,recurrent.cu}` | `engram_kernels_gdn` | `engram::kernels::gdn` | Gated DeltaNet recurrent/prefill, causal conv1d, and sigmoid-gated RMSNorm for Qwen4 |
| `control/{control.h,ops.cu}` | `engram_kernels_control` | `engram::kernels::control` | Pipelined width-1 chain advance/undo, verify rollback, CUDA conditional switch ops |
| `head/{head.h,head_device.cuh,pruned_unembed.h,topk_lm_head.h,select.cu,radix.cu,bitmask.cu,penalties.cu,pruned_unembed.cu,topk_lm_head.cu}` | `engram_kernels_head` | `engram::kernels::head` | Vectorized `argmax`, exact Tensor Core pruned unembed across all 21 `(DenseFormat, DenseLayout)` pairs (`13` `row_major` + `8` `s8tc_16x32`), fused Q6_K/dense top-k LM head (`q6k_lm_head_topk`, `topk_candidates`, `topk_merge`), GPU grammar bitmask, penalties, top-k/top-p radix sampling, Gumbel-max |
| `norm/{norm.h,norm.cu}` | `engram_kernels_norm` | `engram::kernels::norm` | RMSNorm, LayerNorm, GELU, SiLU, SwiGLU, residual/bias ops |
| `rope/{rope.h,rope.cu}` | `engram_kernels_rope` | `engram::kernels::rope` | Zero-spill NeoX + YaRN rotary embeddings with Cody-Waite `2*pi` reduction |

### `src/nn/` & `src/models/` — Reusable Primitives & Multi-Model Runtimes (Explicit Targets, Zero `GLOB`)
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/nn/{ctx.h,tensor.h,nn_internal.h}`, `{norm,linear,mlp,embedding,attn,moe,head}.{h,cpp}` | `engram_nn` | `engram::nn` | Trivially copyable, non-polymorphic primitives + `nn::Ctx::measure()` / `over()` / RAII `c.scope()` scratch bump allocator |
| `src/models/common/{registry,exl3_host,exl3_load,expert_tier,expert_tier_policy,host_table,logprob_capture,logprob_math,nvfp4_reorder,qcache,sampler}.{h,cpp}`, `{batch,dflash2,dflash2_config,footprint,graph,head_policy,hybrid,model,probe,pruned_head,spill_moe,stage,vision,weight_layout}.h`, `dflash2/{internal,kernels}.h`, `dflash2/{config,load,forward,graph,slots}.cpp`, `dflash2/kernels/{device.cuh,attn.cu,gemv.cu,q4_topk.cu,select.cu}`, `hybrid/kernels/{device.cuh,ops.cu}`, `spec/{policy.{h,cpp},round.h,suffix.{h,cpp},suffix_hybrid.h,window.h,draft_io.h,suffix_drafter.{h,cpp},make.cpp}`, `spill/{host.{h,cpp},avx2.cpp,avx512.cpp,forward.cpp}`, `vision/{host.cpp,vit_merger.{h,cpp},kernels.h,kernels/{device.cuh,vit_merger.cu}}` | `engram_models_common_host`, `engram_models_registry_host`, `engram_models_common` | `engram::models`, `engram::qcache`, `engram::draft`, `engram::dflash2`, `engram::models::hybrid_ops`, `engram::models::vision_host`, `engram::models::vision`, `engram::models::vision_kernels`, `engram::kernels::vision_common` | Model-agnostic `ModelRuntime` interface, acyclic `config.json` + GGUF auto-detection registry (`engram_models_registry_host`), header-only `GraphCache`/`PrunedHead`/footprint/probe/weight layout seams, DFlash2 block-diffusion drafter (`dflash2/`), hybrid GDN/QSA ops (`hybrid/`), speculative policy/round/suffix/window (`spec/`), CPU/GPU MoE expert spill runtime (`spill/`), and shared ViT-merger vision encoder & kernels (`vision/`) |
| `src/models/inkling2/{arch.h,internal.h,dspark.h}`, `{names,probe,prompt,load,load_host,state,vision,inkling2}.{h,cpp}`, `{batch,forward,spec}.cpp`, `dspark/{load,forward}.cpp` + `kernels/{vision,draft}/` | `engram_model_inkling2_host`, `engram_model_inkling2` | `engram::models::inkling2`, `engram::draft` | Self-contained Inkling-2-Mini runtime (`nn::Ctx` prefill/decode/vision scratch, SealKV, CUDA 12.8 conditional switch graphs, DSpark + hybrid drafter) |
| `src/models/qwen35/{arch.h,internal.h,mtp.h}`, `{probe,prompt,qwen35}.{h,cpp}`, `{batch,forward,load,state}.cpp`, `mtp/{load,forward,slots}.cpp` | `engram_model_qwen35_host`, `engram_model_qwen35` | `engram::models::qwen35` | Self-contained Qwen3.5 runtime (GDN + GQA hybrid layers, shared ViT-merger vision, native MTP + DFlash2 drafters) |
| `src/models/qwen4/{arch.h,internal.h,mtp.h,kernels.h}`, `{ple,probe,prompt,qwen4}.{h,cpp}`, `{batch,forward,load,spec,state}.cpp`, `mtp/{load,forward,slots}.cpp`, `kernels/{hc_cluster,ops,slots}.cu` | `engram_model_qwen4_host`, `engram_model_qwen4` | `engram::models::qwen4` | Self-contained Qwen4-35B-A3B runtime (GDN + GQA/QSA hybrid layers, 0-GiB host-RAM PLE n-gram table, per-expert GPU LRU cache, native MTP + DFlash2 drafters, shared ViT-merger vision) |
| `src/models/deepseek/{arch.h,state.h,dspark.h}`, `{deepseek,engram,engram_host,forward,load,names,probe,prompt,vision}.{h,cpp}`, `state.cpp`, `dspark/{load,forward}.cpp` + `kernels/{dspark,engram,vision}.cu` | `engram_model_deepseek_host`, `engram_model_deepseek` | `engram::models::deepseek` | Self-contained DeepSeek runtime (MLA + MoE + Engram + DSpark speculative drafter + vision) |
| `src/models/nemochonk/{arch.h,internal.h,mtp.h,kernels.h}`, `{load,load_host,names,nemochonk,probe,prompt,state,vision}.{h,cpp}`, `{batch,decode,prefill,spec}.cpp`, `mtp/{load,forward,slots}.cpp`, `kernels/{gdp,gdp_wy,vision,wide_residual}.cu` | `engram_model_nemochonk_host`, `engram_model_nemochonk` | `engram::models::nemochonk` | Self-contained Nemochonk runtime (GDP + GQA hybrid layers, MoE spill, native MTP drafter, vision encoder) |

### `src/text/`, `src/image/`, `src/engine/`, `src/serve/`, `src/cli/`, `web/`
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/text/{unicode,pyjson,jinja,tokenizer,chat,grammar}.{h,cpp}`, `chat_internal.h`, `chat_stream.cpp` | `engram_text` [CPU] | `engram::text` | Transparent `string_view` BPE tokenizer (+ GGUF embedded loader), Jinja templates, O(1) incremental `StreamParser`, `pyjson`, XGrammar integration |
| `src/image/{image.h,image.cpp,resize.cpp,stb_image_impl.cpp}` | `engram_image` [CPU] | `engram::image` | PNG/JPEG/GIF/BMP/WebP decode (ARM64-safe `libwebp` config), fast RGB `memcpy`, alpha checkerboard, flat box-filter resize, content-hash token IDs |
| `src/engine/{options,scheduler,session,fake}.{h,cpp}` | `engram_engine_host` [CPU] | `engram` | Single `Options` parser (only non-CLI `getenv` site), FIFO `Scheduler` (`CancelToken` cancellation), 4-tier prefix-reuse `Session`, `FakeEngine` |
| `src/engine/{live.cpp,validate.h,validate.cpp}` | `engram_engine_cuda` [CUDA `.cpp`] | `engram` | Live GPU engine (`open_engine()`), `[engram:perf]` emit, and `validate` logits driver |
| `src/serve/{admin,chat,history,http,i18n,metrics,openai,openapi,protocol,reactor,router,telemetry,trace}.{h,cpp}`, `{anthropic,completions,responses}.cpp`, `auth.h`, `web/index.html` -> `${CMAKE_BINARY_DIR}/generated/serve/web_ui.h` | `engram_serve` [CPU] | `engram::serve` | OpenAI `/v1/chat/completions`, `/v1/completions` & `/v1/responses`, Anthropic `/v1/messages`, OpenAPI 3.1.0 `GET /openapi.json`, constant-time API key auth (`auth.h`), unified SSE/protocol layer (`protocol.{h,cpp}`), structured outputs, `logprobs`, `/health`, `/v1/models`, `GET /v1/stats`, `GET /v1/logs`, `GET /` engram chat UI |
| `src/cli/{args,banner,bench_suite,doctor,history,hud,models_preset,opencode,ppl_eval,sampling_defaults,sfumato_ui,warm}.{h,cpp}`, `commands.h`, `{main,serve,bench,ppl,validate,warmup,suffix_build}.cpp` | `engram` [CLI bin] | `engram::cli`, `engram::bench` | Unified `engram` binary (`serve \| warmup \| suffix-build \| bench \| ppl \| validate \| doctor`), `llm-serving-bench v3.3` runner, teacher-forced perplexity (`ppl`), HUD, `ArgParser` |

---

## 4. Test Layout (`tests/common/`, `tests/cpu/<domain>/<name>.cpp`, `tests/l0/`, `tests/l1/`, `tests/fuzz/`, Target-Scoped Linking)

Tiny helper-only library `engram_test_support` (assertion macros + timing + shared fixtures in `tests/common/`, no `main()` — every test TU defines `int main()`) links per test. All GPU tests (`l0` & `l1`) set `RESOURCE_LOCK gpu` and `SKIP_RETURN_CODE 77` (skip cleanly on GPU-less hosts or when `ENGRAM_MODEL_PATH` is unset); `-fno-fast-math -ffp-contract=off` is scoped strictly to L0 oracle TUs; `scripts/check_cuda_sanitizers.py` auto-discovers all `-L l0` tests via CTest for `memcheck`/`synccheck`/`racecheck`/`initcheck`.

- **`tests/common/`**: shared test fixtures and helpers (`test_support.h`, `gpu_support.h`, `plan_fixtures.h`, `gguf_writer.h`, `pack_v3_writer.h`, `tq_tables.h`, `test_chat_format.h`, `serve_fixture.h`, `{inkling2,nemochonk,qwen4}_chat_fixture.h`).
- **`tests/cpu/<domain>/` & `tests/fuzz/`** (`ctest -L cpu`): organized into 12 1-level domain subfolders matching `src/` (`core/`, `weights/`, `gpu/`, `nn/`, `models/`, `spec/`, `engine/`, `tier/`, `text/`, `image/`, `serve/`, `cli/`, plus `tests/fuzz/fuzz_corpus_replay.cpp`).
- **`tests/l0/`** (`ctest -L l0`, GPU synthetic + FP64 oracles + bit-lock hashes + `check_cuda_sanitizers.py`).
- **`tests/l1/`** (`ctest -L l1`, GPU + model weights):
  `model_contract`, `model_layer`, `model_reuse`, `model_decode_graph` (eager vs graphed bit-identity via `Options::use_cuda_graphs`), `model_prefill`, `model_drafter`, `model_vision`.

---

## 5. CLI Serving Reference (`engram serve` / `bench` / `ppl` / `validate`)

> For the complete flag, alias, profile, warmup preset, and `ENGRAM_*` environment variable reference across all 7 subcommands (`serve`, `warmup`, `suffix-build`, `bench`, `ppl`, `validate`, `doctor`), see [CLI.md](CLI.md).

```bash
# 512K context + vision tower + DSpark drafter + pinned-RAM/NVMe KV parking on 24 GB GPUs
engram serve /path/to/Inkling-2-Mini \
  --quant dense=int8,kv=k8v4,vision=int8 \
  --ctx auto --vision --spec \
  --kv-host-budget auto --kv-disk /mnt/stash4t/engram-kv --kv-disk-budget 64G
```

| Flag | Scope | Behavior |
|---|---|---|
| `--quant COMP=FMT[,...]` | All commands | Unified repeatable quantization spec (`dense={bf16,fp8,int8,int4}`, `exl3_dense={native,q8_0}`, `draft={int4,int8,bf16}`, `kv=<fmt>`, `vision={auto,bf16,fp8,int8,int4,w4a8}`). Legacy `--dense` and `--kv` flags are rejected. |
| `--ctx N\|auto` | All commands | Fixed context size or `auto` (`auto` fits up to `512K` tokens alongside `--vision` using remaining VRAM). |
| `--kv-grow on\|off` / `--no-kv-grow` | All commands | Elastic CUDA VMM KV allocation (default: `on`; env `ENGRAM_KV_GROW`). Maps `16K` tokens at boot and expands in `8K` slabs while shrinking/regrowing `moe-cache` slots with zero CUDA Graph recapture. |
| `--vision [auto\|on\|off\|PATH]` / `--no-vision` | All commands | Enable, disable, or point the ViT tower at an `mmproj-*.gguf` sidecar or Safetensors directory. |
| `--image-max-tokens N` | `serve` | Per-image cap on `40x40` vision tiles/tokens (default: `4096`); larger images downscale to fit. |
| `--max-image-tokens N` | `serve` | Total image-token cap across all images in a single request (default: `32768`). |
| `--max-images N` | `serve` | Max images accepted per request (default: `16`); extra attachments are dropped gracefully with a system note. |
| `--kv-host-budget SIZE\|auto\|off` | All commands | Pinned host-RAM KV prefix parking budget (`auto` sizes safely from available RAM). |
| `--kv-disk off\|auto\|DIR` / `--kv-disk-budget SIZE` | All commands | Optional NVMe disk spill tier behind host-RAM KV parking (`auto` uses `$ENGRAM_KV_DISK_DIR` or `~/.cache/engram/kv`). |
| `--min-park-tokens N` | All commands | Minimum prompt length eligible for KV parking (default: `256`). |
| `--structured-outputs on\|off` / `--no-structured-outputs` | `serve` | Enforce OpenAI `response_format` (`json_object` / `json_schema`) via vendored XGrammar (default: `on`; `off` returns HTTP `400`). |

---

## 6. Planned / Roadmap Specs

- **[Continuous Batched Decode (`B > 1`), 3-Tier Prompt Caching & Cloud Provider Hosting](specs/batched_decode.md):** Approved architecture spec for unified paged KV (`B = 1..32`), RadixTree 3-tier prefix cache with exact multi-tenant isolation, and zero-regression `B = 1` speculative handoff.
