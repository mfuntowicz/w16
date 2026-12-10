# w16 implementation plan

## 1. Objective and boundaries

w16 will combine a Rust serving/downloading layer with a Zig inference engine:

- **Rust**: OpenAI-compatible HTTP contracts, OpenAPI, SSE, request lifecycle, conversation reconstruction and chat-template rendering, CLI, Hugging Face downloads, configuration, observability, and the safe Zig handle wrapper.
- **Zig**: model/tokenizer loading, rendered-prompt tokenization and admission, tensors, operators, graph compilation, sampling, continuous batching, paged KV cache, and backend execution.
- **CUDA/ROCm shims**: small C++ translation units compiled by `nvcc`/`hipcc` when Zig itself cannot compile the vendor kernels. Their public boundary is C, not a C++ ABI.

**GGUF is the only runtime model format for now.** It provides read-only mmap-backed weights and llama.cpp-style commodity acquisition without a second loader/layout system. The primary execution target is the **text architecture of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)**. Server, tensor, graph, and inference code have no SafeTensors dependency or runtime path.

Performance is a measured acceptance criterion, not an architectural claim. vLLM and llama.cpp comparisons use the same logical weights, dtype, prompts, output lengths, hardware, and concurrency.

### Primary Qwen4 development and validation target

Pin the initial source repository revision to **`c93e56b88723044caa5fb44d752795e41f7a0cc8`** and update it only through explicit fixture/golden regeneration. The pinned config reports `Qwen4MoeForConditionalGeneration`/`qwen4_moe`, BF16 text weights, 40 hybrid linear/full-attention layers, 256 routed experts with eight experts per token plus a shared expert, PLE/ngram-related tensors, and optional vision/MTP components.

w16's target is explicitly **text-only**. It implements every GGUF tensor and execution feature required by `text_config`; vision inputs and speculative MTP execution remain rejected/deferred. Floating-point weights remain BF16; required integer tensors remain bit-exact, including the 35 I64 values in the PLE multipliers, head sizes, and offsets buffers. Normal FP32 accumulation and config-required FP32 linear-attention state are not quantization.

#### GGUF packaging and provenance

The source repository supplies reference config/tokenizer/weights but not the runtime format. A pinned offline packaging tool under `tools/qwen4_gguf/` converts the required text tensors to GGUF with BF16 floating weights and bit-exact integer buffers, and writes the tokenizer/chat template into GGUF metadata. This tool is packaging-only and is never linked into or invoked by the server/engine.

Every **project-produced Qwen4** GGUF package uses `general.architecture="qwen4moe"` plus a namespaced `w16.qwen4moe.semantics_version:u32=1` key; the HF class name is not used as a GGUF architecture identifier. Its provenance manifest contains source revision/config hash, converter version, GGUF shard hashes, tensor names, logical shapes, dtypes, source-to-GGUF layout transforms, and per-tensor value hashes. Every required source text tensor maps to exactly one GGUF tensor; optional vision/MTP tensors are explicitly excluded.

PLE integer buffers are copied bit-exactly. The 128 source embedding parts carry their numeric order and source-axis-0/destination-GGUF-axis-1 row intervals in the manifest. They are concatenated offline along source axis 0 and represented as `[head_dim, rows]` in GGUF; runtime performs no concatenation. Packaging verifies value identity for every dtype after accounting for documented layout transforms, and quantization is forbidden for the primary floating-weight BF16 artifact.

Token roles are packaged independently. Original-vocabulary artifacts use PLE reset ID `248044` (`<|endoftext|>`) and generation stop IDs `248046` (`<|im_end|>`) plus `248044` from the pinned generation config. A reduced/remapped tokenizer records its mapped role IDs explicitly. The loader always reads separate `ple_reset_token_id` and `generation_stop_token_ids` metadata fields rather than hard-coding the originals, and neither role is inferred from the other.

PLE constant provenance is a separate config-driven contract: the full real conversion preserves checkpoint I64 values exactly, while **every tiny derivative** derives multipliers, head sizes, and offsets from its complete tiny config (including n-gram base/capacity and head configuration, but excluding `split_ngram_parts`; changing only the offline split count must leave all three constant buffers identical), even when retaining the original tokenizer. Model loading rederives and compares those I64 values per artifact. Tests cover original and remapped token roles and original-tokenizer/reduced-n-gram tiny configs.

Ordinary commodity GGUF remains loadable with `structural_only` identity when its schema/operators are supported. Supplying a manifest records `manifest_supplied`, not proof; only explicit digest verification against the current source/GGUF snapshot produces `digests_verified`, which M8 requires. Normal runtime mmap loading reads only GGUF metadata/tensor info and does not repeat full-file or per-tensor hashing.

#### Tiny development derivative

“Tiny Qwen4” means a **local deterministic architectural derivative emitted directly as GGUF BF16**, not an assumed official tiny repository:

1. A reproducible tool under `tests/model/qwen4/` shares the GGUF writer/provenance code with the offline packager and emits the tiny GGUF, manifest, expected outputs, and source/generator hashes.
2. It reduces layer counts, hidden/intermediate dimensions, expert count, and ngram/PLE capacities while preserving at least one linear-attention and one full-attention block, routed top-k MoE plus shared expert, PLE/ngram tensor families, tokenizer/chat-template behavior, and every other required text tensor family. All head, divisibility, indexing, and tensor-shape invariants are checked.
3. It retains the real vocabulary/tokenizer where practical and shrinks hidden dimensions to bound embedding memory; any vocabulary reduction instead produces an explicitly remapped tiny tokenizer fixture. No token-ID clamping is allowed.
4. Weights use a fixed seed and specified RNG/casting algorithm, BF16 storage with required FP32 state, and a tensor-level hash manifest. The artifact is small enough for ordinary CI.
5. A pinned external reference supporting `qwen4_moe_text` generates layerwise fixtures, logits, and greedy outputs from the same logical tiny weights. w16 never uses its own output as the oracle.

The tiny GGUF is the default inner loop for mmap loading, scalar CPU, SIMD, graph lowering, tokenizer/chat rendering, API JSON/SSE, cancellation, paged KV/hybrid checkpoints, continuous batching, CUDA, and ROCm tests. Full-model packaging/downloads are never required for pull-request CI.

#### Full real BF16 GGUF acceptance

The final runtime artifact is the **BF16 GGUF package produced from the original pinned `Qwen/Qwen4-35B-A3B` text weights**, with complete provenance and no quantization. It is not the tiny weights and not an unverified community conversion. Full acceptance first reruns/validates the offline packaging manifest, then loads only the GGUF package through w16's mmap loader.

The source metadata reports approximately **56.82 billion BF16 values (about 113.6 GB) including non-text components**; “35B” is not a memory budget. The packager and loader each report exact logical text-weight bytes and mapped virtual-address ranges; they do not infer physical residency from metadata. The acceptance worker measures RSS/page-cache effects separately and reports weights, KV, QSA/PLE/recurrent state, scratch, and free memory independently. It must fit the selected execution path without silent quantization or host/device fallback. A text-only CPU run may establish correctness slowly; performance claims require a suitable named GPU worker.

Full acceptance covers GGUF mmap load, tensor provenance, official token-ID parity, fixed-prompt logits and greedy generation against the pinned BF16 reference using identical logical weights, Completions and Responses JSON+SSE, stored/stateless continuation, stop/max-output behavior, cancellation, concurrent chunked prefill/decode, hybrid prefix reuse, and peak memory. Include hybrid-state boundaries, MoE routing cases, Unicode, and prefill chunks crossing full-attention intervals. The 1,048,576-position config value is not a supported-context claim until explicitly tested.

## 2. Repository and component layout

```text
w16/
├── Cargo.toml                 # workspace, edition 2024, resolver 3, rust-version 1.100
├── Cargo.lock                 # committed, including MSRV-compatible transitive versions
├── rust-toolchain.toml        # Rust 1.100.0, rustfmt, clippy
├── build.zig                  # Zig 0.17.1 modules, static library, tests, backend options
├── build.zig.zon
├── include/
│   └── w16.h                  # versioned C ABI; no Rust-specific layout
├── crates/
│   ├── w16-api/               # OpenAI DTOs, errors, schemas, OpenAPI document
│   ├── w16-engine/            # safe async engine client, actor, streams, cancellation
│   ├── w16-engine-sys/        # FFI declarations and Zig build; only unsafe-heavy crate
│   ├── w16-hub/               # Hub API, cache layout, integrity, parallel downloader
│   ├── w16-cli/               # `w16`, initially `w16 download`
│   └── w16-server/            # `w16-server`, axum router, SSE, response store
├── zig/
│   ├── root.zig               # exported modules and C ABI root
│   ├── ffi.zig                # validated C ABI adaptation
│   ├── tensor/                # dtype, shape, strides, storage, views, alignment
│   ├── operators/             # operator definitions and shared reference kernels
│   ├── backends/
│   │   ├── cpu/               # scalar plus runtime-selected SIMD implementations
│   │   ├── cuda/              # CUDA stream/memory/kernel adapter
│   │   └── rocm/              # ROCm/HIP stream/memory/kernel adapter
│   ├── graph/                 # IR, validation, lowering, memory planning, execution
│   ├── model/                 # GGUF metadata/mmap weights, Qwen4 and other graph builders
│   ├── kv/                    # block allocator, block tables, prefix sharing/eviction
│   └── inference/             # sequences, scheduler, sampler, detokenizer, engine
├── kernels/
│   ├── cuda/                  # .cu sources; no vendor types in generic Zig modules
│   └── rocm/                  # .hip sources
├── tools/
│   └── qwen4_gguf/            # offline BF16 GGUF packager; never a runtime dependency
└── tests/
    ├── api/                   # JSON/SSE/OpenAPI golden contracts
    ├── download/              # hermetic HTTP/cache fixtures
    ├── model/                 # deterministic tiny Qwen4 GGUF generator, fixtures, expected outputs
    └── ffi/                   # lifecycle, cancellation, malformed-input, ownership tests
```

Zig `build.zig` exports separate `tensor`, `operators`, `backends`, `graph`, `model`, `kv`, and `inference` modules. Tests import the narrowest module they need. The static artifact is `libw16`; no module imports Rust or HTTP code.

### Rust crate responsibilities

| Crate | Owns | Must not own |
|---|---|---|
| `w16-api` | Request/response enums, usage, errors, `utoipa::ToSchema`, OpenAPI | Axum handlers, engine calls |
| `w16-engine` | Safe handle, bounded command channel, event-to-stream mapping, cancellation | HTTP JSON, vendor GPU calls |
| `w16-engine-sys` | `include/w16.h` equivalents, Zig build/link, raw ABI types | Tokio types, public server API |
| `w16-hub` | Resolve/select/download/verify/cache operations and progress events | CLI formatting, HTTP inference |
| `w16-cli` | Clap definitions, terminal progress, exit codes | Download implementation |
| `w16-server` | Axum routes, SSE, limits, response persistence/retention, metrics | Tensor or scheduler logic |

`w16-api` depends on Serde and utoipa, not axum. `w16-server` uses `utoipa-axum` (if its resolved MSRV is compatible) so operations and schemas come from the real router. `/openapi.json` is the machine document and `/docs` serves Swagger UI. Flexible OpenAI fields such as `prompt` and Responses `input` use explicit Rust enums and `oneOf` schemas, not undocumented `serde_json::Value` bags.

Dependencies are workspace-pinned only after checking their Rust 1.100 MSRV. `Cargo.lock` is used in CI. A renovate/dependabot update that raises the MSRV cannot silently merge.

The initial feasibility baseline is axum 0.8.9 (MSRV 1.80), tokio 1.54.1 (1.85), clap 4.6.10 (1.85), utoipa 6.0.0 (1.88), utoipa-axum 0.3.0 (1.88), and utoipa-swagger-ui 10.0.2 (1.88). Swagger UI uses vendored assets for reproducible offline builds. `hf-hub` 1.0.0 and `hf-xet` 1.8.2 currently declare no `rust-version`; their complete locked dependency trees must pass the actual Rust 1.100 check before M1 is accepted. The Hub client uses its rustls feature to avoid a system OpenSSL dependency.

## 3. Execution architecture

```mermaid
flowchart LR
    Client -->|OpenAI HTTP| Axum
    CLI -->|resolve/download| Hub
    Hub --> Cache[(HF cache)]
    Axum --> Validate[w16-api structural validation]
    Validate --> Render[Conversation + chat-template rendering]
    Render --> Actor[w16-engine actor]
    Actor -->|prepare / start / cancel, versioned C ABI| Engine[Zig engine]
    Cache -->|snapshot path| Loader[GGUF loader]
    Loader --> Graph[Validated graph IR]
    Graph --> Compile[Backend lowering + memory plan]
    Compile --> Sched[Continuous scheduler]
    Sched --> Ops[Selected operator kernels]
    KV[Paged KV + prefix cache] <--> Sched
    KV <--> Ops
    Ops --> Events[Admission/token/finish events]
    Events --> Actor
    Actor -->|JSON or SSE after admission| Client
```

One dedicated OS thread owns each Zig engine instance. Rust submits owned commands over a bounded channel; the actor drains engine events and forwards them through per-request Tokio channels. This provides:

- no Tokio worker blocked by inference;
- no concurrent unsynchronized entry into model/scheduler state;
- bounded queueing and explicit overload responses;
- cancellation on client disconnect, timeout, or explicit request;
- one place to enforce the C ABI ownership rules.

Rust performs structural/API validation and turns message-based requests into an ordered `PromptSegment` stream. A model-specific renderer uses the selected model's GGUF chat template and supported Minijinja subset, but emits out-of-band segments rather than one concatenated string: template scaffolding and message data retain distinct origins and special-token policies. No sentinel text is injected into user data. Templates that cannot preserve these boundaries are unsupported; raw Completions prompts become one literal segment.

For the official Qwen4-compatible encoder, special tokens are recognized only in permitted template-scaffold segments; message-data segments always encode strings such as literal ` <think>` as ordinary text. Zig prepare consumes the ordered segments under those policies and joins their token IDs, matching the official segment-aware encoder rather than render-then-tokenize behavior. The published literal-` <think>` counterexample is a required golden.

Submission is two-phase. **Prepare** copies and tokenizes the segment stream in Zig, validates token/context limits, reconstructs sampling/stop state, and reserves sequence, KV, QSA compressed-key/group/tail capacity, PLE state, and linear recurrent/convolution-state resources. **Start** schedules the prepared request. Before paged scheduling arrives, the bounded scalar hybrid-state implementation fully reserves the effective output limit for every choice: shared prompt capacity, each private/COW fan-out tail, growing QSA/PLE state, and fixed per-sequence recurrent state. QSA's selection budget does not bound compressed-key storage. The server always derives a bounded effective output limit, including when the request omits one. M5 can replace full reservation with paged admission only when its preemption policy still guarantees forward progress.

The server delays HTTP 200/SSE headers until prepare/admission succeeds, so token-length and memory-admission errors still use the promised JSON error response. Prepared requests are bounded and cancelled exactly once on early drop. M3 delivers bounded scalar hybrid KV/recurrent storage and admission; M4 does not depend on M5 for memory safety.

GPU streams remain asynchronous inside the Zig backend. The engine actor never assumes a kernel has completed merely because it was enqueued. Cancelled sequences' KV blocks, recurrent/convolution state, block tables, events, and scratch remain retired-but-unreusable until their last device-use fence completes.

### Backpressure, cancellation, and C ABI rules

Each request has bounded delivery storage. The actor copies event payload into owned Rust memory and releases the Zig event before asynchronous delivery. A full SSE queue never blocks the engine thread or grows without bound. On `TrySendError::Full`, the actor uses an **arm-and-recheck handshake**:

1. Set the request's throttle flag, preventing further production.
2. Immediately retry the same pending event. If it now fits, clear throttle and continue; if still full, retain that one owned event.
3. The delivery receiver checks the throttle flag after every drain and notifies the actor when it is set. The actor must deliver the pending event before clearing throttle/resuming production.

Thus a drain between the first failed send and arming is observed by the recheck, and a drain after arming produces a notification. `TrySendError::Closed` is distinct: it cancels/discards delivery instead of throttling. The actor handles notifications without blocking healthy requests, and event order is preserved because production stops before the pending event is stored. Barrier tests exercise the exact failed-send/drain/arm interleaving.

Cancellation and throttling use an opaque, reference-counted **control token**, created before prepare and independent of the request allocation. `w16_control_cancel` and throttle operations only set lock-free atomic flags and are callable from any thread without enqueueing into a full command queue. The engine retains its own control-token reference from prepare until request/device drain; Rust clones retain and drops release references. Consequently late disconnect/control callers cannot race a freed request: `w16_request_release` destroys only the owner-thread request handle, while control memory remains until the last token reference is released. Start checks cancellation so disconnect can race prepare/start safely.

Tests run stalled and healthy streams together and cover full-versus-closed queues, late control calls after normal terminal release, and disconnect during prepare, start, decode, and shutdown.

`include/w16.h` is manually specified and tested on every supported platform. It contains opaque engine/control/request/event handles, explicitly sized integers, pointer/length pairs, an ABI version, and struct sizes for future extension. No Rust `repr(Rust)` value, Zig slice, allocator object, exception, or panic crosses it.

The remaining operations are engine creation/destruction, control retain/release, request prepare/start/release, event polling with timeout/release, and draining/in-flight shutdown. Prepare copies Rust-owned segment descriptors and UTF-8 bytes into Zig-owned memory before returning; Rust retains and frees its own arrays and bytes. Special-token policy is explicit per segment and cannot be inferred from content. Zig event text remains valid only until `w16_event_release`, called exactly once by the engine-owning thread after its copy. All request/event handles and the engine's control reference are released before engine destruction on completion, cancellation, early-drop, and shutdown paths; external control references may safely outlive them.

Expected Zig failures cross the ABI as error codes. A Zig safety panic is an invariant violation/bug, not a recoverable FFI error, and is never described as caught by `catch`. `w16-engine-sys` is the only crate permitted substantial `unsafe`; `w16-engine` enforces handle/thread/destruction ordering. Rust and Zig allocation routines are never mixed on the same allocation.

## 4. Zig tensor and operator design

Detailed subsystem contracts live in `PLAN_TENSOR.md` (GGUF/mmap/storage/views) and `PLAN_OPERATORS.md` (operator IR, kernels, and validation). This section remains the architectural summary; the subsystem plans must not introduce a second runtime model format.

### Tensor core

- `DType`: scalar types (`f32`, `f16`, `bf16`, signed/unsigned integers) plus explicit GGUF block-quantized types. Quantized values are not represented as falsely dense tensors.
- `Shape`: inline rank/dimension storage for the supported maximum rank; checked element-count and stride arithmetic.
- `Tensor`: non-owning view with shape, strides, dtype, device, and offset. Contiguity and broadcast checks are explicit.
- `Buffer`: owning allocation with device residence, alignment, size, and lifetime managed by the model/graph arenas. A view does not extend an allocation by itself.
- Model weights, persistent KV, and per-step scratch use separate allocators/lifetimes. The decode hot path performs no general-purpose allocation per operator.
- GGUF offsets, dimensions, tensor counts, string lengths, split-package membership, dtype/layout declarations, and mmap ranges are validated with overflow checks before creating views. Duplicate or missing required Qwen4 text tensors fail loading; no alternate runtime format is accepted.

### Operators

The operator set is model-driven, not a premature copy of every ggml operator. The baseline includes embedding, quantized/dense matrix multiplication, RMS norm, residual arithmetic, RoPE/mrope, SwiGLU/MLP, full attention, paged KV append/attention, logits, and sampling support. The primary Qwen4 target additionally requires its hybrid linear-attention/convolution/recurrent-state operators, sigmoid/output gating, sparse router/top-k and expert gather/scatter/grouped matrix operations, shared-expert path, and PLE/ngram operations required by the pinned `text_config`. Optional vision and speculative-MTP operators are outside this target.

Every operator has:

1. a small scalar reference implementation;
2. shape/dtype/stride validation and tests;
3. zero or more explicitly selected optimized implementations;
4. a declaration of aliasing, workspace, and supported layout;
5. for Qwen4, tiny-model layerwise fixtures from the pinned external reference, including recurrent-state boundaries and deterministic sparse-routing cases.

The generic path uses a tagged operator union and direct calls. Backend selection does not require an operator vtable. Unsupported backend/dtype/layout combinations fail graph compilation; the engine never silently copies GPU tensors to CPU to make an operator succeed.

### CPU dispatch

Build a portable baseline and separate SIMD kernel variants. Runtime detection selects exact x86 instruction subsets and verifies OS-enabled register state (including XCR0 where applicable) before selecting AVX2/AVX-512 variants; AArch64 uses the required NEON/feature subset. A marketing label such as “AVX-512” is not a sufficient feature check. Only the selected kernel object contains instructions above baseline; the entire w16 binary is not compiled for the developer's native CPU. The scalar path remains the differential-test oracle. Executor selection happens once at the plan boundary.

### CUDA and ROCm

`-Dcuda` and `-Drocm` are explicit Zig build options, forwarded by Cargo features. They name the target GPU architecture and vendor toolchain. CUDA and ROCm are separate build products initially; a single binary does not claim to support both.

`build.zig` invokes the vendor compiler for the shim/kernels and links the specified runtime. CI compiles these paths in SDK images even when no GPU is available; runtime tests run on hardware workers. The default build needs neither SDK.

## 5. Graph mode

Introduce graph IR with the first model so paging and backend lowering are not retrofitted later, but deliver optimization incrementally.

1. **Construction**: architecture code emits nodes with operator tags, attributes, typed tensor edges, and symbolic batch/sequence dimensions.
2. **Validation**: infer shapes, check quantization/layout support, detect invalid aliases, and resolve KV reads/writes.
3. **Lowering**: select backend kernels once, legalize layouts, fold constants, and fuse proven patterns such as RoPE+KV write and SwiGLU.
4. **Memory planning**: calculate scratch liveness and fixed offsets; reserve persistent weights and KV separately.
5. **Execution**:
   - baseline: a compiled list of typed steps, with tagged dispatch but no per-object virtual calls;
   - model-specialized mode: comptime-unrolled Zig executors for supported backend/SIMD variants, producing direct calls for static subgraphs. Every specialization declares a guard signature covering model architecture, operator set, per-tensor dtype/quantization, layout, shape constraints, backend, and exact CPU feature subset. A GGUF plan enters direct-call mode only if its entire lowered signature matches; all other valid plans use the tagged executor. Runtime selection occurs once at the plan boundary.

A runtime-loaded arbitrary graph cannot honestly promise zero indirect dispatch without JIT/code generation. The first graph milestone therefore guarantees kernel preselection and no vtable, not zero branches everywhere. Architecture and ISA alone never select a static executor: mixed per-tensor quantization/layout is part of the guard. Static specialization is used only where direct-call code is guaranteed and benchmarked.

Dynamic prefill/decode shapes use separate compiled plans. They share weights and KV storage but not incorrect static shape assumptions.

## 6. Paged KV and continuous inference

### KV cache

- Fixed-size token blocks, initially 16 tokens, addressed by 32-bit block IDs through per-sequence block tables.
- Logical layout is independent of physical backend layout. Each backend chooses its coalesced/vector-friendly layout during lowering.
- A global bounded block pool owns free blocks, reference counts, and lock/eviction state.
- Prefix hashes cover full block token content, model identity, KV dtype, and preceding-prefix identity. Partial blocks are not shareable until sealed.
- Shared blocks use copy-on-write. An active or locked block is never evicted. Cancellation logically retires references exactly once, but physical blocks/tables/scratch become reusable only after the last device-use fence completes.
- Admission fails or waits when the requested context cannot fit; it never overcommits host/device memory. Accounting includes shared prompt blocks, every private/COW fan-out tail, growing QSA compressed keys/groups/incomplete tails, PLE state, recurrent/convolution state, and private fork/checkpoint copies. QSA's selection budget does not cap compressed-key growth.
- Qwen4 sequence state combines paged KV for full-attention layers, growing QSA compressed keys/group metadata/tails, PLE token/convolution state, and linear-attention recurrent/convolution state. Admission reserves every component. Every hybrid prefix checkpoint contains the complete per-layer state needed to continue after that prefix; KV blocks alone are invalid.
- Prefix reuse requires a validated hybrid checkpoint at the same token boundary, with matching model, tokenizer/token IDs, dtypes, and preceding-prefix identity. These checkpoints use the same ownership/eviction/device-fence rules. If no matching hybrid checkpoint exists, w16 recomputes rather than reusing incomplete state.
- A checkpoint also retains the terminal hyper-connection-mixed hidden state when exact full-prompt hits are enabled. An exact hit computes fresh LM-head logits from that hidden state without appending the last prompt token again. If terminal hidden state is unavailable, lookup falls back to an earlier boundary and replays the suffix. State after prompt token N alone is not a substitute for token N's prediction. Exact-hit tests compare logits and subsequent state with an uncached run and assert no duplicate KV/QSA/recurrent update.

M3/M4 use bounded scalar hybrid storage and full worst-case reservation of prompt plus effective output capacity for all choices, including QSA/PLE growth and private checkpoints. M5 introduces the paged pool and hybrid checkpoints; it may admit with less than full output reservation only if waiting, fan-out, and preemption cannot deadlock. The progress invariant requires at least one **unthrottled, runnable, deliverable** sequence to retain or obtain capacity through bounded retirement/preemption; capacity held only by a throttled request does not satisfy it. An all-throttled engine may idle safely, but resumption must guarantee progress.

Preemption retains prompt and already-generated token IDs plus sampler, stop-string, detokenizer, and delivery positions independently of compute state. Resume recomputes from a valid hybrid checkpoint or from prompt plus retained generated IDs, restoring sampler/stop/delivery position without emitting those tokens again. Tests include a stalled request holding private capacity beside a runnable request and verify bounded retirement, no duplicate SSE, and identical continuation state.

### Scheduler

The Zig engine maintains waiting/running sequences and schedules token budgets rather than one request to completion. It supports:

- mixed chunked prefill and decode iterations;
- fair FIFO tie-breaking, with explicit policy tests;
- batched sampling with a seed and independent sampling parameters per sequence;
- stop-token and stop-string handling across token boundaries;
- UTF-8-safe incremental detokenization;
- independently throttled/cancelled requests and sequence fan-out for `n > 1`;
- preemption by recomputation before introducing host/device swapping, with a progress invariant and adversarial fan-out/admission tests.

Per-iteration token budgets prevent long prefills from starving decode. Per-request backpressure skips only the blocked request, never the entire engine. TTFT and inter-token latency are measured independently.

## 7. OpenAI HTTP contract

The compatibility references are the official [Completions create schema](https://developers.openai.com/api/reference/resources/completions/methods/create), [Responses create schema](https://developers.openai.com/api/reference/resources/responses/methods/create), [Responses streaming events](https://developers.openai.com/api/reference/resources/responses/streaming-events), and [OpenAI OpenAPI specification](https://github.com/openai/openai-openapi/blob/master/openapi.yaml). Fixtures pin the version actually implemented.

### Shared behavior

- `POST /v1/completions` and `POST /v1/responses`, plus `GET /v1/models`, `/health`, `/openapi.json`, and `/docs`.
- Non-streaming success is JSON; streaming success is `text/event-stream` with blank-line-delimited records. OpenAPI documents both media types and JSON errors.
- JSON errors retain the OpenAI `error` object with message, type, param, and code. Invalid JSON, field types, ranges, and unsupported features fail with 400 before streaming starts.
- Both generation endpoints require a non-empty `model`, validated against the loaded/advertised model. Missing and unknown models have contract tests.
- Required, omitted, nullable, and required-but-null fields remain distinct in Serde and utoipa. Required nullable response fields serialize as explicit `null` rather than disappearing.
- Rust validates request size and structural/numeric limits. Zig prepare validates rendered token/context length and KV admission before generation and before HTTP/SSE success headers. Output tokens, `n`, prepared requests, concurrency, and queue depth are bounded.
- A stable request ID identifies each request. Non-null usage totals are guaranteed for non-streaming successes, applicable Responses completed/incomplete events, and the requested final Completions usage chunk. Failed Responses may carry `usage:null`; Completions streaming chunks carry null usage except for the opt-in final usage chunk.
- Client disconnect cancels engine work. Unsupported parameters return a 400 identifying the parameter; nothing unsupported is accepted and ignored.

### Completions

Start with required `model` and one required string `prompt`, `max_tokens` (default 16), temperature, top-p, stop sequences, presence/frequency penalties, seed, `n`, streaming, and usage. A top-k option is documented as a w16 extension, not an OpenAI field. Arrays of strings/token IDs and the schema's nullable/default prompt behavior are rejected until deliberately supported.

Non-streaming and streaming responses both use the `Completion` object with `object:"text_completion"`, Unix `created` seconds, and choices containing text, index, explicit `logprobs:null`, and `finish_reason`. Omit `system_fingerprint` rather than inventing one. Non-streaming usage aggregates all choices.

Completions SSE uses data-only `text_completion` chunks. Ordinary chunks carry `usage:null`; every choice in a **successful** stream receives a terminal non-null finish reason. With `stream_options.include_usage`, one later chunk has `choices:[]` and final aggregate usage. Exactly one `data: [DONE]` follows a successful stream. `best_of` with streaming is invalid.

A mid-stream Completions failure emits one data-only JSON OpenAI error object and closes without fabricating successful finish reasons, a usage chunk, or `[DONE]`. This path has separate SDK/contract tests rather than reusing Responses semantic events.

Echo, full historical logprobs, `best_of`, suffix/FIM, and prompt-token logprobs are implemented only with their actual engine support; otherwise they are explicit compatibility errors. Supplying `stream_options` without `stream:true` is also an error.

### Responses

Start with required `model`, text input/messages, instructions, output limits, sampling, metadata, streaming, `previous_response_id`, and `store`. w16 deliberately requires `input` in its initial profile even though the live upstream create schema marks it optional. Ordinary user/system/developer/assistant history messages accept strings and text-only `input_text` parts. Input also accepts w16's own text-only assistant output-message items with `output_text` content, so a client can append a previous `response.output` and continue with `store:false`; tool outputs and other item kinds remain rejected. Ordinary assistant history and replayed output items have canonical-text equivalence tests.

Rust reconstructs a bounded canonical conversation and renders it to ordered `PromptSegment` values using the selected model's GGUF chat template and supported Minijinja subset. Scaffold and message-data segments retain independent special-token policies through the ABI; plain concatenation is not an equivalent fallback. For `previous_response_id`, the store supplies the predecessor's canonical prior input plus its assistant output, and the new input is appended. Previous top-level `instructions` are **not** implicitly carried forward; instructions explicitly present on the new request apply. Embedded prior system/developer messages remain part of the canonical input. Missing, unstored, evicted, or incompatible predecessors fail with `param:"previous_response_id"` before generation.

History item count/bytes and rendered prompt bytes are bounded before Zig admission. Minijinja execution has fuel/recursion limits and no filesystem/template-loader escape. Rendering runs on bounded blocking CPU capacity, not a Tokio worker or the engine-owner thread; cancellation cannot be its only resource limit. Golden tests cover every role, instructions, stored and stateless multi-turn continuation, oversized history/render output, exhausted template fuel, unsupported constructs, prompt-boundary special tokens, and the published literal-` <think>` segment-ID counterexample.

The response uses the Responses envelope and its required nullable fields: `object:"response"`, `created_at`, status/completion time, error/incomplete details, instructions, metadata, model, output messages, tool defaults, sampling values, text format, and usage. Output messages contain assistant status and `output_text` content with annotations/logprobs fields required by the selected schema. **`output_text` as a whole-response string is an SDK convenience, not a substitute for the HTTP `output` array.** Completed/incomplete usage includes the input/output details objects required by that schema; failed response usage may be null.

A bounded response store is part of this milestone because the OpenAI default for `store` is true and `previous_response_id` requires retrieval. It stores both the Response object and canonical continuation items. `GET /v1/responses/{id}` supports that lifecycle. Retention/restart behavior is documented; `store=false` bypasses retention and therefore cannot be used as a stored predecessor, but its output items remain valid explicit input for stateless continuation.

Responses SSE emits named semantic events whose names match `data.type`: `response.created`, `response.in_progress`, output item/content added, text deltas, text/content/item done, and exactly one terminal `response.completed`, `response.failed`, or `response.incomplete`. Sequence numbers increase, item/content indices agree, and concatenated deltas equal the final text. There is no Completions-style `[DONE]` sentinel.

Reaching `max_output_tokens` produces `status:"incomplete"`, `incomplete_details.reason:"max_output_tokens"`, and `response.incomplete`, preserving partial output. Failure of an existing Response emits **`response.failed` only**, containing `status:"failed"` and its error object, then closes; it is not preceded by a standalone `error` event that official SDK readers may throw on before seeing the failed Response. The standalone `{type:"error",code,message,param,sequence_number}` event is reserved for a stream error with no terminal Response object and is followed by stream closure. Neither path emits completed/incomplete or `[DONE]`; failures before admission return ordinary JSON errors.

Built-in/custom tools, multimodal content, background execution, reasoning controls, structured output, and advanced truncation are deferred. Requests selecting them fail before generation. Empty tool arrays and documented defaults may be accepted and echoed without claiming tool execution.

### Contract tests

Golden tests cover official JSON examples, every emitted SSE event in order, successful Completions `[DONE]`, distinct Completions mid-stream errors, Responses completed/incomplete/failed versus standalone stream-error events, cancellation, invalid/missing/unknown models and parameters, aggregate usage arithmetic including failed Responses, and OpenAPI snapshot changes. Prompt-rendering goldens cover bounded stored/stateless continuation, replay of w16 assistant output items, and unsupported templates. Admission tests prove that token/context and KV failures occur before success headers. Tests deserialize terminal objects into public DTOs and assert IDs, sequence numbers, and output/content indices. A pinned official OpenAI SDK interoperability job parses both successful and failing streams so w16 does not certify only its own interpretation.

## 8. Fast Hugging Face downloader

Command:

```sh
w16 download -hf <org/repo:quant>
```

Clap exposes canonical long options. A tiny argv compatibility pass maps the exact legacy token `-hf` to `--hf` before parsing so `-h` remains help; this behavior has a CLI test. The command prints the selected GGUF path (the first shard for split models) on success. Human/JSON reports distinguish logical completed bytes, cache-reused bytes, actual transferred bytes when measured, integrity status, resolved commit, files, and elapsed time. Progress callbacks do not prove network transfer. An opt-in `--verify` reads selected files and checks their LFS SHA-256, including cache hits; it is not part of the fast default path.

### Library choice and mandatory safety patch

Use the **`hf-hub` 1.x public async API** for repository metadata and exact file downloads, pinned to an audited release/revision after confirming its Rust 1.100 dependency tree. Configure `HFClient::builder()` explicitly with endpoint, token, and cache directory. w16 runs bounded (initially eight) exact `download_file` operations at the same full commit, not `snapshot_download`. This avoids glob filtering and the snapshot implementation's cross-shard multi-lock acquisition; each operation holds only its own blob lock. Integrated **`hf-xet`** supplies adaptive intra-file parallelism, while w16 supplies bounded file-level parallelism.

**Unpatched `hf-hub` 1.0.0 does not pass M1.** Its published cached plain-GET path can rename an unsuccessful/short body, its snapshot Xet path acquires locks in completion order, and Windows publication copies directly to the final snapshot path. Prefer an upstream release with fixes; until then, use a minimal reviewed `[patch.crates-io]` revision, locked exactly and kept upstreamable, with only these changes:

1. Correct tree-metadata deserialization to accept the Hub's actual `lfs.oid` payload (including an alias/fixture test), keeping top-level Git OID, LFS SHA-256, and Xet hash as distinct fields. Verification metadata must survive revision-pinned selection.
2. Check plain GET success before streaming, require the streamed byte count to equal expected size before rename, and remove the incomplete file on failure. No final blob/snapshot can appear for an HTTP error or clean-but-short body.
3. Recheck cache presence after acquiring each plain/Xet blob lock. Keep exact per-file operations so concurrent overlapping shard sets never acquire multiple blob locks in different orders.
4. Publish snapshot pointers through a same-filesystem temporary symlink/copy followed by atomic replacement. Do not remove the live pointer first or copy directly into a final Windows snapshot filename. Use relative symlinks where supported and atomic temporary copies in Windows degraded mode.

The patch and its regression tests are part of `w16-hub` acceptance, not a downstream post-publication check. Other cache readers must never observe the bad intermediate state. Custom HTTP range scheduling or direct `hf-xet::xet_session` is only a later measured optimization; deprecated `hf_transfer` is not an option. `HF_XET_HIGH_PERFORMANCE=1` remains opt-in.

References: [hf-hub API](https://docs.rs/hf-hub/1.0.0/hf_hub/), [plain-GET publication requiring the patch](https://docs.rs/hf-hub/1.0.0/src/hf_hub/repository/download.rs.html#549-578), [Windows publication requiring the patch](https://docs.rs/hf-hub/1.0.0/src/hf_hub/cache/storage.rs.html#60-96), [progress contract](https://docs.rs/hf-hub/1.0.0/hf_hub/progress/index.html), [official local-cache contract](https://huggingface.co/docs/hub/en/local-cache), and [Xet storage](https://huggingface.co/docs/hub/xet/using-xet-storage).

### Selection and cache compatibility

1. Resolve cache configuration in official order: `HF_HUB_CACHE`, deprecated `HUGGINGFACE_HUB_CACHE`, `$HF_HOME/hub`, `$XDG_CACHE_HOME/huggingface/hub` only when `HF_HOME` is unset, then `~/.cache/huggingface/hub`. `HF_XET_CACHE` is separate. Pass the resolved path explicitly to the client.
2. For a named revision, acquire a per-repository/canonical-ref publication lock **before** online resolution and hold it through transfer/publication. Resolve once to a full immutable commit after acquiring that lock. Default to `main`; support branches, tags, nested refs such as `refs/pr/1`, and full commit hashes. Pin tree listing and every exact download to that commit so a moving branch cannot mix model revisions. Full-hash requests need no named-ref lock.
3. After **all** selected files succeed (and optional verification succeeds), publish `refs/<original-named-revision>` under the same lock through a same-directory temporary file and atomic rename. Commit-pinned per-file downloads do not do this automatically. A later caller re-resolves only after acquiring the lock, so a slow older resolution cannot overwrite a newer mapping. Nested refs are path-validated, and w16's hashed ref-lock filename cannot collide with user-controlled path components.
4. Enumerate case-insensitive `.gguf` files at that commit. Match the requested quant ASCII-case-insensitively as a complete filename component before `.gguf` or the split suffix; never use a substring that confuses `Q4_K`, `Q4_K_M`, and `Q4_K_S`.
5. Group conventional `-00001-of-00003.gguf` shards by directory/base name and require exactly one of every part with consistent totals. Download every shard without concatenating them. Zero, ambiguous, unsplit-plus-split, or incomplete matches fail with candidates. Auxiliary `mmproj-` and speculative `mtp-` sidecars are rejected by basename prefix before quant matching, are never returned as base models, and have selection tests.
6. Publish the official `models--org--repo/{refs,blobs,snapshots}/...` layout, `.locks`, and `.no_exist` entries. Repo casing is preserved; negative entries represent confirmed absence only. Readers accept relative symlinks and regular snapshot files, following repo-local blobs and the cache-wide Xet shared-blob chain where supported. w16 validates paths and does not implement shared-store garbage collection.
7. Existing final cache entries are **trusted by presence and reused without a fresh hash**, matching client behavior; `--verify` detects a pre-existing truncated/corrupt final blob. With the mandatory patch, a failed new transfer cannot publish its incomplete file or pointer.
8. Runtime model acquisition accepts only complete GGUF packages. There is no alternate runtime `--format` or source-format conversion in `w16 download`, the server, or the engine. The offline Qwen4 packager has a separate source-acquisition path; its BF16 GGUF output may be loaded locally or published to a pinned GGUF repository with its provenance manifest.

The GGUF quant/split naming rules are a deterministic llama.cpp-compatible convention, not a Hub API guarantee. An exact-filename option removes the heuristic for unusual repositories. An official-client offline test must resolve the **original named ref**, not merely the returned path or full SHA.

### Transfer behavior and integrity

- `HF_TOKEN` is never logged or forwarded to unrelated redirect hosts. Typed errors preserve authentication, permission, missing-entry, revision, rate-limit, and transfer failures.
- The plain cached-download path uses a full GET and does **not** promise byte-range resume or retry of every mid-body failure. M1 requires clean failure/restart without partial publication; range/resume tests apply only to a backend that actually provides them.
- A nonblocking CLI progress adapter coalesces events and tolerates duplicates; callback success is determined by the returned `Result`, not a `Complete` event. Logical reconstruction/cache-hit bytes are labelled separately. Actual wire bytes are measured at a fixture server or reported as unavailable, never inferred from logical progress.
- Xet's file identifier is not SHA-256. LFS SHA-256, Git blob IDs, and Xet hashes remain separate types. Xet reconstruction verification, cache-presence reuse, and explicit `--verify` are distinct reported states.
- `--verify` compares selected LFS payloads with revision-pinned tree digests and fails before returning a model path or publishing a new ref. Missing/ambiguous LFS metadata is an explicit `verification_metadata_unavailable` error, not permission to claim verification; a digest mismatch names the corrupt path. It never silently repairs/deletes an existing cache entry. Any later custom HTTP backend must also handle `206 Content-Range`, unexpected `200`, size, and atomic publication correctly.

### Downloader tests and performance gate

Unit tests cover CLI `-hf` normalization, environment precedence, quant matching, exact paths, complete/incomplete split groups, and malicious `..`/absolute repository/ref paths. Hub-shaped JSON fixtures give top-level Git OID, `lfs.oid`, and Xet hash different values and test missing-verification-metadata errors. A local server exercises redirects, supported range/non-range behavior, slow/chunked streams, interrupted cleanup/restart, 429, auth redaction, cache hits, concurrent downloads, and atomic visibility. Regression tests prove unsuccessful GETs and clean-but-short bodies leave no final entry, concurrent overlapping **multi-shard Xet** downloads complete without lock-order timeouts, original named refs work offline, and reverse completion/injected stale resolutions cannot replace a newer ref. Windows CI proves partial snapshot copies are never visible. Corrupt-cache tests cover default presence reuse and `--verify` detection. Xet tests use supported fixtures/APIs; an opt-in public-GGUF smoke test reads the result through the official Hub client.

Benchmark cold/warm downloads against a local fixture on named hardware, recording concurrency, server-measured wire bytes, logical/reused bytes, wall time, and effective throughput. Warm runs must produce no payload range/full-GET traffic. A dedicated runner tracks a 10% median-throughput regression budget across repeated runs; public-WAN results are separate and actual wire bytes may be unavailable. M1 publishes this baseline and makes no universal speed claim.

## 9. Delivery milestones and gates

| Milestone | Deliverable | Exit gate |
|---|---|---|
| M0: foundations | Workspace, Zig modules, CI, ABI/API fixtures, pinned Qwen4 source/reference, deterministic tiny GGUF generator and BF16 packager/provenance specification | Bootstrap/fixture tests and quality gates pass; the external reference can instantiate the tiny logical config and the GGUF writer preserves its tensor values; no production stubs advertised as features |
| M1: acquisition | Fully functional `w16 download -hf`, audited Hub publication patch, complete split-GGUF packages | Short-body/status/atomicity/named-ref/multi-shard-lock regression tests, corruption tests, throughput gate, and official-cache smoke test pass; unpatched 1.0.0 is rejected; split-GGUF/provenance fixtures pass without full weights in CI |
| M2: tensor core | GGUF metadata/mmap/split-package loader, scalar CPU operators, SIMD selection, Qwen4 hybrid/MoE/PLE operator fixtures | Scalar/SIMD and malformed-GGUF differential tests pass; every tiny Qwen4 text tensor family and layer type matches the external reference |
| M3: first inference | Tiny Qwen4 GGUF text derivative, official-compatible tokenizer, bounded scalar hybrid KV/recurrent state with full fan-out/output reservation, greedy/sampled decode, CLI path | Tiny greedy tokens and logits match the pinned external reference under documented tie/numeric rules; sampling and admission/reservation tests pass independently |
| M4: serving | Tiny Qwen4 Completions/Responses JSON+SSE, OpenAPI, admission, bounded rendering/stored+stateless continuation, nonblocking cancellation/backpressure, response store | Full DTO plus pinned-official-SDK wire suite passes success, length, admission failure, mid-stream error, stalled-client, and disconnect races |
| M5: batching | Tiny Qwen4 paged KV plus hybrid recurrent checkpoints, continuous/chunked scheduling, prefix sharing, memory limits, deferred-reclamation state machine | Allocator/scheduler deliverable-progress, checkpoint equivalence, exact-full-prompt-hit/no-double-append, prefix-reuse, stalled-client resume/no-duplicate-SSE, and simulated-fence tests pass; memory remains bounded without claiming a GPU hardware result |
| M6: GPU | Tiny Qwen4 CUDA backend first, then ROCm, with common operator coverage | Tiny CPU/GPU differential and end-to-end tests pass for every enabled operator; each hardware backend proves cancelled KV/recurrent state/tables/scratch is not reused before its device fence |
| M7: optimization | Graph fusion/static specialization, hybrid/MoE kernel and prefix-policy tuning, quant/kernel expansion for other targets | Tiny Qwen4 correctness is unchanged and checked-in benchmarks improve on named hardware; the real validation artifact remains BF16 GGUF |
| M8: real target | Full provenance-checked BF16 GGUF package built from pinned `Qwen/Qwen4-35B-A3B` text weights, with mmap inference and server validation | All §1 full-real acceptance checks pass end to end; tensor value provenance, memory, and repeated benchmark results are published. Each backend without this full run remains experimental rather than production-validated |

Only GGUF enters the runtime from M2 onward; offline source packaging never becomes a second inference loader. Dense Llama-family GGUF execution is a secondary commodity/reference track and never substitutes for the Qwen4 gates. Further model families enter only after the tiny Qwen4 loader/model contracts are stable. ROCm reuses the same operator and differential-test contracts established by CUDA but receives its own full-real M8 run before being production-validated.

## 10. Definition of done

### Rust: zero-warning gate is mandatory

After the last Rust edit, all applicable jobs must be green:

```sh
cargo fmt --all -- --check

# Host/default product, on Rust 1.100.
cargo +1.100.0 clippy --workspace --all-targets --locked -- -D warnings
cargo +1.100.0 test --workspace --all-targets --locked
RUSTDOCFLAGS="-D warnings" cargo +1.100.0 doc --workspace --no-deps --locked

# Separate CUDA product, in the CUDA SDK image.
cargo +1.100.0 clippy --workspace --all-targets --locked --features w16-engine-sys/cuda -- -D warnings

# Separate ROCm product, in the ROCm SDK image.
cargo +1.100.0 clippy --workspace --all-targets --locked --features w16-engine-sys/rocm -- -D warnings
```

While `[patch.crates-io]` is active, CI checks out the exact patched source revision recorded in `Cargo.lock` at `HF_HUB_PATCH_CHECKOUT` and runs the patched crate as the primary package (dependency packages selected by `--workspace` are not enough):

```sh
cargo +1.100.0 clippy --manifest-path "$HF_HUB_PATCH_CHECKOUT/Cargo.toml" -p hf-hub --features rustls-tls --all-targets --locked -- -D warnings
cargo +1.100.0 test --manifest-path "$HF_HUB_PATCH_CHECKOUT/Cargo.toml" -p hf-hub --features rustls-tls --all-targets --locked
```

The patched checkout has its own committed lockfile for these primary-package jobs, and the same Clippy/test gate runs on Windows for its Windows publication code. This conditional job is removed only when w16 uses an unmodified upstream release containing the fixes.

CUDA and ROCm are mutually exclusive, so `--all-features` is deliberately not the validation command. Every future optional feature set is added as an explicit Clippy job with `--workspace --all-targets --locked -- -D warnings`; unsupported combinations fail at build time. No `allow` is added merely to silence a warning, no warning is called pre-existing without evidence, and **no Rust task is reported complete while any applicable Clippy job emits a warning**.

### Zig and integration

```sh
test "$(~/.zig/latest/zig version)" = "0.17.1"
~/.zig/latest/zig fmt --check build.zig build.zig.zon zig/
~/.zig/latest/zig build test -Doptimize=debug
~/.zig/latest/zig build test -Doptimize=safe
~/.zig/latest/zig build -Doptimize=safe
~/.zig/latest/zig build test -Doptimize=fast
```

Every Zig CI job installs 0.17.1 and runs the equivalent exact-version assertion before building. Both `build.zig` (for standalone builds) and `w16-engine-sys/build.rs` reject any other Zig version; a `build.zig.zon` minimum-version declaration is supplementary. Build scripts use `ZIG`/`W16_ZIG` or `zig` on `PATH`, not a committed user-specific absolute path; the commands above use the requested local installation.

Cargo debug/test builds map to Zig `debug`; ordinary Cargo release builds map to Zig `safe`; benchmark profiles explicitly select `fast` through a validated build option. No silent `safe`→`fast` substitution occurs. GPU jobs add explicit CUDA/ROCm options and target architectures.

Additional gates:

- Zig `debug` and `safe` test suites; `fast` benchmark correctness is also checked before recording numbers.
- FFI lifecycle/cancellation tests, including early drop and shutdown with queued work.
- Fuzz/property tests for GGUF parsing, shapes/strides, block allocation, prefix sharing, and downloader path handling.
- No HTTP test depends exclusively on the public Hub or OpenAI service.

### Performance protocol

Report model/revision/quant, context and generation lengths, batch/concurrency, CPU/GPU, memory, backend options, tokenizer revision, and comparator commits. When vLLM's GGUF plugin is used, pin and report its version. For the real Qwen4 target, use a pinned vLLM/reference release with native `qwen4_moe` BF16 support and identical logical source weights; w16's GGUF provenance manifest proves value/layout equivalence while runtime remains GGUF-only. A quantized substitute is never a valid comparator. Always verify identical rendered prompts, logical config, and prompt token IDs. If the comparator cannot run those exact logical weights/config, report no direct comparison.

Measure cold load, warm TTFT p50/p95, inter-token latency p50/p95, output tokens/s, total tokens/s, and peak host/device memory. Establish the baseline first and optimize against microbenchmarks. Final comparisons use repeated interleaved w16/comparator runs on quiescent named hardware, reporting sample count, median, spread, and percentiles; a single run never supports an improvement claim. Tiny-Qwen results are labelled development-only and never presented as real-model throughput. Downloader counters follow §8's stricter logical-versus-wire-byte distinction.

## 11. Deliberately deferred, not hidden

- LoRA/adapters, speculative decoding, multimodal models, tool execution, embeddings, and reranking.
- Arbitrary runtime JIT graph codegen; static built-in model specialization comes first.
- Transparent multi-GPU/tensor parallelism and distributed serving.
- Assuming CUDA source also works on ROCm, or that a scalar fallback is an acceptable silent GPU fallback.
- Claiming complete OpenAI compatibility from a schema-only implementation, or vLLM parity from a single-sequence benchmark.
