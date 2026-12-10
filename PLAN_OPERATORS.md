# Qwen4 operator implementation plan

## 1. Scope and authoritative sources

Implement the operators required by the deterministic tiny Qwen4 derivative and by full text-only `Qwen/Qwen4-35B-A3B`, using **Zig 0.17.1** and **GGUF BF16 as the only runtime model format**. The tiny generator writes GGUF directly. Full validation uses the reproducible offline BF16 GGUF conversion and its source/tensor/value provenance. There is no SafeTensors runtime path and no operator dependency on either format's parser.

Architecture claims come from:

- the pinned [real config at `c93e56b88723044caa5fb44d752795e41f7a0cc8`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json);
- the official Transformers [`modeling_qwen4_moe.py` at `99072df78023800debf516bf7f37b92ba39ebfeb`](https://github.com/huggingface/transformers/blob/99072df78023800debf516bf7f37b92ba39ebfeb/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) and its sibling `configuration_qwen4_moe.py` at the same commit.

That source revision also pins the versions of `cache_utils.py`, `masking_utils.py`, `modeling_rope_utils.py`, activation functions, and the generated-from `modular_qwen4_moe.py` used to generate fixtures. M0 records file hashes and any upstream compatibility patches; moving any pin regenerates fixtures explicitly.

The pinned text config requires more than ordinary hybrid MoE attention:

| Config/reference fact | Required consequence |
|---|---|
| 40 layers: 30 `linear_attention` and every fourth layer labelled `full_attention` | Both stateful paths are mandatory. |
| Non-null QSA indexer fields; official config normalization maps those `full_attention` entries to `indexed_attention` | Implement QSA compression, selection, and indexed attention. Do not silently substitute all-token attention. |
| 16 query heads, 2 KV heads, head dim 256, partial rotary factor 0.25 | GQA, per-head Q/K norm, partial RoPE, Q gating, and output projection are required. |
| 16 linear key heads, 32 value heads, key/value head dims 128, causal conv kernel 4 | Grouped gated-delta recurrence, depthwise convolution, and FP32 recurrent state are required. |
| 256 routed experts, top 8, shared expert | Router, normalized top-k weights, grouped expert operations, shared-expert gate, and deterministic combination are required. |
| `hc_count=4`, `hc_lowrank=256` | Hyper-connection preparation, injection, and final mixing are mandatory on the text path. |
| PLE at one-indexed layer 2, trigram hashing, 8 heads per n-gram order, PLE convolution | N-gram integer operations, huge-table gather, PLE gating/convolution, and their continuation states are mandatory. |
| QSA budget 2048, compression ratio 4 | Selection is over complete compressed groups, with the reference-defined unfinished-tail behavior. |
| Untied embedding and LM head; official text model ends with the hyper-connection mixer followed by `lm_head` | Do not invent a final RMS norm or tie the weights. |
| BF16 model and `mamba_ssm_dtype=float32` | BF16 storage, F32 accumulation, and F32 recurrent state; no silent quantization. |

Vision, multimodal position inputs, reverse-embedding inputs, and speculative MTP are rejected outside this text-only operator target. `max_position_embeddings=1048576` is metadata, not an accepted-context claim.

**No Qwen4 formula is to be recreated from a paper, another Qwen release, or a kernel library's namesake.** Each family below names the official symbols whose operation order, casts, scaling, masks, boundary behavior, and state updates must first be transcribed into a checked-in fixture contract. Those are explicit **EXTRACT** tasks. Generic tensor identities are not sufficient evidence for Qwen4 semantics.

## 2. Module boundaries and delivery order

Use the existing module layout, with implementation files added only when their milestone starts:

```text
zig/operators/op.zig                 tagged payloads and attributes
zig/operators/validate.zig           descriptor, effect, alias, workspace validation
zig/operators/reference/             small scalar kernels; no backend imports
zig/backends/cpu/                    scalar adapter and ISA-specialized executors
zig/backends/{cuda,rocm}/            stream adapters and selected launch plans
kernels/{cuda,rocm}/                 C++ vendor shims, C ABI only
zig/graph/                           construction, lowering, liveness, static guards
tests/model/qwen4/                   GGUF tiny generator and external fixtures
```

`tensor` owns `DType`, `Shape`, byte strides, storage, mmap, and views. `operators` imports tensor descriptors only; it never imports GGUF, model loading, HTTP, or Rust. `graph` resolves GGUF names into typed weight tensors before operator validation.

Implement every operator in this order:

1. source contract and shape/cast/state fixture;
2. scalar reference plus validation and aliasing tests;
3. external tiny-reference differential test;
4. SIMD or backend implementation with the same test;
5. graph lowering and steady-state allocation audit;
6. only later, measured fusion or chunked/kernel specialization.

An operator is not “done” after step 2, and a fused kernel cannot become the only implementation.

## 3. Tagged IR and execution contract

### 3.1 Data and effects

`TensorId` and `BufferId` are `u32`. A graph owns a stable tensor-descriptor table; op payloads contain fixed fields of IDs and attributes, not temporary slices or strings. Graph construction may use arenas. Execution receives preallocated slices indexed by IDs.

`Op` is a `union(enum)` with a distinct payload type per operation. Initial tags are:

| Family | Canonical tags |
|---|---|
| Data movement | `embedding`, `gather`, `cast`, `copy`, `reshape_view`, `slice_view`, `transpose_view`, `concat`, `repeat_kv` |
| Dense/math | `matmul`, `add`, `mul`, `silu`, `sigmoid`, `softplus`, `exp`, `relu`, `sign_sqrt`, `sum`, `mean`, `cumsum`, `softmax`, `top_k` |
| Norm/position | `rms_norm`, `gated_rms_norm`, `l2_norm`, `rope_table`, `rope_apply` |
| Hyper-connections | `hc_prepare`, `hc_inject`, `hc_final_mix` |
| Attention/state | `kv_append`, `dense_attention`, `qsa_compress`, `qsa_score`, `qsa_select`, `qsa_map_indices`, `indexed_attention`, `attention_output_gate` |
| Linear attention | `causal_conv1d`, `gated_delta_recurrent`; later `gated_delta_chunk` |
| MoE | `moe_router`, `route_histogram`, `route_scatter`, `grouped_matmul`, `moe_combine`, `shared_expert_gate` |
| PLE/n-gram | `ngram_context`, `ngram_hash`, `ngram_embedding`, `ple_gate`, `ple_conv` |
| Output | `argmax`, `sampling_penalties`, `sample_categorical` |

Composite Qwen tags call primitive reference functions directly. They do not build subgraphs during execution. View tags create checked views only; a non-view representation is an explicit `copy`/`concat` node with workspace and a measured cost.

Every mutable state input has a new versioned state `TensorId` output even when the physical buffer is reused. `kv_append`, `causal_conv1d`, `gated_delta_recurrent`, `ngram_context`, `qsa_compress`, and `ple_conv` therefore have explicit data dependencies; dead data outputs cannot allow state reordering or elimination. Every compiled step exposes root final next-state IDs so callers retain and commit the complete resulting state. All readers of an old version, including readers on other device streams, are ordered before any write to its physical allocation through graph edges and cross-stream events. In-place reuse requires unique mutable ownership; shared checkpoint/prefix state is read-only and takes the COW path before mutation. A step graph covers one prefill/decode iteration, while sequence ownership and fences persist outside it.

The execution interface has no allocator:

```text
validate(graph, tensor descriptors, backend capabilities) -> compiled plan or error
execute(step, tensor views, sequence views, fixed workspace, backend stream) -> OpError!void
```

Backend selection and all size checks finish before execution. A debug assertion may recheck a precondition, but an optimized kernel never repairs a bad plan.

### 3.2 Validation

For every node, validate:

- ID bounds, rank at most 4, checked element/byte counts, non-negative byte strides, storage bounds, alignment, device, and mutability;
- view legality: `reshape_view`/`transpose_view` reject any operation that permutes, splits, or reinterprets a packed storage axis; packed data requires an explicitly supported unpack/repack operator, never stride manipulation;
- exact dtype signature and output dtype, including explicit F32 scratch/state and integer index dtypes;
- broadcast rules, matrix contraction dimensions, head divisibility, Q/K/V splits, expert/top-k bounds, rotary dimensions, convolution dilation, and causal ranges;
- token IDs, expert IDs, selected KV indices, block IDs, and sequence spans at the boundary where external values enter;
- dynamic dimensions against the compiled plan's maxima and specialization guards;
- state shape, sequence association, initial state, checkpoint version, and one logical writer per state version.

Zero-length generic tensors follow per-op empty/reduction contracts. Model steps admit at least one valid token per scheduled sequence; empty Q/K/V state operations are rejected rather than inventing a state transition. Matmul with a zero contraction dimension produces the specified additive identity/bias. No token or expert ID is clamped.

### 3.3 Aliasing and workspace

Default is no input/output alias. Exceptions are explicit:

- a view shares storage but is read-only in that node;
- an elementwise kernel may declare exact in-place only when shape, strides, dtype, and offset match;
- state-update ops may alias the complete previous/next state version, never a partially overlapping view;
- a workspace range may not overlap any live input/output unless the op contract explicitly declares it.

Partial overlap, two mutable outputs overlapping, writing mmap weights, and reading retired device memory are validation errors. Sealed immutable KV/hybrid blocks may have multiple read-only owners; duplicate writable ownership is invalid, and appending to shared state requires COW. Liveness uses state versions and device-use fences, not merely lexical last use.

Each implementation exposes its requirements through direct op-specific validation calls: workspace bytes/alignment, supported strides/layouts, maximum dynamic dimensions, and required capability set. The memory planner aligns and reserves all scratch plus routing indices, QSA scores/selections, MoE assignments, sampling tables, RoPE values, and vendor-library workspaces. Workspace is partitioned into non-overlapping live intervals. No `ArrayList`, general allocator, hidden host buffer, cache growth, or vendor allocation is permitted in steady-state execution.

M3/M4 fully reserve the entire effective output/fan-out capacity: bounded-contiguous KV, **growing QSA compressed keys, grouping metadata and tails**, linear recurrent/convolution state, PLE token/convolution state, and private or COW hybrid checkpoints for every choice/tail. M5 may admit without full output reservation only after accounting for every one of those state classes and proving capacity-before-advance under PLAN.md's unthrottled-runnable progress rule. Shared sealed prefixes are counted once, but every writable continuation and private checkpoint is counted separately. Any plan lacking required current or reserved-growth capacity fails/waits rather than discovering QSA/PLE allocation mid-step.

## 4. Operator contracts and reference extraction

### 4.1 Dense primitives and BF16 GEMM

Implement scalar gather/cast/copy/view operations, elementwise arithmetic, deterministic reductions, softmax, top-k, and matmul first. Scalar kernels support checked arbitrary non-negative strides; optimized kernels declare their narrower layouts and receive explicit legalization nodes.

`matmul` has explicit transpose attributes and accumulation/output dtypes. It never guesses orientation from a GGUF dimension order. For BF16 GEMM/GEMV:

- decode BF16 exactly to F32, accumulate products over a documented K order, and round once to the declared output dtype unless a reference-mandated intermediate cast says otherwise;
- support M=1 decode and batched/prefill M without changing the mathematical layout;
- make split-K/tile reductions fixed for a compiled plan; no data-dependent or concurrency-dependent reduction order;
- support bias only as an explicit operand. Qwen projections marked bias-free stay bias-free;
- reject quantized GGUF types in the Qwen4 BF16 plan until a separately tested typed kernel exists; never materialize a silent dense-dequantized model.

Reference tolerance tests cover K=0/1/odd/tile boundaries, strided inputs, NaN/Inf, subnormals, BF16 rounding, and large M/N/K overflow guards.

### 4.2 Norms, activations, and hyper-connections

**EXTRACT** from `Qwen4MoeTextRMSNorm`, `Qwen4MoeTextRMSNormGated`, `Qwen4MoeTextGatedResidual`, `Qwen4MoeTextPLELayer`, and `Qwen4MoeTextModel.hyper_connection_mixer`:

- ordinary versus grouped RMS norm, the `(1 + weight)` convention, F32 variance/epsilon placement, and output casts;
- gated norm's normalization/gate order and sigmoid versus SiLU selection;
- low-rank input mixing, stream reduction, injection scaling, and the final no-combine mixer;
- PLE's per-stream grouped norms and signed-square-root gate.

Implement `rms_norm` with a group-size attribute, `gated_rms_norm`, `hc_prepare`, `hc_inject`, and `hc_final_mix`. The initial residual stream has four checked copies/views as required by the official model; no learned final norm is inserted. Preserve separate attention and MLP hyper-connection nodes and PLE addition before attention preparation.

Tests compare all four streams, mixed block input, injection weights, and final hidden state—not only the block output.

### 4.3 RoPE, Qwen indexed attention, and KV placement

**EXTRACT** from `Qwen4MoeTextRotaryEmbedding`, `rotate_half`, `apply_rotary_pos_emb`, `Qwen4MoeTextAttention`, `Qwen4MoeTextQSAIndexer`, `prepare_compression_groups`, `select_compression_indices`, `select_topk_indices`, and `build_attention_mask_from_topk`:

- inverse-frequency generation, F32 position arithmetic, text-only three-grid recomposition, duplication, BF16 cast points, partial rotation, and untouched suffixes;
- doubled Q projection and its gate, per-head Q/K norms, GQA mapping, attention scale, causal masking, sigmoid output gate, and O projection;
- group-start RoPE retention for compressed keys, mean-then-norm-then-RoPE order, Q/K index norms, ReLU/head reduction, scaling, complete-group masking, budget/tail expansion, rank-to-physical-index mapping, and `-1` padding;
- cache behavior at prefill/decode and packed/padded boundaries.

All K/V tokens are retained, not only selected tokens. The `kv_append`/`indexed_attention` contract uses logical sequence positions and a physical-placement descriptor. M2/M3 supply bounded contiguous per-sequence K/V and QSA storage; M5 supplies paged placement without changing QSA indexing semantics. `kv_append` consumes rotated K and unmodified V plus position/locator views. `indexed_attention` masks selected `-1`, enforces causality, accumulates scores/softmax/value operations in F32 at the required points, and never reads outside the mapped contiguous extent or an unmapped page. `dense_attention` remains a separately tested primitive and is not substituted for QSA in the Qwen graph.

Persistent full-attention layer state comprises:

- K and V with the model's KV dtype, bounded-contiguous initially and paged from M5;
- QSA compressed keys and grouping metadata, whose allocated extent grows with accepted tokens;
- the incomplete compression tail, including the reference-required key and group-start RoPE values.

Paged logical block size starts at 16 tokens; QSA compression groups remain independent groups of 4. Backend physical KV layout is selected at lowering and included in guards. Prefix reuse requires a checkpoint containing KV **and** QSA state at the same boundary. Sealed read-only blocks may be shared, while duplicate writable ownership is forbidden.

Test positions 0/1/large valid positions, partial rotary dimensions, GQA boundaries, budget smaller/larger than history, incomplete tails, selected `-1`, contiguous extents, M5 page crossings, chunk splits inside compression groups, and prefill-versus-decode state equivalence. Selections with separated scores must match oracle IDs exactly. For tied groups, require the eligible tied membership/cardinality against the oracle (or use an explicitly stable-ordered reference) and test w16's descending-score/ascending-logical-group-index order separately; never imply ordinary `torch.topk` follows that w16 tie rule. Exactly `-1` is legal only in selected-index padding slots and is masked before physical lookup. Reject indices `< -1`, every other negative physical locator, out-of-range indices, and duplicate writable block ownership.

### 4.4 Linear attention, convolution, and recurrent state

**EXTRACT** from `Qwen4MoeTextGatedDeltaNet`, `causal_conv1d_forward`, `causal_conv1d_fn`, `causal_conv1d_update`, `apply_mask_to_padding_states`, `l2norm`, `torch_recurrent_gated_delta_rule`, and later `torch_chunk_gated_delta_rule`:

- QKV/Z/B/A projection shapes and split order;
- left-padding/cropping, depthwise causal convolution, activation, convolution-state append, and padding-mask behavior;
- beta/decay projection activations and F32 casts;
- grouped key/query to value-head mapping, Q/K L2 normalization and epsilon, query scaling, recurrent update/read order, and final gated RMS norm/output projection.

The canonical scalar implementation is token-by-token `gated_delta_recurrent` for both prefill and decode. Each linear layer owns:

- convolution state shaped by projected QKV channels and retained kernel history, stored in the activation dtype (BF16 for this profile);
- delta-recurrent state `[sequence, value_head, key_head_dim, value_head_dim]` in F32;
- the current output/state version, with zero initialization and no cross-sequence reads.

Replaying w16's canonical recurrent order over arbitrary internal prefill partitions and single-token decode must be bit-exact, including continuation state. Official chunked prefill and official recurrent decode use different arithmetic orders, so their cross-algorithm fixtures are tolerance-based rather than bitwise-equal. A hybrid checkpoint includes every linear layer's convolution and recurrent state, plus PLE states, not just full-attention KV.

Only after recurrent external fixtures and chunk-equivalence tests pass, add `gated_delta_chunk` by transcribing the official padding, cumulative decay, triangular system/solve, chunk scan, and intermediate-checkpoint behavior. It is an optimized numerical path, not an alternative architecture. No homemade delta-rule or ordinary linear-attention substitution is allowed.

### 4.5 MoE routing, grouped operations, and shared expert

**EXTRACT** from `Qwen4MoeTextTopKRouter`, `Qwen4MoeTextExperts`, `Qwen4MoeTextSparseMoeBlock`, `Qwen4MoeTextMLP`, and the source default `norm_topk_prob=true`:

- router GEMM, F32 softmax, top-k selection, selected-weight normalization and cast;
- gate/up packing and split order, activation/multiply, down projection, routing-weight cast/multiplication, expert-loop accumulation, shared-expert gate, and final addition order.

The scalar router emits full logits/probabilities when requested by fixtures and always emits top-k IDs/weights. Runtime indices are checked `u32`; fixture conversion records the official integer width without imposing it on kernels.

Baseline grouping uses preallocated arrays sized from `token_count * top_k`:

1. histogram expert counts;
2. exclusive prefix sum;
3. stable assignment keyed by expert, then token, then top-k slot;
4. per-expert gate/up and down GEMMs using `grouped_matmul`;
5. weighted deterministic combination in the documented expert/slot order;
6. independently computed shared expert and sigmoid gate, then the reference-defined final add.

Empty experts perform no launches. On CPU, experts unused in a step leave their mmap pages untouched. A full GPU model upload reads and uploads every selected expert weight once; “unused in a step” on GPU means no expert launch and no device weight read during that step, not that upload was skipped. No dense `[tokens, experts, hidden]` tensor and no one-hot routing matrix are materialized. Float atomics are forbidden in deterministic combination; GPU plans use ordered segmented/per-token reductions.

Test top-k 1 and top-k=all, repeated selections of one expert, unused experts, skewed counts, every expert selected, saturated assignment capacity, exact non-tied IDs/weights, and explicit ties. w16 uses a documented total order of descending score then ascending expert ID for deterministic ties; external numerical parity cases avoid ambiguous backend-specific PyTorch ties, while tie fixtures assert w16 repeatability and valid tied membership separately.

### 4.6 PLE and n-gram operations

**EXTRACT** from `_splitmix64`, `_build_layer_multipliers`, `_find_nth_prime_after`, `Qwen4MoeTextNGramEmbedding`, `_shift_right_ignore_eos`, and `Qwen4MoeTextPLELayer`:

- exact wrapping integer widths, multiplier derivation, prime/offset table construction, XOR/remainder order, padded vocabulary handling, and embedding flattening;
- EOS and packed-sequence resets, shifted-token validity, retained context across calls, and short-input padding;
- key/value projections, grouped norms, gate arithmetic, sigmoid, value broadcasting, normalized versus unnormalized convolution inputs, dilation, activation, and final addition.

The full real conversion preserves official `layer_multipliers`, `ngram_heads_vocab_sizes`, and `ngram_heads_offsets` as exact **I64** GGUF/model constants with an algorithm version. **Every tiny derivative**, including one retaining the original tokenizer, derives these constants from its complete tiny config—n-gram base/capacity, head configuration, and all other official inputs, excluding `split_ngram_parts`; changing only the offline split count leaves all three constant buffers identical—and stores the results as I64. Token-role remapping is a separate concern. At every model build, independently rederive from that artifact's own config and compare every I64 value; mismatch fails loading. Constants never pass through BF16/F32 or a generic tensor-cast node, and checked integer address conversions must not truncate them.

The huge n-gram table remains an immutable mmap weight. Offline conversion concatenates the 128 source `[rows, head_dim]` parts along source axis 0 in numeric part order `p=0..127`, not lexicographic filename order; GGUF represents the result as `[head_dim, rows]`, so destination rows use axis 1. Provenance records each source tensor name/hash/shape, numeric `p`, and half-open intervals in both coordinate systems. Require complete, ordered, nonoverlapping coverage and verify every value in each complete source part against its corresponding destination interval after the declared transform; sampling is insufficient. Gaps, overlaps, duplicate/missing parts, reordered rows, or any value mismatch fail conversion. Runtime gather performs no concatenation, prime search, or table expansion.

Persistent PLE state per enabled layer includes the previous `ngram_size-1` token IDs and the separate dilated-convolution history. Original-vocabulary artifacts use PLE reset/EOS **248044**, not zero-padding, while generation stops independently on **248046 and 248044**. Reduced/remapped tiny artifacts read their mapped `ple_reset_token_id` and `generation_stop_token_ids` from metadata; kernels never hard-code the original IDs or derive n-gram resets from a request stop list. Convolution history uses the activation dtype (**BF16 in this profile**), delta-recurrent state uses F32, and n-gram history uses integer token IDs. PLE convolution state length derives from kernel/dilation using official cache semantics. All such states participate in admission, checkpoints, cancellation retirement, and device fences.

Test exact I64 vectors, every n-gram order/head offset, IDs near vocabulary limits, initial/middle/consecutive reset IDs, short chunks, continuation across boundaries, packed-sequence reset, dilation holes, and out-of-range table indices. Assert original roles 248044/248046 explicitly for the original vocabulary and mapped counterparts for a reduced vocabulary, including tiny PLE constants recomputed from tiny vocab size. Test PLE reset and stopping independently: original 248046 has no PLE reset role, original 248044 retains its reset role even when generation stop policy differs, and every artifact-specific stop ID terminates output. Pure integer/hash/index/gather fixtures are bit-exact.

### 4.7 Logits and sampling

The output graph is final hyper-connection mix, optional last-position view, untied BF16 `lm_head` matmul, then sampling. Logits use F32 accumulation and the reference-required output cast. There is no training auxiliary loss in inference.

Implement deterministic greedy argmax and sampled decoding with preallocated per-sequence sampling state:

- presence/frequency counts over prompt plus generated tokens, with update order independent of scheduling;
- temperature validation, stable top-k/top-p filtering, F32 max/subtraction/exponential/sum, and categorical inversion;
- descending logit/probability then ascending token ID as the deterministic tie order; greedy likewise chooses the lowest ID among exact maxima;
- versioned Philox4x32-10 counter-based RNG, keyed by the request seed and a stable sequence/choice identity, with counters based on generated-token and draw indices rather than worker, block, batch, or launch order.

Record the exact seed-to-key and uniform-to-probability mapping in the fixture contract. Validate Philox4x32-10 against independent **Random123 known-answer vectors**, then test seed/counter expansion and uniform conversion with separately derived vectors. Test categorical selection using manually computed small probability distributions, boundary uniforms, and expected IDs; the official model is not a sampled-RNG oracle. One failed/cancelled/throttled sequence never consumes another sequence's draws. Sampling workspace for indices, sorted values, and scan results is planned explicitly. Stop-token/string and detokenization remain inference-layer consumers of sampled IDs, not hidden operator side effects.

## 5. Graph lowering and direct-call guards

Build separate validated plans for decode and each supported prefill/chunk shape bucket. They share immutable mapped weights and explicitly owned state, not shape assumptions.

Checkpoint lookup distinguishes a proper prefix from an exact full-prompt hit. An exact hit uses the checkpoint's terminal **post-hyper-connection mixed hidden state** to run a fresh `lm_head` and sampling step, with all terminal next-state roots retained. If that hidden state is unavailable, restore an earlier checkpoint and replay the suffix through the transformer. Never append or process the last prompt token twice merely because prompt length equals checkpoint length.

Lowering phases are:

1. **Construct:** Qwen architecture code emits typed nodes, attributes, state versions, and symbolic batch/token dimensions from validated GGUF metadata.
2. **Validate:** infer shapes, normalize official `full_attention` to QSA semantics, check dtypes/layouts/effects, and reject vision/MTP or unsupported quantized signatures.
3. **Reference lower:** retain unfused canonical ops and state order; add only explicit view/copy/layout legalization.
4. **Select:** choose scalar/SIMD/CUDA/ROCm implementations once. Unsupported combinations name the op and signature and fail compilation.
5. **Plan memory:** assign scratch offsets, routing/QSA/sampling capacities, persistent state, and device lifetimes.
6. **Execute:** use tagged `switch` dispatch in the generic executor or direct concrete calls in a comptime-generated specialized executor. There is no operator/backend vtable.

Fusion is deferred until the corresponding unfused CPU and enabled GPU paths pass all fixtures. Candidate fusions—RoPE plus KV append, gate/up plus SwiGLU, norm plus gate, QSA score/select, and HC mixing—must preserve state effects and numerics and be individually revertible.

A direct-call specialization guard covers the complete lowered signature: model/source architecture version, config semantics hash, ordered op tags and attrs, every weight/activation/state/index dtype, shapes and dynamic maxima, strides/layout/alignment, backend and ABI version, exact CPU feature subset, KV/PLE/recurrent layouts, reduction/tie mode, and workspace requirements. Any mismatch uses the validated tagged executor **on the same backend** or fails; it never switches GPU to CPU. Architecture name and ISA alone are insufficient.

## 6. CPU SIMD and vendor backends

### 6.1 CPU

Keep portable scalar as the oracle. Build separately compiled variants for:

- x86-64 baseline;
- AVX2+FMA with OSXSAVE and enabled XMM/YMM state;
- exact AVX-512 subsets, and optional AVX512-BF16 only when all required features and OS ZMM/opmask state are present;
- AArch64 NEON baseline and separately guarded optional BF16 extensions.

Runtime detection selects one `CpuVariant` at plan creation. A whole-plan `switch` enters a comptime-specialized executor with direct kernel calls; there is no per-op function-pointer interface. Only the selected object contains instructions above baseline. Do not use native-CPU compilation for the whole binary, fast-math, or an unprobed “AVX-512” label.

Start with BF16 conversion, reductions/norms, GEMV/GEMM, elementwise/HC/PLE gates, then attention/recurrent/grouped operations. Every variant runs the scalar differential suite in debug, safe, and fast profiles. Layout limitations produce a compile-time legalization copy or an error, never an emergency scalar call with a different device contract.

### 6.2 CUDA and ROCm

CUDA and ROCm are separate explicit build products with named GPU architectures. Their small `.cu`/`.hip` shims expose C functions returning status codes and accepting opaque stream handles, device buffer/offset pairs, fixed descriptors, scalar attrs, and caller-supplied workspace. No C++ ABI, exception, vendor type, allocator, or stream callback crosses generic Zig.

The adapter owns vendor handles/events and initializes libraries outside execution. GEMM descriptors explicitly request BF16 inputs/F32 accumulation and supplied workspace. Asynchronous completion is represented by fences; enqueue is not completion. Cancelled KV, QSA, convolution, recurrent, PLE, routing, block-table, and scratch allocations remain retired until their final use fence.

Implement CUDA coverage in dependency order: copy/cast/GEMM, norms/elementwise, KV/QSA attention, recurrent/convolution, MoE, PLE/n-gram, sampling, then end-to-end tiny inference. ROCm repeats the same contracts independently; source similarity is not evidence of correctness. Unsupported dtype/layout/residence fails plan creation. There is no automatic host copy, UVM/host-offload fallback, or CPU execution to make a GPU node succeed.

Each backend must pass all tiny external fixtures, prefill/decode and checkpoint equivalence, and cancelled-fence tests before any fused/optimized kernel is accepted.

## 7. Numeric and determinism rules

- BF16 encode/decode and rounding are explicitly tested; F32 is the default accumulation dtype for GEMM, norms, softmax, attention, routing, and gated-delta recurrence. Delta-recurrent state is always F32; convolution history remains in its activation dtype (BF16 here), and n-gram history remains integer token IDs. Preserve additional official cast points rather than “improving” them silently.
- No fast-math, approximate reciprocal/exp/softmax, FTZ/DAZ, implicit BF16 accumulation, or relaxed vendor math mode in correctness builds. FMA and reduction order are explicit per implementation.
- Integer hashing, indices, state lengths, block tables, routing IDs, and token IDs are exact. QSA selected IDs are exact only for separated scores or a stable tie oracle; ordinary cutoff ties use eligible-membership/cardinality checks plus separate w16 ordering tests. Pure views/copies/gathers are bit-exact.
- Run-to-run and batch/concurrency repeats on one compiled plan are deterministic. Parallel reductions have fixed shape/order; no floating atomic race determines output. Cross-ISA/backend comparisons use documented per-op abs/relative/ULP budgets, not one loose global epsilon.
- Fixture generation records reference backend, library versions, math modes, and tolerances with a rationale. A tolerance is never enlarged merely to hide a failure. NaN signs/payloads are not compared unless semantically required; NaN presence and finite-value locations are checked.
- Canonical w16 recurrent processing is bit-exact across arbitrary internal prefill partitions and decode replay. Official chunked-prefill versus recurrent-decode comparisons are tolerance-based because their arithmetic orders differ. Later chunked/vectorized numerical paths must meet the applicable differential budget and exact greedy end-to-end gates on non-tied cases.
- Greedy/logit fixtures report the top-two margin. Exact token parity is required for tie-free cases; deliberately tied logits test w16's specified tie rule rather than pretending all PyTorch backends agree.
- Scratch is poisoned in debug tests to expose uninitialized reads. Execution performs zero general-purpose allocations and no lazy capability discovery.

## 8. Fixtures and correctness gates

### 8.1 External tiny-reference fixtures

The deterministic generator emits tiny GGUF BF16, normalized config semantics, a tensor/source/hash manifest, and fixed prompts. It preserves at least four layers with PLE explicitly at one-indexed **layer 2** (zero-based decoder index 1) and QSA at every fourth layer (zero-based index 3), plus reduced but valid head/group/expert/n-gram dimensions. No silent vocabulary clamping is allowed.

A test-side independent GGUF reader loads those exact BF16 values into the pinned official model solely to generate the oracle; the Zig runtime still sees only GGUF. Store fixture inputs/outputs as versioned JSON metadata plus raw little-endian buffers (`u16` BF16 bits, F32 bits, and integer arrays), with shape/stride/dtype, state before/after, masks/positions, source symbol and commit, config/GGUF hashes, and tolerance/tie metadata.

Capture at least:

- embedding and each HC prepare/inject/final-mix boundary;
- linear QKV/Z/B/A, convolution output/state, beta/decay, recurrent output/state, gated norm and projection;
- RoPE tables/rotated Q/K, KV pages, QSA groups/tails/compressed keys/scores/selected indices, indexed-attention output and gate;
- router logits/probabilities/top-k IDs/weights, per-expert and shared-expert outputs;
- n-gram shifted IDs/hashes/head indices/gathers, PLE gates/convolution/state/injection;
- every layer output, final logits, and greedy IDs.

The model generator and expected model outputs come from the external implementation, never from Zig's own output. Sampling expectations are separate: Random123 supplies Philox known answers, and categorical expected IDs are manually derived rather than captured from official-model sampled draws.

Segmented prompt/tokenizer fixtures feed the resulting token IDs into embedding and PLE tests. Special-token parsing is enabled for chat-template scaffold segments and disabled for message-data segments, so scaffold specials are tokenized as specials while identical special-looking message text remains literal. Include the published literal **` <think>`** counterexample, including its leading space, and assert its exact IDs rather than treating it as scaffold markup. Tokenization stays outside operators; these fixtures verify the token-ID contract at their boundary.

### 8.2 Test matrix

For every op, run malformed-descriptor tests and scalar/external differential tests before optimization. Add property tests over seeded shapes and non-contiguous strides, comparing optimized variants to scalar on the same input bits.

Required cross-cutting cases:

- rank/byte overflow, bad IDs, invalid alignment/device/dtype/layout, packed-axis permutation rejection, partial aliases, double writers, insufficient workspace, and use-after-state-version rejection;
- matmul/norm/softmax tile tails, zeros, subnormals, NaN/Inf, and BF16 rounding;
- arbitrary prefill partitions, one-token decode, long recurrent decay, beta extremes, grouped heads, convolution tails, zero/state initialization, and checkpoint restore;
- old-version readers on independent streams before writes, unique versus COW state mutation, sealed read-only sharing, and complete root next-state retention;
- QSA budget/group/tail/contiguous/M5-page boundaries, causal current token, packed sequences, separated-score exact oracle IDs, tied-group eligible membership/cardinality, independent w16 tie ordering, `-1`-only padding versus invalid negatives, and hybrid prefix reuse;
- exact full-prompt hits with fresh LM-head logits, earlier-checkpoint suffix replay, and proof that the last prompt token is never appended twice;
- Original PLE reset 248044 versus generation stops 248046/248044, reduced-vocabulary mapped roles and recomputed I64 constants, integer wrap vectors, PLE short chunks and dilation boundaries;
- all MoE routing distributions and assignment-capacity limits;
- Random123 Philox known answers, manually derived categorical cases, sampling seeds, exact ties, top-k/top-p boundaries, penalties across prompt/generated tokens, and batch/cancellation RNG independence;
- scalar versus SIMD/CUDA/ROCm, debug/safe/fast, repeated interleaved batch/concurrency runs, and simulated incomplete device fences.

The tiny end-to-end gate requires layerwise/logit/greedy parity only when w16 and the external oracle have equal QSA selected IDs: use cutoff-separated fixtures or a stable tie oracle, then require layerwise parity, fixed-prompt logits within approved budgets, and exact greedy tokens on tie-free prompts. Ordinary `torch.topk` cutoff-tie fixtures remain selector membership/cardinality tests and do not assert downstream attention/logit/greedy parity when selected groups differ. Independently require identical sampled IDs for the RNG contract and bit-exact continuation state across w16 canonical recurrent chunkings; official chunked-prefill/recurrent-decode state comparisons use their approved tolerance. Full real-model GGUF BF16 validation applies the same matched-selection rule on its separate M8 worker, never ordinary CI.

## 9. Microbenchmarks

Benchmark only after the corresponding correctness gate. Use tiny shapes for CI smoke measurements and synthetic real-model shapes on named workers without claiming full-model execution. Report backend/ISA, dtype/layout, M/N/K or token/head dimensions, batch/concurrency, scratch bytes, allocation count, warm-up, repetitions, median/spread, and achieved bandwidth/FLOP/s where meaningful.

Minimum benchmarks:

1. BF16 GEMV/GEMM for decode, representative prefill tiles, projections, and the large LM head; compare scalar, SIMD, and vendor GEMM.
2. RMS/gated/grouped norms, HC mixing, elementwise gates, and RoPE/KV append.
3. Dense/indexed attention and QSA compression/score/select over short/long histories, budget limits, and KV page crossings.
4. Recurrent decode and prefill, convolution state updates, and canonical versus extracted chunked processing.
5. MoE grouped GEMM/combine under balanced, skewed, single-expert, and all-expert routes; include shared expert cost.
6. N-gram hashing and random/sequential huge-table gathers, PLE gate/convolution, and mmap-resident bandwidth.
7. Argmax, top-k/top-p, penalties, and sampling at full vocabulary size.

Use interleaved baseline/candidate runs on quiescent named hardware. An optimization is retained only with unchanged correctness gates, zero steady-state allocations, and repeatable improvement; tiny results are development-only.

## 10. Milestones and exit gates

| Stage | Operator deliverables | Exit gate |
|---|---|---|
| O0 / M0 | Freeze source pins, extraction ledger, op signatures, fixture format, tiny normalized config and GGUF manifest | Official model instantiates the tiny config; coverage includes QSA, HC, PLE and all states; no unresolved formula is marked as known. |
| O1 / M2a | Tensor-facing validation, scalar data/math/BF16 GEMM, norms, activations, HC, RoPE | Dense unit/property/external fixtures pass; aliasing/workspace and zero-allocation contracts pass. |
| O2 / M2b | Scalar bounded-contiguous KV/QSA, linear recurrence/convolution, MoE, PLE/n-gram and all persistent states | Every tiny text layer and intermediate family matches the external oracle; unfused end-to-end layer tests pass without a paged-cache prerequisite. No optimized/fused Qwen kernel ships before this gate. |
| O3 / M3 | Logits, greedy/sampling, complete bounded-contiguous prefill/decode plans, direct-call guards | Tiny fixed-prompt logits/greedy/sampled outputs and continuation pass; no hidden allocation or unsupported fallback. |
| O4 / M5 | Paged KV placement, growing QSA/hybrid checkpoints, chunked scheduling and restore | Page/group boundaries, sealed sharing/COW, fan-out/cancellation ownership, exact-hit replay, prefix reuse, and chunk-equivalence tests pass. |
| O5 / M2-M6 optimization | Runtime-selected SIMD, then complete CUDA and ROCm operator coverage | Each enabled variant passes the same external/differential/end-to-end and device-fence gates; unsupported signatures fail explicitly. |
| O6 / M7 | Extracted chunked delta path, individual fusions, direct-call specializations, microbenchmark tuning | Each candidate passes unfused differential tests and exact tiny end-to-end gates in debug/safe/fast, then improves a repeated named-hardware benchmark. |
| O7 / M8 | Full GGUF BF16 real-model operator acceptance | All required text tensor families execute at pinned values/config with published memory/numerics; full validation is not replaced by tiny or quantized tests. |

The release-blocking invariant is: **complete unfused scalar correctness and external differential evidence first; selected backend correctness second; fusion and performance changes last.**
