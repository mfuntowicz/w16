# GGUF tensor library implementation plan

## 1. Scope and non-negotiable contracts

This plan covers the Zig 0.17.1 tensor, GGUF v3 loading, memory-mapping, transfer, and graph-memory layers. GGUF is the **only runtime model-weight format**. The primary execution target is text-only Qwen/Qwen4-35B-A3B in BF16, with F32 accumulation and the model-required F32 recurrent state. Generic quantized storage sizing is designed up front; quantized kernel support is enabled independently and never substitutes for the BF16 correctness target.

The normal model-open path must:

- read only the header, metadata, tensor-information records, bounded read-ahead, and file-size metadata;
- map weight payloads read-only and expose zero-copy CPU views;
- never hash, dequantize, repack, transpose, validate every weight value, or otherwise scan the full payload;
- never concatenate split files or present their payloads as one fictitious contiguous allocation;
- perform all arithmetic with checked operations before allocation, integer narrowing, pointer construction, or mapping;
- make every allocation an explicit, accounted loader/compiler/execution-arena allocation; views and per-operator execution do not allocate;
- return only immutable mapped-weight views, with no internal `@constCast` or mutable slice into a mapping;
- reject unsupported format features, dtypes, layouts, backend combinations, and resource-limit violations before execution;
- retain model mappings until all CPU views, device uploads, compiled plans, and device fences that depend on them are finished.

A mapped file is an immutable snapshot supplied by acquisition/conversion. External mutation or truncation while it is mapped is outside the loader's consistency contract. Structural shard checks are not cryptographic identity or content verification. Full-file and per-tensor digest verification is a separate explicit conversion/verification operation, never an implicit side effect of `openPackage`.

### Authoritative references

Format statements below are pinned to these primary sources rather than inferred from third-party readers:

1. [GGUF v3 specification, ggml `4b326040f9303c302abf1ab9703261be2286b167`](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/docs/gguf.md#specification).
2. [`ggml_type` numeric codes at the same revision](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/include/ggml.h), [storage traits and size functions](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/src/ggml.c), and [block declarations](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/src/ggml-common.h).
3. [GGUF C API/default alignment](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/include/gguf.h) and [reader validation](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/src/gguf.cpp). Where ggml is stricter than the core specification, this plan labels the w16 choice explicitly.
4. Split keys and encoding come from llama.cpp [`758aae5ae0839f5fffb3aafc3bfa3c1da98269b0`](https://github.com/ggml-org/llama.cpp/blob/758aae5ae0839f5fffb3aafc3bfa3c1da98269b0/gguf-py/gguf/constants.py) and its [split writer](https://github.com/ggml-org/llama.cpp/blob/758aae5ae0839f5fffb3aafc3bfa3c1da98269b0/tools/gguf-split/gguf-split.cpp). They are an established convention, not fields in the core GGUF header.
5. OS mapping contracts: [Linux `mmap(2)`](https://man7.org/linux/man-pages/man2/mmap.2.html) and [Microsoft `MapViewOfFile`](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-mapviewoffile).

Updating any pinned source requires an explicit trait/fixture review. Unknown future numeric codes are not guessed or silently treated as dense values.

## 2. Module and dependency layout

```text
zig/
├── tensor/
│   ├── root.zig              # narrow public exports; no model/operator imports
│   ├── dtype.zig             # DType, GGUF code mapping, scalar/block traits
│   ├── shape.zig             # rank <= 4, dimensions, checked element counts
│   ├── layout.zig            # byte strides, contiguous/block layouts, storage span
│   ├── view.zig              # const/mutable host views and device-view descriptors
│   ├── buffer.zig            # owned host/device buffers, BufferId, lifetime classes
│   ├── checked.zig           # add/mul/align/narrow helpers shared by all layers
│   └── mapped_file.zig       # read-only POSIX/Windows mappings and page deltas
├── model/
│   ├── gguf/
│   │   ├── reader.zig        # bounded positional reader and little-endian primitives
│   │   ├── metadata.zig      # v3 values, arrays, typed accessors, key validation
│   │   ├── tensor_info.zig   # tensor records, dtype sizing, range/overlap checks
│   │   ├── shard.zig         # one file's parsed header and mapped payload
│   │   ├── package.zig       # split set, global name index, TensorLocator
│   │   └── root.zig
│   └── qwen4/
│       ├── schema.zig        # required text config/tensor families and dtypes
│       └── weights.zig       # schema lookup; no parser logic in graph construction
├── graph/
│   └── memory_plan.zig       # liveness, alias sets, workspaces, fixed offsets
├── backends/
│   ├── transfer.zig          # explicit residency and stream/fence copy plans
│   ├── cpu/                  # consumes mapped const views directly
│   ├── cuda/                 # owns CUDA allocations/copies; no generic fallback
│   └── rocm/                 # owns HIP allocations/copies; no generic fallback
└── operators/                # TensorId ops; resolves views through ExecutionContext
```

Dependency direction is `model/gguf -> tensor`, `operators -> tensor`, `backends -> tensor`, and `graph -> tensor + selected operator capabilities`. `tensor` never imports GGUF, a vendor SDK, or graph code. `operators` never parses GGUF. Vendor handles remain behind backend-owned APIs; generic storage contains only explicit device IDs and opaque numeric addresses.

Tests use the narrowest module. GGUF byte fixtures exercise the same generic parser implementation through an in-memory source; the file source changes I/O only, not validation rules.

## 3. Core public model and APIs

The following signatures are design contracts, not permission to weaken validation for convenience:

```zig
pub const max_rank = 4;
pub const TensorId = u32;       // scoped to one graph
pub const BufferId = u32;       // scoped to one BufferRegistry
pub const ShardId = u32;        // scoped to one Package

pub const TensorLocator = struct {
    shard: ShardId,
    info_index: u32,            // record order within that shard
};

pub const TensorDesc = struct {
    dtype: DType,
    shape: Shape,
    strides: ByteStrides,
    storage: StorageClass,      // scalar_dense or block_contiguous
};

pub const Package = struct {
    pub fn metadata(self: *const Package, shard: ShardId, key: []const u8) ?MetadataValue;
    pub fn findTensor(self: *const Package, name: []const u8) ?TensorLocator;
    pub fn tensorInfo(self: *const Package, loc: TensorLocator) *const TensorInfo;
    pub fn constView(self: *const Package, loc: TensorLocator) TensorError!ConstTensorView;
    pub fn loadReport(self: *const Package) LoadReport;
    pub fn deinit(self: *Package) void;
};

pub fn openPackage(
    backing_allocator: std.mem.Allocator,
    shard_paths: []const []const u8,
    limits: LoadLimits,
    diagnostic: *Diagnostic,
) LoadError!Package;
```

`openPackage` owns all metadata/table allocations through one package arena obtained from the supplied allocator. It allocates lookup/offset tables explicitly during the load; no function on `Shape`, `TensorDesc`, a view, or an operator receives a hidden global allocator. `LoadReport` distinguishes arena bytes used/reserved, table bytes, intentional payload reads, capped incidental read-ahead overlap, mapped virtual bytes, and logical tensor bytes, plus `identity_assurance`. No report calls mapped virtual size “resident memory”; RSS is measured separately by OS-specific benchmark instrumentation.

### Initial resource policy

These are configurable w16 resource caps, not GGUF format limits:

| `LoadLimits` field | Initial value | Purpose |
|---|---:|---|
| `max_shards` | 256 | Bound package tables and file descriptors |
| `max_tensors_total` | 1,048,576 | Bound global records and lookup entries |
| `max_metadata_pairs_per_shard` | 65,536 | Bound KV table work |
| `max_header_bytes_per_shard` | 1 GiB | Bound KV + tensor-info encoding, excluding tensor payload |
| `max_string_bytes` | 256 MiB | Bound one string; keys/names have smaller format limits |
| `max_array_elements` | 268,435,456 | Bound one array before multiplication/allocation |
| `max_metadata_nodes` | 67,108,864 | Bound scalar/array/string descriptors across a shard |
| `max_array_depth` | 8 | Bounded recursive/nested-array parser stack |
| `max_alignment` | 1 MiB | Reject unreasonable mapping/padding arithmetic |
| `read_buffer_bytes` | 64 KiB | Fixed positional-read slack, allocated once per active shard |

All counts also have to fit `usize`, the remaining file, destination allocation limits, and package totals. A cap failure returns `limit_exceeded`, not “invalid GGUF.” Limits may be raised explicitly for a measured model; no parser loop relies on recursion deeper than `max_array_depth`.

## 4. DType and physical block layout

### Separate runtime and file enums

`DType` is a closed runtime enum with no unstable serialized integer representation. It includes scalar F32/F16/BF16/F64/F8_E4M3, signed and unsigned integer types needed internally, and named GGUF block types. `GgmlType` is the exact `u32` on-disk code. `dtype.fromGgml(code)` and `dtype.ggmlCode()` use one audited mapping. Internal unsigned dtypes have no GGUF mapping and cannot appear in a `TensorInfo` unless the format gains an explicit code.

```zig
pub const StorageClass = enum { scalar_dense, block_contiguous };
pub const TypeTraits = struct {
    ggml_code: ?u32,
    storage: StorageClass,
    block_elements: u32, // 1 for scalar storage
    block_bytes: u32,    // scalar width for scalar storage
    natural_alignment: u16,
    is_quantized: bool,
};
```

Quantized data is never exposed as a falsely dense `[]f32`, `[]f16`, or `[]bf16`. A block view exposes bytes and block coordinates. Dequantization is an operator/kernel decision with an explicit destination and workspace.

### Audited GGUF storage table

`E` is logical values per physical block and `B` is bytes per physical block. The table is the checked-in initial `TypeTraits` source of truth. It matches the pinned ggml traits and block static assertions; it is not recalculated from a marketing “bits per weight” label.

| Code | Type | E | B | Storage |
|---:|---|---:|---:|---|
| 0 | F32 | 1 | 4 | scalar |
| 1 | F16 | 1 | 2 | scalar |
| 2 | Q4_0 | 32 | 18 | block |
| 3 | Q4_1 | 32 | 20 | block |
| 6 | Q5_0 | 32 | 22 | block |
| 7 | Q5_1 | 32 | 24 | block |
| 8 | Q8_0 | 32 | 34 | block |
| 9 | Q8_1 | 32 | 36 | block |
| 10 | Q2_K | 256 | 84 | block |
| 11 | Q3_K | 256 | 110 | block |
| 12 | Q4_K | 256 | 144 | block |
| 13 | Q5_K | 256 | 176 | block |
| 14 | Q6_K | 256 | 210 | block |
| 15 | Q8_K | 256 | 292 | block |
| 16 | IQ2_XXS | 256 | 66 | block |
| 17 | IQ2_XS | 256 | 74 | block |
| 18 | IQ3_XXS | 256 | 98 | block |
| 19 | IQ1_S | 256 | 50 | block |
| 20 | IQ4_NL | 32 | 18 | block |
| 21 | IQ3_S | 256 | 110 | block |
| 22 | IQ2_S | 256 | 82 | block |
| 23 | IQ4_XS | 256 | 136 | block |
| 24 | I8 | 1 | 1 | scalar |
| 25 | I16 | 1 | 2 | scalar |
| 26 | I32 | 1 | 4 | scalar |
| 27 | I64 | 1 | 8 | scalar |
| 28 | F64 | 1 | 8 | scalar |
| 29 | IQ1_M | 256 | 56 | block |
| 30 | BF16 | 1 | 2 | scalar |
| 34 | TQ1_0 | 256 | 54 | block |
| 35 | TQ2_0 | 256 | 66 | block |
| 39 | MXFP4 | 32 | 17 | block |
| 40 | NVFP4 | 64 | 36 | block |
| 41 | Q1_0 | 128 | 18 | block |
| 42 | Q2_0 | 64 | 18 | block |
| 43 | F8_E4M3 | 1 | 1 | scalar, specialized decode |

All block rows above are marked quantized; F8_E4M3 follows ggml's non-`is_quantized` storage classification while still requiring a specialized numeric decoder. Codes 4, 5, 31–33, and 36–38 are removed/unsupported at the pinned revision. Other unknown codes return `unsupported_dtype`. Recognized storage support does not imply an execution kernel exists; graph lowering checks a separate per-backend capability mask.

BF16 is raw 16-bit storage (`E=1`, `B=2`). On supported little-endian hosts, a typed zero-copy view may expose `[]const Bf16`, where `Bf16` contains `bits: u16`; conversion to F32 bit-shifts the 16 bits into the high half of an F32 bit pattern. Multiplication, softmax, normalization, and accumulation remain F32. Quant block decoders use explicit byte offsets and little-endian loads rather than C-struct overlays, avoiding host padding/ABI assumptions.

A small conformance utility compiled against the pinned ggml revision compares every table row with `ggml_blck_size`, `ggml_type_size`, and selected `sizeof(block_*)` assertions. Production w16 does not link ggml.

## 5. Shape, byte strides, and views

### Shape invariants

```zig
pub const Shape = struct {
    rank: u8,
    dims: [max_rank]u64, // fastest-varying/contiguous dimension first

    pub fn init(dims: []const u64) ShapeError!Shape;
    pub fn elementCount(self: Shape) ShapeError!u64;
};
```

- `rank <= 4`; entries at and above `rank` are canonicalized to 1.
- Dimension order is ggml order: `dims[0]` is fastest contiguous, conventionally columns for a row-major matrix; `dims[1]` is rows.
- Rank zero denotes one scalar with implicit dimensions 1. An explicitly zero dimension denotes an empty tensor and makes element/storage counts zero. Qwen4 model-schema validation rejects empty required weights even though the generic shape code can represent them.
- Element-count products, block counts, byte sizes, stride products, and conversions to `usize` are checked. A zero-element shape returns zero without using a partial overflowing product.
- Tensor/Buffer/Shard IDs are constructed only after checking collection lengths fit `u32`.

### Canonical contiguous strides and block coordinates

For scalar storage with `s = block_bytes`:

```text
stride[0] = s
stride[k] = stride[k-1] * dims[k-1],  k = 1 .. rank-1
scalar_byte_offset(indices) = Σ indices[k] * stride[k]
```

For block storage, `dims[0]` remains the **logical element count**, and GGUF-contiguous tensors require `dims[0] % block_elements == 0`. Let `blocks0 = dims[0] / block_elements`:

```text
stride[0] = block_bytes                   // between dim-0 blocks
stride[1] = stride[0] * blocks0           // between rows
stride[k] = stride[k-1] * dims[k-1], k >= 2
block_byte_offset([b0, i1, i2, i3]) =
    b0*stride[0] + i1*stride[1] + i2*stride[2] + i3*stride[3]
```

There is no scalar-byte-offset API for a block tensor. For a dimension-0 slice, checked `end = start + len` must satisfy **both** `start % block_elements == 0` and `end % block_elements == 0`; an aligned start with a partial final block is rejected. Initially, any permutation that moves packed axis 0 out of position 0 is rejected, including for an otherwise legal const view. Permutations of axes 1–3 and broadcasts may be represented, but every kernel declares which resulting layouts it accepts. Negative strides are rejected initially.

For any valid nonempty scalar view:

```text
storage_span = scalar_bytes + Σ (dims[k]-1)*stride[k]
```

For block storage, use `blocks0` and block coordinates in the same maximum-reachable-byte calculation, adding `block_bytes` for the final block. Empty views have span zero. This span, not logical element count alone, bounds the required backing range for a strided view. Every term and sum is checked.

### View contracts

```zig
pub const StorageOrigin = enum { mapped_weight, owned_host, owned_device };

pub const ConstTensorView = struct {
    desc: TensorDesc,
    // Internal validated host range; no ownership and no allocator.
    pub fn spanBytes(self: ConstTensorView) u64;
    pub fn storageSpan(self: ConstTensorView, lease: SharedSpanLease) TensorError![]const u8;
    pub fn contiguousBytes(self: ConstTensorView) TensorError![]const u8;
    pub fn readScalar(self: ConstTensorView, indices: [4]u64) TensorError!ScalarValue;
    pub fn readBlock(self: ConstTensorView, coords: [4]u64, out: []u8) TensorError!void;
    pub fn scalarOffset(self: ConstTensorView, indices: [4]u64) TensorError!u64;
    pub fn blockOffset(self: ConstTensorView, coords: [4]u64) TensorError!u64;
    pub fn slice(self: ConstTensorView, axis: u8, start: u64, len: u64) TensorError!ConstTensorView;
};

pub const MutTensorView = struct {
    // Constructed only from an ExclusiveViewLease or a graph-proved writable range.
    pub fn asConst(self: MutTensorView) ConstTensorView;
    pub fn writableBytes(self: MutTensorView) TensorError![]u8;
    pub fn writeScalar(self: MutTensorView, indices: [4]u64, value: ScalarValue) TensorError!void;
    pub fn writeBlock(self: MutTensorView, coords: [4]u64, bytes: []const u8) TensorError!void;
};

pub const DeviceTensorView = struct {
    desc: TensorDesc,
    device: DeviceId,
    address: u64,
    byte_offset: u64,
};
```

`contiguousBytes` succeeds only for canonical contiguous layout with no conflicting live writer and returns exactly the logical tensor bytes, excluding inter-tensor/file padding. Strided views normally use checked `readScalar`/`readBlock`; `spanBytes` returns only a length. Raw `storageSpan` additionally requires a `SharedSpanLease` covering **every byte of the span, including holes**, and excluding every writer, including writers of disjoint sibling subviews. Thus `MutTensorView.asConst()` cannot expose sibling-owned bytes through a strided raw slice. Typed scalar accessors check natural pointer alignment; block access remains byte-based.

`writableBytes` succeeds only for canonical contiguous storage held by an exclusive lease with no conflicting live view. Every other mutable strided view uses checked indexed writes, which validate coordinates, layout proof, physical range, dtype/value width, and alignment on every call. There is no public mutable `storageSpan` escape hatch.

Before creating a writable strided view, w16 proves both unique writable ownership and nonoverlapping logical elements. The initial conservative layout proof converts block coordinates where needed, ignores size-one dimensions, sorts remaining dimensions by stride, and requires nonzero unit-multiple strides with `stride[j] >= unit + Σ_previous (dims[i]-1)*stride[i]`. Thus zero-stride/broadcast outputs, repeated addresses, and overlapping byte ranges are rejected even if their maximum span is in bounds. Arbitrary layouts failing this sufficient proof return `unsupported_layout` rather than being exhaustively searched. Disjoint mutable subviews require an explicit split/range proof. A reduction that intentionally has many writers uses a separate `ReductionOutput` declaration with ordered or atomic semantics; it is never represented as an ordinary overlapping `MutTensorView`.

A `MutTensorView` cannot be constructed from `Package`, `MappedFile`, or `StorageOrigin.mapped_weight`. Mutable views are non-owning and do not extend buffer lifetime. Operators receive `TensorId`s and resolve `ConstTensorView`, `MutTensorView`, or `DeviceTensorView` through their execution context; they never receive a parser-owned pointer without an owning execution lease.

## 6. Ownership and lifetimes

| Object | Owner | Lifetime and destruction rule |
|---|---|---|
| `Package` | Loaded model | Owns shard mappings, package arena, metadata, and name index |
| `ConstTensorView` | Borrowed | Must end before its `Package`/buffer owner is destroyed |
| `OwnedBuffer` | Explicit `BufferRegistry` owner | Mutable host/device storage; destroyed only by its owner |
| `CompiledGraph` | Model | Borrows weight locators/views; cannot outlive the model package |
| `GraphMemory` | One execution or bounded execution pool | Owns fixed scratch arenas, never shared concurrently without a lease |
| KV/recurrent/convolution state | Sequence/cache owner | Separate lifetime and admission accounting; never treated as transient graph scratch |
| `TransferContext` | Model-loading/backend owner | Owns bounded staging and outstanding copy fences |
| `ExecutionLease` | Engine sequence/step | Keeps plan, scratch, source mappings, and device retirement state alive through the final fence |

The model teardown order is: stop admissions; cancel/drain executions; wait for upload and execution fences; destroy execution/KV/graph buffers; destroy compiled plans; then `Package.deinit()`. `Package.deinit()` unmaps every shard before freeing metadata that may be referenced by diagnostics or views and invalidates the owner so a second call is harmless in debug-safe ownership code. No view has a `deinit` method and no hidden reference count is used to prolong a mapping.

Buffer lifetime classes are explicit: `model`, `graph`, `sequence`, and `execution`. A model buffer can be shared by plans; an execution buffer cannot be reused until its last asynchronous use has completed. Allocation failure leaves previously constructed owners valid and is unwound in reverse order.

Sealed read-only KV blocks and sealed hybrid checkpoints **may** be shared by multiple sequence block tables and prefix/fork references. Their physical bytes are accounted once and their references independently; they are evicted only at reference count zero after all device-use fences. Only duplicate **writable** ownership is forbidden. Unsealed KV tails, recurrent/convolution state, and other mutable checkpoints have one writer owner. A fork obtains private writable tails/state and uses COW for any shared state that must be modified; sharing an immutable sealed prefix is not an illegal alias.

## 7. GGUF v3 parser

### Exact physical encoding

w16 accepts standalone little-endian GGUF version 3 files on little-endian execution targets. The specification permits other endian environments but says to assume little-endian absent additional information; w16 therefore does not claim big-endian GGUF support. All integer/float fields are decoded from bytes as little-endian, never by casting an unaligned file pointer to a packed Zig/C struct.

The fixed header is 24 bytes:

1. four literal bytes `47 47 55 46` (`GGUF`);
2. `version: u32`, exactly 3;
3. `tensor_count: u64`;
4. `metadata_kv_count: u64`.

Metadata records follow immediately, with no field alignment:

1. key: `u64 byte_length` plus that many non-NUL-terminated bytes;
2. `value_type: u32`;
3. the encoded value.

Value type codes are: U8=0, I8=1, U16=2, I16=3, U32=4, I32=5, F32=6, BOOL=7, STRING=8, ARRAY=9, U64=10, I64=11, F64=12. Strings use the same `u64` byte-length prefix. BOOL is one byte and only 0 or 1 is valid. An array contains `element_type:u32`, `element_count:u64`, then exactly that many values of the declared type; count is elements, not bytes. Numeric elements are tightly packed. String elements each have their own length. The pinned specification permits nested arrays, so an array-valued element recursively contains its own element type/count/body; w16 supports this with the configured depth/node caps.

Keys must be at most 65,535 bytes, ASCII, nonempty, hierarchical dot-separated lower-snake-case segments. The implementation predicate accepts `[a-z0-9_]` within each nonempty segment, rejects leading/trailing separators and non-ASCII, and tests numeric segments used by base-model keys. Tensor names are UTF-8 GGUF strings of at most 64 bytes and may not contain NUL. Other string values are validated as UTF-8 and may contain NUL. Duplicate keys and duplicate tensor names are rejected as w16 lookup-safety invariants. Unknown but well-formed keys and future community metadata are retained, not rejected.

The parser converts numeric scalars to native values and stores strings in the package arena. Numeric arrays retain their validated raw little-endian bytes plus type/count and decode on access without a second allocation. String arrays allocate an explicit slice descriptor array; nested arrays allocate explicit child descriptors. All bytes and descriptors count against header/node limits. Model-schema accessors require the expected kind and integer range; standardized count/length keys accept the specification-recommended U32 or U64 encodings. Floating-point config values must be finite where the model schema requires a finite value.

Before allocating for header counts, reject counts that cannot fit the remaining file using conservative minimum encoded-record sizes, as well as counts that fail policy/`usize`/allocation multiplication checks. Unexpected EOF at any primitive, string, array body, dimension, or tensor record is a format error, not an allocator failure.

### Tensor-information records

After all KV records, exactly `tensor_count` records follow:

1. tensor name as a GGUF string;
2. `n_dimensions:u32`, at most 4 in this implementation/specification revision;
3. `n_dimensions` dimensions, each `u64`, in fastest-contiguous-first order;
4. `ggml_type:u32`;
5. `offset:u64`, relative to the start of this file's tensor-data section.

Each record is converted into:

```zig
pub const TensorInfo = struct {
    name: []const u8,
    desc: TensorDesc,          // canonical GGUF-contiguous layout
    relative_offset: u64,
    absolute_offset: u64,
    byte_len: u64,
    locator: TensorLocator,
};
```

`general.alignment`, when present, must be U32. Otherwise it defaults to 32. It must be nonzero and a multiple of 8; w16 uses modulo-based alignment arithmetic and therefore does not incorrectly require a power of two. The optional `max_alignment` policy can still reject excessive values.

After the final tensor-info record, for a shard with at least one tensor:

```text
data_start = align_up(cursor_after_tensor_infos, alignment)
```

`data_start` is absolute within that shard. For a zero-tensor shard, no payload mapping is required. Padding is skipped rather than copied or interpreted. A strict fixture writer tests zero padding; normal loading does not scan payload/inter-tensor padding to check its values.

Every nonzero tensor offset must satisfy `relative_offset % alignment == 0`. w16 validates:

```text
absolute_offset = data_start + relative_offset
absolute_end    = absolute_offset + byte_len
absolute_end   <= file_size
```

with checked `u64` arithmetic before narrowing to `usize`. An offset of zero is valid. Tensor-info order need not equal payload order. w16 sorts a separate index by `(relative_offset, relative_end, info_index)` and rejects overlapping **nonempty** payload intervals. Gaps and trailing bytes are permitted and recorded; the loader does not copy ggml's stricter `offset == running_packed_size` reader policy into the core-format validator. Empty intervals do not overlap, but Qwen4 required weights cannot be empty.

No partial `Package` is returned. Any failure closes/unmaps all shards already opened and releases arena/table allocations while preserving a bounded diagnostic.

## 8. BF16/quantized byte sizing and offset proofs

For canonical GGUF-contiguous storage, let `D = dims[0..rank]`, with omitted dimensions treated as 1. Let `E = block_elements` and `B = block_bytes`.

1. Reject unsupported/removed type codes and zero `E`/`B` traits.
2. For block storage, require `D[0] % E == 0`. This is the ggml row-block rule; a partial final block is not sized or addressed.
3. If any dimension is zero, `byte_len = 0`. Otherwise compute the element product with checked multiplication. Because dimension 0 is block-divisible, compute without a lossy ceiling:

```text
row_blocks = D[0] / E
row_bytes  = row_blocks * B
rows       = D[1] * D[2] * D[3]
byte_len   = row_bytes * rows
```

Equivalently, for nonempty canonical data, `byte_len = (product(D) / E) * B`; the row-first form avoids doing a large product before proving divisibility. Every multiplication is checked.

Examples that must be golden tests, not approximations:

- BF16 `[columns=4096, rows=128]`: `4096*128*2 = 1,048,576` bytes.
- Q4_0 with `D[0]=4096`: `4096/32` blocks per row and `18*4096/32 = 2304` bytes per row.
- Q8_0 with the same row: `34*4096/32 = 4352` bytes per row.
- Q4_K with `D[0]=1024`: `144*1024/256 = 576` bytes per row.
- Any Q4_K shape with `D[0]=1023` is rejected rather than rounded up.

The file's `byte_len` excludes alignment padding. The mapping interval uses the maximum checked `absolute_end`; a tensor view never includes the padding to the next tensor.

If any tensor trait is quantized, the model must contain `general.quantization_version:u32` as required by the GGUF specification. This key is not required for an all-scalar BF16/F32 package. Model/backend validation may still reject a recognized quantized type until its exact kernel and quantization version are implemented.

## 9. Read-only mmap and page-alignment handling

Metadata/tensor infos are parsed through a private positional file reader with one bounded buffer. After validation, map only the payload extent needed by that shard. Do not use `MAP_POPULATE`, whole-range prefaulting, whole-range `MADV_WILLNEED`, or a read loop to “warm” weights.

For each shard with at least one nonempty tensor:

```text
G         = queried mapping-offset granularity
map_base  = data_start - (data_start % G)
delta     = data_start - map_base
map_end   = max(absolute_end over nonempty tensors)
map_len   = map_end - map_base

weight_view_start = map_base_address + delta + relative_offset
```

- POSIX `G` is `sysconf(_SC_PAGE_SIZE)`; `mmap` requires its file offset to be page-aligned. Use `PROT_READ`, `MAP_PRIVATE`, an exact nonzero `map_len`, and no write protection flag. The requested length need not be page-rounded; validate it against `file_size - map_base` and let the OS handle final-page mapping semantics.
- Windows `G` is `SYSTEM_INFO.dwAllocationGranularity` from `GetSystemInfo`, not an assumed 4096-byte page. Create the file mapping with `PAGE_READONLY` and the view with `FILE_MAP_READ`.
- `align_down` uses modulo, not a power-of-two bitmask. `map_base`, `delta`, `map_end`, `map_len`, pointer addition, and `usize` conversion are all checked. A nonempty mapping never calls the OS with length zero.
- Zero-tensor/all-empty shards skip mapping. Empty views carry no dereferenceable payload pointer.
- The shard retains the file/mapping handles until `deinit`; unmap the view before closing owned mapping/file handles for consistent cross-platform ownership. Store offsets in `TensorInfo`, not persisted pointers, because the OS chooses the mapping base.

Every `constView` performs a final checked slice proof against the mapped range and asserts the address identity above. CPU BF16 access is zero-copy: the returned slice points directly into this mapping. No mutable slice, writable `mmap`, mutable backend alias, or host output buffer can be manufactured from this path.

A load-time instrumented source records requested ranges and actual buffered ranges separately. `intentional_payload_read_bytes` counts requests for payload data and must remain zero; `incidental_read_ahead_payload_bytes` counts only the intersection with `[data_start, file_size)` when a metadata-buffer refill crosses that boundary. The latter is capped by the configured read-buffer slack per shard and is reported, not mislabeled as a payload scan. Any read request that starts in the payload or extends a request specifically to fetch payload is a correctness failure.

A test-only `MappedAccessGuard` maps with `PROT_NONE` on POSIX and applies `VirtualProtect(PAGE_NOACCESS)` to the read-only view on Windows. At the final successful return boundary of `openPackage`, it restores `PROT_READ`/`PAGE_READONLY`; failing loads unmap without restoring access. The guard test proves that parsing, validation, mapping, and package bookkeeping never dereference a weight page before the API returns. Production builds use the read-only mappings directly.

## 10. Split GGUF packages without concatenation

### Package construction

The primary API accepts explicit shard paths from acquisition. A separate filename helper may parse/format the conventional five-digit `-00001-of-00003.gguf` suffix, but filename matching is not the package integrity mechanism and is not required by `openPackage`.

For each file, recognize the llama.cpp split convention:

- `split.no`: zero-based shard index; the pinned writer emits U16;
- `split.count`: positive number of shards; the pinned writer emits U16;
- `split.tensors.count`: total logical tensor count across the set; the pinned writer emits I32.

For compatibility, normalize nonnegative integer encodings explicitly: U16/U32/U64 for index/count and I32/U32/U64 for total tensor count. Negative signed values or values that do not fit policy/`u32`/`u64` fail. Do not silently accept arbitrary floats, strings, or booleans as counts.

If none of the three keys exists, the input must be a one-file package. A `split.no=0`, `split.count=1` package with the correct total is also valid. Any partial key set is invalid. For a split package:

1. path count must equal `split.count` and respect `max_shards`;
2. every shard must carry all three keys, the same positive count, and the same total tensor count;
3. indices must be unique and cover exactly `0 .. split.count-1`;
4. reorder internal shard ownership by `split.no`, independent of incoming path order;
5. the sum of checked shard `tensor_count` values must equal every `split.tensors.count` and fit package limits;
6. tensor names must be unique across the union; duplicate names fail rather than “last shard wins”;
7. logical shard zero (`split.no=0`, or the sole unsplit file) must contain `general.architecture` as a nonempty string. Any later shard that repeats it must use a string with exactly the same value. Logical shard zero supplies model metadata because the split writer stores general metadata there; later shards may omit it;
8. the w16 Qwen4 GGUF profile uses architecture **`qwen4moe`** (not the Hugging Face `qwen4_moe` config identifier) and the namespaced key `w16.qwen4moe.semantics_version:u32`, initially version 1. The Qwen4 model builder requires that exact architecture/supported-semantics pair. Generic package loading does not impose this key on other architectures;
9. alignment and tensor-info offsets remain per-shard and need not be equal across files.

These checks do not prove that two metadata-sparse shards came from the same original model, and no package UUID is inferred from filenames. `LoadReport.identity_assurance` has three states: `structural_only` for ordinary self-describing/commodity GGUF with no provenance input, `manifest_supplied` when a provenance manifest is supplied but its value digests have not been checked, and `digests_verified` only when an explicit verification operation returns an attestation bound to the exact shard set and manifest. Merely shipping or parsing a manifest never promotes a package to `digests_verified`.

Commodity GGUF remains loadable and executable under a supported architecture/schema in `structural_only` or `manifest_supplied` state; provenance is not a hidden runtime prerequisite. Full pinned BF16 acceptance requires `digests_verified`. Normal runtime remains GGUF-only and does not perform the digest pass itself.

### Lookup and views

The package owns `name -> TensorLocator` lookup and one independent `Shard` per file. `TensorLocator` identifies the shard and local info index; global graph `TensorId`s are assigned later by graph construction. A view resolves only its locator's shard:

```text
locator -> shard.mapping + shard.delta + tensor.relative_offset
```

There is no merged weight allocation, no synthetic cross-file byte offset, no copy to a contiguous host arena, and no requirement that a tensor crosses a shard boundary. A tensor is wholly contained in exactly one GGUF shard. Splitting execution across devices is a separate explicit residency decision.

Test a conventional three-shard model, a metadata-only first shard with zero tensors, a one-shard split-tagged file, and all missing/duplicate/reordered/inconsistent cases. Verify logical lookup and values while observing zero tensor-sized concatenation allocations.

## 11. Explicit device-transfer boundary

Generic tensor code describes residence; backend code executes it. The initial policies are:

- **CPU:** `Residency.mapped_host`; use the package's immutable view directly.
- **CUDA/ROCm:** `Residency.device`; allocate model-lifetime device storage and execute an explicit `TransferPlan` before graph execution.
- **Explicit repack/dequantize:** a separate compiler-selected transformation with an owned destination, source/destination dtype/layout declarations, and measured memory cost. It is never part of ordinary `openPackage` and never disguised as zero-copy.

```zig
pub const TransferPlan = struct {
    entries: []const TransferEntry, // source locator/range -> device buffer/range
    staging_bytes: u64,
    destination_bytes: u64,
    pub fn requiredSourceBytes(self: *const TransferPlan) u64;
};

pub fn uploadWeights(
    package: *const Package,
    plan: *const TransferPlan,
    context: *TransferContext, // named backend, stream, allocator, bounded staging
) TransferError!TransferCompletion;
```

Each entry carries source locator, source byte offset/length, dtype/shape/layout, destination `BufferId`, destination offset, and stream dependency. The source and destination lengths must equal the validated canonical `byte_len`; BF16 is copied as raw BF16 bits without an F32 conversion. Backend alignment and maximum-allocation checks occur before enqueueing.

For pageable mapped sources, use either a documented synchronous backend copy or bounded pinned staging. Asynchronous staging reuse waits for its copy event. The package remains alive until every upload fence completes. Device weights are model-lifetime `OwnedBuffer`s and can be shared by prefill/decode plans.

No backend may invoke a generic `toCpu` to make an unsupported op succeed. Device-to-host transfers are explicit output/debug operations. Unsupported dtype/layout/device combinations return an error at graph/model compilation. Transfer completion is fence-based, not “enqueue returned.” Cancellation retires destination scratch/staging only after the relevant device event.

## 12. Graph memory planning

### Inputs and outputs

Graph construction and kernel selection complete before memory planning. Graph edges identify `ValueVersion { tensor: TensorId, version: u32 }`; an in-place write consumes one state version and produces the next rather than changing the meaning of an old SSA value. Each node also has a host/device stream assignment. Every selected kernel declares:

- input/output `TensorDesc` guards and supported strides;
- mutability and legal input/output alias sets, including unique-write versus COW behavior;
- output sizes and any additional workspace size/alignment function;
- host/device residence, stream dependencies, and asynchronous-use rules;
- persistent next-state outputs that escape to the sequence/cache owner as graph roots;
- for static specializations, the complete architecture/operator/dtype/layout/shape/backend/ISA guard signature.

The planner takes an explicit compiler allocator and emits version placements plus `HazardDependency { before_step, after_step, producer_stream, consumer_stream }` records. Backend lowering turns every cross-stream data or storage hazard into an event record/wait (or an equivalent backend dependency), not merely a lease-end fence.

```zig
pub const AllocationRequest = struct {
    buffer: BufferId,
    byte_len: u64,
    alignment: u64,
    first_step: u32,
    last_step: u32,
    residence: Residence,
    lifetime: LifetimeClass,
};

pub const Placement = struct {
    buffer: BufferId,
    byte_offset: u64,
    byte_len: u64,
    arena: ArenaId,
};

pub const MemoryPlan = struct {
    placements: []const Placement,
    arenas: []const ArenaRequirement, // fixed bytes/alignment/residence
    external_weights: []const TensorLocator,
    pub fn validate(self: *const MemoryPlan, graph: *const Graph) MemoryError!void;
};
```

### Algorithm and invariants

1. Infer/validate every tensor shape, dtype, canonical or declared strided storage span, version, stream, and `u32` ID.
2. Reject GGUF weights unless their layout is canonical contiguous. Other graph values use checked `storage_span`, not just packed `byte_len`.
3. Form explicit alias groups before assigning offsets. Read-only aliases of immutable weights, sealed KV blocks, and sealed checkpoints may share bytes. Writable state requires unique ownership; a write to shared state selects a COW/private-output path. Mutable external weights and overlapping ordinary output views are forbidden.
4. Build the happens-before graph before storage assignment. Normal producer/consumer edges preserve SSA reads. For in-place `S(v) -> S(v+1)` storage reuse, **every other reader of `S(v)`, including reads outstanding on another device stream, must complete before the write**; the update's own old-input read is ordered inside that update and creates no self-edge. Emit anti-dependency/event-wait edges from other old-version readers and old producers to the writer, then cycle-check the combined graph. For `s1=f(s0); y=g(s0,s1)`, the normal `f→g` edge plus old-value anti-dependency `g→f` is a cycle: keep the valid SSA graph but decline in-place reuse and allocate distinct `s1` storage. Any unresolved anti-dependency cycle likewise selects a distinct output rather than an impossible schedule. Apply the same rule to write-after-write hazards. A topological step number alone is not cross-stream synchronization.
5. Compute each version/group's producer and last-consumer interval from that graph. Mark final recurrent/convolution/KV/QSA next-state values as persistent roots owned by the sequence/cache, so they cannot die at the last temporary consumer or be recycled as scratch. Include each workspace's actual interval. Dynamic plans use compiled shape upper bounds; prefill and decode have separate plans.
6. Use a deterministic alignment-aware free-list/linear-scan placement pass. Reuse storage only when lifetimes and the explicit hazard schedule prove all prior accesses complete. Otherwise append to the appropriate arena with checked `align_up` and addition. In-place unique-write and COW paths have distinct placement/alias guards.
7. Keep model weights, model-owned converted/device weights, graph scratch, sequence KV/recurrent/QSA state, private checkpoints, and per-step workspace in separate accounting classes. They may share an arena only when lifetime, mutability, and dependency proofs permit it.
8. Emit fixed `ArenaRequirement`s per residence/lifetime class and instantiate them through an explicit allocator/backend at execution or model initialization. No operator allocates during `execute`; bounded dynamic-state growth uses admission-owned reserved arenas/watermarks.
9. Validate independently: every view fits and meets alignment; overlapping bytes are either disjoint in proven live time or declared read-only aliases; every write has unique/COW ownership; all old-version readers precede an in-place write on every stream; final next-state roots persist; external weights stay immutable; and aggregate bytes fit budget before allocation.
10. For asynchronous execution, scratch is owned by an `ExecutionLease`. A compiled plan may be shared, but one scratch instantiation cannot be concurrently reused. Cross-stream event waits protect execution itself; final fences govern only retirement/reclamation of scratch/KV/recurrent/QSA state.

The memory plan reports weights (mapped virtual, explicit host-owned, and device), persistent graph constants, scratch/workspace, KV, recurrent/convolution state, QSA state, staging, and free budget separately. Admission includes the **growth upper bound** for QSA compressed keys, group records/tables, and sealed plus unsealed tail capacity across prompt and effective output tokens, including group-boundary growth. It also includes every private hybrid checkpoint and private fork/fan-out copy or COW tail. Shared sealed read-only blocks are counted once physically plus their per-sequence references; private writable copies are counted per owner. Admission waits/fails before an unreserved growth step, and graph planning never hides these states in temporary scratch to make peak memory appear smaller.

`ExecutionContext.init(plan, lease)` resolves all `BufferId + offset` pairs into backend views once. The hot loop reads the resolved table and performs zero general-purpose allocations per operator.

## 13. Error taxonomy and diagnostics

Use separate Zig error sets by subsystem, with stable high-level codes for the C ABI. Do not collapse resource limits, malformed input, unsupported valid features, and OS/device failures into `InvalidModel`.

| Category | Representative errors |
|---|---|
| Structural format | `invalid_magic`, `unsupported_version`, `unexpected_eof`, `invalid_metadata_type`, `invalid_boolean`, `invalid_utf8`, `invalid_key`, `invalid_tensor_name`, `invalid_rank` |
| Lookup/schema | `duplicate_metadata_key`, `duplicate_tensor_name`, `missing_metadata`, `wrong_metadata_type`, `missing_tensor`, `invalid_model_shape` |
| Numeric/layout | `arithmetic_overflow`, `invalid_dimension`, `invalid_alignment`, `invalid_offset`, `tensor_out_of_bounds`, `overlapping_tensor_data`, `invalid_block_shape`, `not_contiguous`, `incompatible_strides` |
| Supported feature | `unsupported_endianness`, `unsupported_dtype`, `unsupported_quantization_version`, `unsupported_layout`, `unsupported_backend`, `unsupported_residency` |
| Split package | `invalid_split_metadata`, `missing_shard`, `duplicate_shard`, `split_count_mismatch`, `split_tensor_count_mismatch`, `inconsistent_shard_metadata` |
| Policy/resources | `limit_exceeded`, `metadata_budget_exceeded`, `memory_budget_exceeded`, `out_of_memory`, `too_many_open_files` |
| I/O/mapping | `open_failed`, `stat_failed`, `read_failed`, `map_failed`, `not_regular_file`, `address_space_unsupported` |
| Transfer/device | `device_unavailable`, `device_allocation_failed`, `transfer_failed`, `transfer_size_mismatch`, `fence_failed` |
| Graph memory | `invalid_alias`, `mutable_external_weight`, `overlapping_live_ranges`, `unbounded_workspace`, `execution_busy` |

An allocator's real `OutOfMemory` remains distinct from a configured limit. Malformed input never causes a safety panic, unchecked integer wrap, or infinite parse recursion. Programmer-only invariant violations in already validated internal structures may assert in debug builds, but public parsing/view/planning entry points return errors.

`Diagnostic` is caller-owned and allocation-free:

```zig
pub const Diagnostic = struct {
    code: Code,
    stage: Stage,
    shard: ?ShardId,
    file_offset: ?u64,
    item_index: ?u64,
    os_or_device_code: i64,
    subject: [128]u8,       // bounded key/tensor-name prefix
    subject_len: u8,
    subject_truncated: bool,
};
```

The path is the caller's shard path at `shard`; diagnostics do not retain freed arena slices. Logging includes the shard/offset/index and truncated subject, never full tensor contents. Error cleanup preserves the diagnostic and does not replace the root cause with a secondary close/unmap failure.

## 14. Validation, fuzzing, and property tests

### Unit and golden fixtures

1. **Header/metadata:** all 13 value types, empty and large arrays, nested arrays to the cap, U32/U64 count accessors, valid NUL in string values, invalid BOOL, unknown type, invalid UTF-8/key/name, duplicate keys, 64-byte tensor name, 65,535-byte key, truncation at every byte of a small file, and absent/present alignment.
2. **Alignment:** default 32; valid non-power-of-two multiples of 8 such as 24; zero, non-U32, non-multiple-of-eight, and over-policy values. Property-test `align_up`/`align_down` against a wide-integer oracle near `maxInt(u64)`.
3. **Tensor infos:** rank 0 through 4, zero dimensions, excessive rank, element/stride/byte overflow, every dtype table row, non-divisible block rows, unaligned offsets, EOF, out-of-file extents, unordered infos, legal gaps/trailing data, empty intervals, and overlapping nonempty intervals.
4. **Sizing:** hand-calculated BF16/Q4_0/Q8_0/Q4_K examples plus one independently generated ggml conformance case for every table row and several ranks. Assert exact byte length, canonical strides, final block range, and no padding inclusion.
5. **Views:** scalar and block addressing, canonical-contiguous detection, broadcast size-one strides, maximum reachable span, natural alignment, and guard bytes. Raw mutable bytes succeed only for canonical exclusive views; raw const strided spans fail for even/odd sibling views until a lease covers every hole and excludes both writers, while indexed reads/writes hit only their logical elements; checked strided writes hit the expected disjoint addresses; zero-stride outputs and overlapping strides fail; only declared reductions accept multiple writers. Test both slice endpoints independently (aligned start/partial end and partial start/aligned end), reject every permutation moving packed axis 0, and cover permitted axes 1–3. Compile-time API assertions ensure the package exposes const slices/views only.
6. **mmap/no-scan:** synthetic granularity/delta arithmetic plus actual POSIX/Windows mappings. Test page boundaries, mid-page data start, non-page-rounded length, empty shard, teardown, and sampled bytes after open. Instrumented reads distinguish zero intentional payload reads from capped incidental read-ahead overlap. `MappedAccessGuard` must remain no-access through all parsing/mapping/bookkeeping until `openPackage` returns; an injected internal payload dereference fails the test.
7. **Split/architecture/identity:** reordered paths, metadata-only nonzero shard, count one, missing/duplicate index, wrong path count, inconsistent totals, cross-shard duplicates, and cleanup. Require string `general.architecture` on logical shard zero and matching repetitions. Golden Qwen metadata uses `qwen4moe` plus `w16.qwen4moe.semantics_version=1`; missing/wrong-type/unsupported values fail model binding. Commodity GGUF without a manifest loads as `structural_only`; supplying a manifest yields only `manifest_supplied`; only explicit digest verification yields `digests_verified`.
8. **Memory/state planning:** handcrafted in-place SSA versions with an old-version reader after the candidate write, readers on two device streams, write-after-write hazards, and assertions that explicit event/wait edges precede every write. The `s1=f(s0); y=g(s0,s1)` case must retain the valid graph but allocate distinct `s1` storage instead of creating an edge cycle. Test unique-write versus COW on shared state, persistent next-state roots surviving temporary last uses, and reclamation versus execution dependencies. Sealed KV/checkpoint blocks are shared read-only across sequence tables while duplicate writable ownership fails. QSA admission tests cross compressed-key/group/tail growth boundaries and include private checkpoint/fork copies. A counting allocator proves zero allocations after execution initialization.

### Differential and metamorphic tests

- Compare w16 metadata/tensor-info offsets and sizes with the pinned ggml reader for the mutually supported nonnested-array fixtures. Nested-array golden tests follow the GGUF specification directly and are not expected to be accepted by a reader that lacks nested arrays.
- Generate random valid canonical tensors, compare byte sizes/strides against ggml for representable shapes, then vary shard boundaries and info order. Lookup values and total logical bytes must be invariant, and no concatenated allocation may appear.
- Generate random shapes/strides and compare offsets/spans with a `u128` test oracle. For every generated valid view, all legal coordinates are in bounds and one-past-last/out-of-range coordinates fail.
- Generate random DAGs/live intervals. Verify placement alignment, arena bounds, and the interval-overlap property after every plan, independent of the placement algorithm.
- Upload/download small BF16 and quantized byte fixtures through an instrumented transfer backend. Exact payload bytes and order must survive; transfer counts must equal plan entries, and staging cannot be reused before its fence.

### Fuzz campaign

Fuzz the in-memory parser and shape/layout APIs with bounded inputs and the production limits:

- arbitrary bytes plus structured mutations of counts, type codes, string lengths, array depth, rank, dimensions, offsets, and alignment;
- truncation at every field and every payload extent;
- split sets with missing, repeated, reordered, and contradictory metadata;
- allocation-failure injection at every package/planner allocation;
- random valid files with payload bytes omitted from the fuzz corpus and supplied by a sparse/test source.

Required properties are termination within input/node budgets, no panic/overflow/out-of-bounds access, no unbounded allocation, complete cleanup, and a stable error category. Any accepted in-memory fixture must produce the same `TensorInfo` through the file reader. Corpus minimization retains regressions for `u64`/`usize` boundaries, mapping deltas, nested arrays, block divisibility, and overlaps.

All normal and fuzz tests run under Zig 0.17.1 debug, safe, and fast test builds. Fast-mode correctness is required before recording fast-mode benchmark numbers.

## 15. Performance and allocation gates

Performance is measured on named hardware with model revision, shard layout, OS, page/allocation granularity, backend, and compiler options recorded. Establish a checked-in baseline before optimization; use repeated interleaved runs, median and spread. A median regression over 10% fails the dedicated performance worker unless a documented correctness/resource change rebaselines it. Tiny results are development-only, and full-model results are reported separately.

Mandatory mechanistic gates accompany timing:

1. **No payload scan:** during `openPackage`, `intentional_payload_read_bytes == 0`; `incidental_read_ahead_payload_bytes` is reported separately and bounded by the configured read-buffer overlap per shard. No hash/verification pass runs, and `MappedAccessGuard` proves no mapped payload dereference before return.
2. **Zero-copy CPU weights:** every nonempty CPU weight pointer equals `mapping_base + delta + relative_offset`; tensor-sized host allocation/copy count is zero. `LoadReport` separately reports logical tensor bytes and mapped virtual bytes. RSS/page-cache residency is sampled by the benchmark as a separate OS measurement and is never inferred from either value.
3. **Bounded metadata work:** bytes and nodes respect `LoadLimits`; time and arena bytes scale with metadata/tensor-info size, not logical weight bytes. A large sparse valid payload fixture must open without intentional payload reads or mapped accesses.
4. **No hot-path allocation:** a counting/failing allocator is installed around repeated tiny-Qwen prefill/decode steps after execution initialization; any general allocation fails the gate.
5. **No hidden transfer:** CPU execution performs no device transfer. A device model performs exactly the declared model-initialization transfer entries; steady-state decode has no weight upload or GPU-to-CPU fallback.
6. **Bounded memory:** mapped, owned host, device, scratch, KV/recurrent/QSA, private checkpoint/fork, and staging measurements match plan/admission reports within backend-documented allocation rounding. No full package-sized staging or concatenation allocation is allowed.
7. **Load benchmarks:** measure cold and warm metadata open for one- and multi-shard tiny fixtures and record full BF16 shard-open results on the acceptance worker. Benchmark wall time, intentional/incidental read bytes, page faults where available, arena/table bytes, logical tensor bytes, and mapping VA. Measure process RSS separately before/after open without attributing shared page cache as private tensor residency. Do not infer actual disk/network throughput from `mmap` return time.
8. **Core microbenchmarks:** shape/stride validation, name lookup, CPU view resolution, and graph-view resolution are checked for no allocation and tracked against baseline; these microbenchmarks never replace end-to-end tiny/full correctness.

## 16. Tiny-Qwen and full-BF16 validation stages

### Stage A: deterministic tiny architectural derivative

The fixture generator emits **directly as GGUF**, with floating weights in BF16 and integer buffers preserved exactly; there is no intermediate runtime model format. It is a local deterministic derivative of pinned source revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`, not an assumed official tiny repository. It:

- preserves at least one linear-attention layer and one full-attention layer, routed top-k MoE plus shared expert, required PLE/ngram families, tokenizer/chat-template behavior, and every required text tensor family;
- reduces layers, hidden/intermediate dimensions, expert count, and PLE/ngram capacities under explicit shape/head/divisibility checks;
- fixes RNG, casting, BF16 encoding, tensor order, alignment, and shard layout; writes `general.architecture="qwen4moe"` and `w16.qwen4moe.semantics_version:u32=1`; derives PLE multiplier/head-size/offset constants from the complete tiny config for every derivative, even with the original tokenizer, and preserves those I64/index/count payloads without BF16 casting;
- emits a manifest of config, tensor names/shapes/dtypes, GGUF shard/ranges, source/generator revisions, and per-tensor value hashes for validation only;
- emits a three-shard variant and an unsharded byte-equivalent variant without changing logical tensors;
- uses a pinned external Qwen reference for layerwise activations, logits, and greedy tokens; w16 output is never its own oracle.

Loader gates first prove complete required tensor coverage, exact shapes/dtypes, duplicate/missing detection, zero-copy BF16 views, and split/unsharded lookup equivalence. Operator/graph gates then cover every hybrid/MoE/PLE family, scalar/SIMD parity, recurrent boundaries, deterministic sparse routing, fixed logits, and greedy generation. Payload hashes are checked only by an explicit fixture-verification test, not ordinary `openPackage`.

### Stage B: reproducible offline full BF16 artifact

The full acceptance artifact is a reproducible offline GGUF conversion of the pinned real source revision above, with floating weights converted to BF16 and integer buffers preserved exactly. It writes `qwen4moe` plus the supported w16 semantics-version key. Runtime sees only the resulting GGUF package. Conversion is sharded as needed and never requires concatenating the result for loading.

Its manifest records for every tensor:

- source repository/revision, source file and source tensor identity;
- source and destination shape/dtype;
- every deterministic permutation/packing/split/transformation applied;
- GGUF shard, tensor name, dtype, shape, relative/absolute range;
- source-value and GGUF-value digests and the converter/toolchain revision;
- exact I64 preservation for PLE multiplier, head-size, and head-offset buffers, including element order and values;
- for the 128 source embedding parts, each part's numeric index/order and half-open source-axis-0 row interval. The source layout is `[rows, head_dim]` and concatenation is along source axis 0; after the declared transform to GGUF `[head_dim, rows]`, those same rows occupy GGUF dimension 1. Record both source-axis-0 and destination-GGUF-axis-1 intervals explicitly.

Conversion/explicit verification may read and hash the complete source and GGUF payloads. It must prove selected-source coverage, BF16 floating-value equivalence under only the declared cast/layout transformations, and bit-exact I64/other-integer equality. For the embedding concatenation, the 128 recorded numeric indices must appear in the declared order and their source-axis-0/GGUF-axis-1 intervals must be nonempty, contiguous in that order, nonoverlapping, and exactly cover the complete row range in both coordinate systems. For each source part, verification computes a complete digest over **every source value and every corresponding destination value** after the declared layout transform and requires an exact match (or an equivalent full-value proof). Sampling cannot establish M8 value identity. BF16 is never applied to integer buffers. Normal runtime load uses the manifest as provenance but does not redo those hashes.

Before execution, compute exact text-weight bytes from the GGUF tensor infos and report mapped/host/device weights, graph scratch, KV, BF16 activation/convolution histories, F32 delta-recurrent state, integer n-gram history, growing QSA compressed-key/group/tail capacity, private checkpoint/fork copies, staging, and free memory separately. The full profile validates all 40 hybrid linear/full-attention layers, 256 routed experts with top-8 routing plus shared expert, required PLE/ngram features, and the accepted text config. Optional vision and speculative-MTP payloads are not loaded or counted as supported.

Full acceptance runs on a separate worker in `digests_verified` state, never ordinary CI. It covers model open, split lookup, explicit value verification (including exact I64 PLE values and all 128 embedding source-order/row-interval mappings), fixed-prompt layerwise/logit/greedy comparison with the pinned native-BF16 reference, hybrid-state boundaries, MoE routing, QSA/fork admission, and peak memory. A slow CPU run can establish correctness; performance claims require named suitable GPU hardware. The configured 1,048,576-position value is not a supported-context claim until independently tested.

## 17. Delivery milestones

| Milestone | Deliverables | Exit gate |
|---|---|---|
| T0: source and contract pin | Pinned GGUF/ggml/split references, public types, limits, diagnostic schema, independent fixture writer | Format claim review complete; table values and tiny manifest specification have golden fixtures; no execution feature implied by storage support |
| T1: tensor core | Checked arithmetic, DType traits, Shape, strides/spans, const/mutable views, owned buffers | Full dtype table conformance; shape/view properties and guard-byte tests pass in debug/safe/fast; views allocate nothing |
| T2: GGUF syntax | Bounded reader, all v3 metadata values, tensor infos, alignment/range/overlap checks, error cleanup | Golden/truncation/malformed/differential/fuzz gates pass; valid gaps/unordered infos work; overflows never reach allocation/pointer code |
| T3: mapped packages | POSIX/Windows read-only mapping, page delta, split package index, load reports | Zero-copy/no-payload-read/no-concatenation gates pass; shard failure cleanup and actual mapping tests pass; mapped values match sampled positional reads |
| T4: transfer and graph memory | Explicit CPU/device residency, bounded staging/fences, liveness/alias/workspace planner, execution leases | Random-DAG placement proofs, zero-hot-path-allocation, transfer-byte parity, cancellation/fence, and memory-budget tests pass |
| T5: tiny BF16 CPU | Complete tiny-Qwen BF16 weight binding, scalar CPU path, runtime-selected SIMD | Every tiny tensor family and layer type matches the external reference; unsharded/split logits and greedy tokens match; performance/allocation gates pass |
| T6: tiny BF16 GPU | Explicit CUDA then ROCm model uploads and execution using the same package/plans | Tiny CPU/GPU differential and end-to-end tests pass for every enabled op; no fallback; source/scratch/KV/state survive until device fences |
| T7: full BF16 acceptance | Reproducible offline pinned conversion + provenance manifest, full sharded load and text execution | All Stage B correctness/memory requirements pass on the designated worker; verification hashes remain outside normal load; publish repeated results with exact hardware/config |
| T8: measured quant expansion | Opt-in quantized kernels and any explicit repacking, one dtype/backend at a time | Sizing is already exact; each new kernel has independent dequantization/value vectors, graph guards, tiny differential tests, and benchmarks; BF16 results are unchanged |

T1–T5 feed the parent tensor/core and first-inference milestones; T6 feeds GPU acceptance; T7 is the separate full-real acceptance. T8 cannot be used to claim completion of the BF16 target.

## 18. Final implementation checklist

- [ ] GGUF v3 little-endian fields are byte-decoded; no struct overlay or guessed big-endian support.
- [ ] Metadata arrays, strings, tensor infos, and split counts are bounded and checked before allocation.
- [ ] `general.alignment` defaults to 32 and supports every policy-accepted multiple of 8.
- [ ] `data_start`, relative/absolute offsets, byte sizes, mappings, and views use checked arithmetic.
- [ ] Block rows are divisible; BF16 is exactly 2 bytes/value; quant sizes come only from audited traits.
- [ ] Nonempty tensor intervals are in-file and nonoverlapping; infos need not be tightly packed.
- [ ] mmap offsets use OS granularity, mappings are read-only, and mapped views are const and zero-copy.
- [ ] Split files retain independent mappings and are never concatenated.
- [ ] Normal load performs no full-file scan, hash, prefault, dequantization, or repacking.
- [ ] Every allocation has an explicit owner/ledger; per-op execution allocates nothing.
- [ ] CPU/device residency and every transfer are explicit; unsupported GPU ops never fall back silently.
- [ ] Writable views are exclusive and nonoverlapping; block slices align both endpoints and packed axis 0 is never permuted.
- [ ] In-place SSA reuse follows all old-version readers with explicit cross-stream dependencies; shared writes use COW and final next-state outputs are persistent roots.
- [ ] Sealed read-only KV/checkpoint blocks may be shared, while writable ownership stays unique; admission includes QSA growth and private checkpoint/fork copies.
- [ ] Tiny direct-GGUF and full converted validation keep floating weights BF16 and integer buffers exact, with distinct provenance-rich stages.
