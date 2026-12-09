# Ranset Sequence & ML Dataset Extension (`SEQ1`) Specification

**Status:** Normative Specification & Defensive Prior-Art Disclosure (v1.0)
**License:** [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) (specification text and tables are dedicated to the public domain as royalty-free prior art to encourage independent implementations; reference implementation code remains under Apache License 2.0, see [LICENSE](../LICENSE)).
**Base Specification:** [SPEC.md](SPEC.md) (Ranset `.rwt` v1)

## 1. Overview & Goals

The `SEQ1` extension unifies **intra-frame image sequences** (sprite flipbooks, screen/UI recordings, medical/scientific image stacks) and **single-file machine learning (ML) image datasets** inside a standard `.rwt` v1 container without inter-frame motion compensation, without requiring a separate box-based container format, and without breaking existing v1 single-image decoders.

1. **Strict v1 Backward Compatibility:** A `.rwt` file carrying a `SEQ1` extension remains a valid v1 `.rwt` image. Existing v1 decoders that ignore unknown header flags and unknown chunk/edge types decode Frame 0 (the primary/poster image) directly via Chunk Directory indices `0 .. total_tiles_0 - 1`.
2. **1-RTT HTTP `206 Partial Content` & `mmap` Random Access:** Placing the `SEQ` chunk first in the payload region (prefix placement) allows remote clients to fetch the 64-byte header, directory tables, and the entire `SEQ1` index in a single HTTP Range request, then jump in $O(1)$ to any frame, ROI tile subset, or 1/2–1/8 wavelet proxy.
3. **Zero-Copy Cross-Frame Tile Deduplication:** Because every frame's tile grid is expressed through DAG chunk references, unchanged tiles across frames (e.g., static UI regions, fixed-background VFX, repeated dataset patches) reference an existing `RWT_CHUNK_TILE` `chunk_id` with zero duplicated payload bytes.
4. **Native ML Tensor Metadata:** Introduces `RWT_META_TENSOR` (`5`) for 16-byte-aligned N-dimensional tensors (bounding boxes, segmentation masks, embeddings, camera intrinsics, class labels) attached either globally to the sequence or per frame.

## 2. Container-Level Integration (v1 Compatible)

All multi-byte integers are **little-endian**. `SEQ1` allocates the following extension identifiers in the v1 namespaces:

| Namespace | Constant | Value | Meaning |
| --- | --- | --- | --- |
| File Header `flags` | `RWT_FLAG_HAS_SEQ` | `0x0004` | Indicates the container includes a `SEQ1` index chunk. |
| `chunk_type` | `RWT_CHUNK_SEQ` | `6` | Chunk payload contains a `SEQ1` header and frame index tables. |
| `edge_type` | `RWT_EDGE_SEQ` | `6` | Directed edge from `RWT_CHUNK_ROOT` (`0`) to the `RWT_CHUNK_SEQ` chunk (`param = 0`). |
| `RWT_EDGE_META` `param` | `RWT_META_TENSOR` | `5` | 16-byte-aligned N-D tensor metadata payload. |

### 2.1 Backward-Compatibility Rules for Frame 0

To guarantee that v1-only decoders seamlessly decode Frame 0:
1. The File Header `width`, `height`, `tile_size`, `channels`, `bit_depth`, `wavelet_type`, `wavelet_levels`, `quality`, and `flags` (bits `0..1`) MUST describe Frame 0.
2. Frame 0's `total_tiles_0` tile chunks MUST occupy Chunk Directory indices `0 .. total_tiles_0 - 1` in row-major order, with `RWT_EDGE_TILE_GRID` edges from `RWT_CHUNK_ROOT` (`0`).
3. Exactly one `RWT_EDGE_SEQ` edge (`src_chunk_id = 0`, `dst_chunk_id = seq_chunk_id`, `edge_type = 6`, `param = 0`) MUST exist when `RWT_FLAG_HAS_SEQ` is set.
4. Additional frames (`k >= 1`) store their unique `RWT_CHUNK_TILE` chunks in Chunk Directory indices `>= total_tiles_0`, and their tile-grid mappings are recorded via contiguous `RWT_EDGE_TILE_GRID` edges starting at `entries[k].first_edge_idx` whose `src_chunk_id` is `entries[k].root_chunk_id`.

## 3. `SEQ1` Chunk Binary Layout

The `RWT_CHUNK_SEQ` payload consists of:
1. `rwt_seq_header_t` (64 bytes, fixed)
2. `rwt_seq_frame_entry_t[frame_count]` (24 bytes each, fixed)
3. `rwt_seq_frame_desc_t[desc_count]` (32 bytes each, fixed; present when `desc_count > 0`)

### 3.1 `rwt_seq_header_t` (64 bytes)

| Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0` | 4 | `u8[4]` | `magic` | MUST be `0x53, 0x45, 0x51, 0x31` (`"SEQ1"`). |
| `4` | 2 | `u16` | `version` | Extension version. MUST be `1`. |
| `6` | 2 | `u16` | `seq_flags` | Bit `0` (`0x0001`): `RWT_SEQ_FLAG_LOOP`; Bit `1` (`0x0002`): `RWT_SEQ_FLAG_UNORDERED` (ML dataset); Bit `2` (`0x0004`): `RWT_SEQ_FLAG_HETEROGENEOUS` (per-frame dimensions/format via `desc` table); Bit `3` (`0x0008`): `RWT_SEQ_FLAG_DEDUP_TILES` (cross-frame tile sharing active). |
| `8` | 4 | `u32` | `frame_count` | Number of frames/items (`>= 1`). |
| `12` | 4 | `u32` | `fps_num` | Frame rate numerator (`0` for unordered ML datasets). |
| `16` | 4 | `u32` | `fps_den` | Frame rate denominator (`1` if `fps_num == 0`, MUST be `> 0`). |
| `20` | 4 | `u32` | `timescale` | Ticks per second for `pts_ticks` (`0` if `pts_ticks` is an opaque item ID). |
| `24` | 4 | `u32` | `desc_count` | Number of `rwt_seq_frame_desc_t` entries (`0` if all frames share File Header geometry/format; otherwise `frame_count`). |
| `28` | 4 | `u32` | `reserved0` | MUST be `0`. |
| `32` | 8 | `u64` | `entries_off` | Byte offset from start of `SEQ1` payload to `rwt_seq_frame_entry_t[]` (`64`). |
| `40` | 8 | `u64` | `descs_off` | Byte offset from start of `SEQ1` payload to `rwt_seq_frame_desc_t[]` (`64 + frame_count * 24` when `desc_count > 0`, else `0`). |
| `48` | 8 | `u64` | `total_duration` | Total sequence duration in `timescale` ticks (`0` for unordered datasets). |
| `56` | 4 | `u32` | `seq_crc32` | IEEE CRC-32 over `SEQ1` header bytes `[0, 56)` (the full chunk is also covered by its Chunk Directory `crc32`). |
| `60` | 4 | `u32` | `reserved1` | MUST be `0`. |

### 3.2 `rwt_seq_frame_entry_t` (24 bytes)

| Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0` | 4 | `u32` | `root_chunk_id` | Logical DAG root ID for frame `k` (`0` = `RWT_CHUNK_ROOT` for Frame 0; unique non-zero IDs for `k >= 1`). |
| `4` | 4 | `u32` | `first_edge_idx` | Starting index in the container's DAG Edge Table for frame `k`'s `RWT_EDGE_TILE_GRID` edges (enables $O(1)$ tile lookup without scanning the Edge Table). |
| `8` | 8 | `u64` | `pts_ticks` | Presentation timestamp in `timescale` ticks, or monotonically/uniquely assigned dataset sample ID when `RWT_SEQ_FLAG_UNORDERED` is set. |
| `16` | 4 | `u32` | `edge_count` | Number of contiguous `RWT_EDGE_TILE_GRID` edges starting at `first_edge_idx` (MUST equal `tiles_x * tiles_y` for frame `k`). |
| `20` | 4 | `u32` | `frame_flags` | Bit `0` (`0x0001`): `RWT_FRAME_FLAG_INTRA` (always `1` in `SEQ1`); Bit `1` (`0x0002`): `RWT_FRAME_FLAG_HAS_META` (auxiliary/tensor edges exist with `src_chunk_id == root_chunk_id`); Bit `2` (`0x0004`): `RWT_FRAME_FLAG_SHARED_TILES` (at least one tile edge reuses a `dst_chunk_id` from an earlier frame). |

### 3.3 `rwt_seq_frame_desc_t` (32 bytes)

Present when `RWT_SEQ_FLAG_HETEROGENEOUS` is set (`desc_count == frame_count`), allowing ML datasets or mixed-resolution sequences to pack arbitrarily sized images, bit depths, or channel counts into a single `.rwt` archive:

| Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0` | 4 | `u32` | `width` | Frame width in pixels (`> 0`). |
| `4` | 4 | `u32` | `height` | Frame height in pixels (`> 0`). |
| `8` | 2 | `u16` | `tile_size` | Frame tile size (`1..512`). |
| `10` | 2 | `u16` | `flags` | Same semantics as File Header `flags` (`bit0 = LOSSLESS`, `bit1 = FLOAT`). |
| `12` | 1 | `u8` | `channels` | `1`, `3`, or `4`. |
| `13` | 1 | `u8` | `bit_depth` | `8`, `10`, `12`, or `16` (`16` required if `FLOAT`). |
| `14` | 1 | `u8` | `wavelet_type` | `0` = 5/3, `1` = 9/7. |
| `15` | 1 | `u8` | `wavelet_levels` | `1..5`. |
| `16` | 1 | `u8` | `quality` | `1..100`. |
| `17` | 3 | `u8[3]` | `reserved0` | MUST be `0`. |
| `20` | 4 | `u32` | `meta_first_edge` | Optional starting index in the DAG Edge Table for frame-scoped auxiliary/tensor edges (`0xFFFFFFFF` if none). |
| `24` | 4 | `u32` | `meta_edge_count` | Number of frame-scoped auxiliary/tensor edges (`0` if none). |
| `28` | 4 | `u32` | `reserved1` | MUST be `0`. |

When `desc_count == 0`, every frame `k` inherits `(width, height, tile_size, flags & 0x0003, channels, bit_depth, wavelet_type, wavelet_levels, quality)` from the File Header.

## 4. `RWT_META_TENSOR` (`param = 5`) Payload Layout

To support zero-copy ML data loading (labels, bounding boxes, dense masks, embeddings, poses) without JSON/Protobuf parsing, any `RWT_CHUNK_META` linked by an edge with `edge_type = RWT_EDGE_META` (`4`) and `param = RWT_META_TENSOR` (`5`) carries a 16-byte-aligned N-dimensional tensor payload:

| Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0` | 4 | `u8[4]` | `magic` | MUST be `"RWTN"` (`0x52, 0x57, 0x54, 0x4E`). |
| `4` | 1 | `u8` | `dtype` | `0=u8`, `1=i8`, `2=u16`, `3=i16`, `4=u32`, `5=i32`, `6=i64`, `7=f16`, `8=bf16`, `9=f32`, `10=f64`. |
| `5` | 1 | `u8` | `ndim` | Number of dimensions (`0..8`; `0` = scalar). |
| `6` | 2 | `u16` | `name_len` | Byte length of optional UTF-8 tensor name (not NUL-terminated). |
| `8` | 8 | `u64` | `data_off` | Byte offset from start of tensor payload to raw tensor data. MUST be a multiple of `16`. |
| `16` | `ndim * 4` | `u32[ndim]` | `shape` | Row-major (C-contiguous) dimension sizes. |
| `16 + ndim*4` | `name_len` | `u8[name_len]` | `name` | Optional UTF-8 key (e.g., `"boxes"`, `"label"`, `"intrinsics"`). |
| `...` | pad | `u8[]` | `pad` | Zero padding up to `data_off = align16(16 + ndim * 4 + name_len)`. |
| `data_off` | `prod(shape) * elem_bytes` | raw | `data` | Little-endian C-contiguous tensor elements. |

Because every chunk payload in `.rwt` is 64-byte aligned, `data_off % 16 == 0` guarantees that `data` is at least 16-byte aligned in `mmap`'d memory for direct SIMD, PyTorch/NumPy (`frombuffer`), or GPU buffer upload without copying.

## 5. Prefix `SEQ` Placement for 1-RTT HTTP Range `206` Streaming

In standard v1 packing, auxiliary chunks are placed after tile payloads. For `SEQ1` archives intended for remote object storage (S3/GCS/CDN), encoders SHOULD use **prefix `SEQ` placement**:

```
[0 .. 63]                File Header (64 B)
[64 .. chunk_end]        Chunk Directory (chunk_count * 24 B)
[chunk_end .. edge_end]  DAG Edge Table (edge_count * 12 B)
[align64(edge_end)]      RWT_CHUNK_SEQ Payload (64-byte aligned, FIRST payload)
[align64(seq_end)]       Frame 0 Tiles (Hilbert physical order)
[...]                    Frame 1..N-1 Unique Tiles (Hilbert order per frame)
[...]                    Auxiliary / Tensor Chunks
```

With prefix placement, a remote reader issues a single HTTP `Range: bytes=0-65535` (or sized to `payload_off + seq_payload_size`) request to obtain the File Header, Chunk Directory, DAG Edge Table, and `SEQ1` index in **1 RTT**. Subsequent frame, ROI, or thumbnail fetches issue coalesced byte-range requests directly against the Hilbert-ordered tile payloads.

## 6. Zero-Copy Cross-Frame DAG Tile Deduplication Rules

An encoder MAY deduplicate identical tiles across frames by hashing each encoded tile payload (or raw tile pixels before encoding) and pointing later frames' `RWT_EDGE_TILE_GRID` edges to an existing `RWT_CHUNK_TILE` `chunk_id`.

A conforming `SEQ1` decoder MUST enforce the following safety invariants whenever a `TILE` chunk is shared across frames:

1. **Format Compatibility Match:** A shared `TILE` chunk referenced by frame `k` MUST have been encoded with identical `(channels, bit_depth, is_float)` as frame `k` (in addition to the standard per-tile `tile_w == expected_w` and `tile_h == expected_h` check). If `channels`, `bit_depth`, or `is_float` differs, the decoder MUST reject the frame with `RWT_ERR_CORRUPT`.
2. **Single CRC-32 Verification:** Each unique `chunk_id` has a single Chunk Directory entry and a single `crc32`. Decoders MAY cache CRC-32 verification status (and/or decoded tile pixels) keyed by `chunk_id`, verifying each physical chunk payload at most once across the entire sequence.
3. **Acyclicity & Immutability:** `RWT_EDGE_TILE_GRID` edges MUST terminate at `RWT_CHUNK_TILE` chunks (leaf nodes), guaranteeing the container graph remains a strict DAG.

## 7. Security & Conformance Requirements (`SEQ1`)

In addition to all v1 rules in [SPEC.md](SPEC.md), a conforming `SEQ1` decoder MUST reject:
- `SEQ1` chunk smaller than 64 bytes, bad magic (`!= "SEQ1"` → `RWT_ERR_BAD_MAGIC`), `version != 1` (`RWT_ERR_UNSUPPORTED`), or `seq_crc32` / chunk `crc32` mismatch (`RWT_ERR_CRC_MISMATCH`).
- `frame_count == 0`, `fps_den == 0`, non-zero `reserved0` or `reserved1` in `rwt_seq_header_t`, `desc_count` not in `{0, frame_count}`, or `RWT_SEQ_FLAG_HETEROGENEOUS` set with `desc_count != frame_count`.
- `entries_off < 64`, `descs_off < 64` (when `desc_count > 0`), either table out of bounds of the `SEQ1` chunk payload, or overlapping `entries` and `descs` regions.
- Any `first_edge_idx + edge_count > container.edge_count` (overflow-safe), `edge_count != tiles_x * tiles_y` for frame `k`, invalid `rwt_seq_frame_desc_t` fields (`wavelet_type > 1`, `wavelet_levels` outside `1..5`, `quality` outside `1..100`, non-zero `reserved0` or `reserved1`), or `meta_edge_count > 0` with `meta_first_edge + meta_edge_count > container.edge_count`.
- Any `RWT_META_TENSOR` with size `< 16`, bad magic (`!= "RWTN"` → `RWT_ERR_BAD_MAGIC`), unknown `dtype > 10`, `ndim > 8`, `data_off % 16 != 0`, `data_off < 16 + ndim * 4 + name_len`, or integer overflow in `prod(shape) * elem_bytes` exceeding `size - data_off`.

## 8. Reference C11 API (`include/ranset.h`, `src/seq.c`)

The reference implementation provides a zero-copy, allocation-free `mmap`-ready reader (`rwt_seq_view_t`) and parallel encoder/decoder API:

- `rwt_seq_encode(frames, frame_count, default_opts, seq_flags, fps_num, fps_den, out_buf, out_size)` — Encodes homogeneous sequences or heterogeneous ML datasets (`rwt_seq_frame_input_t[]`) with prefix `SEQ1` placement, optional cross-frame tile deduplication (`RWT_SEQ_FLAG_DEDUP_TILES`), per-frame scalar `u32` `"label"` `RWT_META_TENSOR` chunks (when `RWT_SEQ_FLAG_UNORDERED` is set or `label_id != 0`), and optional per-frame custom `aux_chunks` (such as arbitrary N-D `RWT_META_TENSOR` payloads from `rwt_seq_pack_tensor()`).
- `rwt_seq_open(buf, size, out_view)` — Validates the `.rwt` header, `RWT_EDGE_SEQ`, `SEQ1` chunk CRC-32, header CRC-32, table bounds, and cross-frame shared-tile format compatibility (`Section 6, rule 1`) into `rwt_seq_view_t` with zero persistent heap allocations.
- `rwt_seq_frame_info(view, frame_idx, out_desc)` — $O(1)$ query of frame geometry, codec parameters, and metadata edge range.
- `rwt_seq_find_frame_meta(view, frame_idx, edge_type, param, out_ptr, out_size)` — Zero-copy lookup of a frame-scoped metadata/auxiliary chunk by `(edge_type, param)` with bounds and CRC-32 verification (symmetric to `rwt_find_aux_chunk`).
- `rwt_seq_roi_ranges(view, frame_idx, roi, out_ranges, max_ranges, out_count)` — Computes physical file `(offset, size, chunk_index)` byte ranges for all tiles intersecting `roi` in `frame_idx` (works on both full containers and prefix-only views without dereferencing tile payloads), sorted by ascending physical offset for HTTP Range `206` coalescing via `rwt_merge_byte_ranges()`.
- `rwt_seq_decode_frame(view, frame_idx, opts, out_img)` — Full-frame decode into a newly allocated `rwt_image_t`.
- `rwt_seq_decode_region_into(view, frame_idx, roi, opts, dst_buf, dst_row_bytes)` — Arbitrary ROI partial decode directly into caller-owned memory (respecting `opts->threads`, `opts->deblock`, and `opts->verify_crc`).
- `rwt_seq_decode_scaled(view, frame_idx, downscale_shift, opts, out_img)` — Fast multi-resolution / thumbnail decode (`downscale_shift` in `0..5`).
- `rwt_seq_decode_region_scaled_into(view, frame_idx, roi, downscale_shift, opts, dst_buf, dst_row_bytes)` — Zero-malloc combined ROI + multi-resolution scaled decode (`downscale_shift` in `0..5`) directly into caller-owned memory with arbitrary row stride.
- `rwt_seq_decode_region_scaled(view, frame_idx, roi, downscale_shift, opts, out_img)` — Combined ROI + multi-resolution scaled decode (`downscale_shift` in `0..5`) into a newly allocated `rwt_image_t`, matching cropping `rwt_seq_decode_scaled()` bit-for-bit.
- `rwt_seq_validate_tensor(buf, size)` / `rwt_seq_parse_tensor(buf, size, out_view)` / `rwt_seq_pack_tensor(dtype, shape, ndim, name, data, data_size, out_buf, out_size)` — Validation, zero-copy parsing (`rwt_tensor_view_t`), and 16-byte-aligned packing of `RWT_META_TENSOR` (`"RWTN"`) payloads against Sections 4 and 7.

## 9. Defensive Prior-Art Disclosure Summary

This specification's text and tables are dedicated to the public domain under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) as defensive prior art (while reference implementation code remains under the Apache License, Version 2.0, see [LICENSE](../LICENSE)), covering the combination of:
1. A v1-backward-compatible multi-frame and ML dataset index chunk (`SEQ1`) embedded inside a flat 64-byte-header DAG image container where Frame 0 remains directly decodable by single-image v1 decoders.
2. Prefix placement of the sequence index chunk immediately following the Chunk Directory and DAG Edge Table, combined with per-frame 2D Hilbert-curve physical tile layout for 1-RTT HTTP `206 Partial Content` streaming and ROI fetching.
3. Zero-copy cross-frame tile deduplication via shared `RWT_CHUNK_TILE` DAG references constrained by `(channels, bit_depth, is_float)` compatibility and single-pass `chunk_id` CRC-32 verification.
4. Co-located 16-byte-aligned N-dimensional tensor metadata chunks (`RWT_META_TENSOR`) addressed via typed DAG edges (`RWT_EDGE_META`) for zero-copy `mmap` ML dataset loading.
