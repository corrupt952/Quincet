# Ranset Image Format (`.rwt`) Specification — Version 1

**Status:** Normative Specification (v1.0)
**License:** [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) (specification text and tables are dedicated to the public domain as royalty-free prior art to encourage independent implementations; reference implementation code remains under Apache License 2.0, see [LICENSE](../LICENSE)).

![Ranset (.rwt) Container & Codec Architecture](assets/architecture.svg)

## 1. Introduction & Design Principles

Ranset (`.rwt`) is a royalty-free, cache-friendly, SIMD-first image codec and zero-copy Directed Acyclic Graph (DAG) container designed around decode throughput and bounded computational complexity. Rather than trading serial entropy bottlenecks for marginal rate-distortion gains, Ranset guarantees independent tile decoding, fixed-memory working sets, and multi-lane parallel entropy coding across 8-bit, high-bit-depth (10/12/16-bit), and IEEE 754 `float16` imagery.

1. **Zero Serial Entropy Bottleneck:** Every coefficient stream uses a dual-mode 4-lane parallel entropy coder: 4-stream Canonical Huffman with `HybridUint` tokenization (`mode = 0x00`, `MAX_BITS = 11`, 4 KB LUT) or 4-lane Block Quotient-Remainder (`mode = 0x01`, 64-coefficient blocks, capped-unary `Q_MAX = 15`).
2. **Cache-Resident Independent Tiles:** Images are partitioned into independent tiles (`tile_size` in `1..512`, encoder default `256`). Tiles decode with zero cross-tile spatial dependency, yielding linear multi-core scaling and $O(1)$ Region-of-Interest (ROI) random access.
3. **Unified Lossless and Lossy Transform:** Uses reversible YCoCg-R color conversion and multi-level 2D lifting wavelets (integer Le Gall 5/3 for bit-exact lossless or fast lossy; floating-point CDF 9/7 for smooth lossy). Setting `quality = 100` (`qstep = 1`) with 5/3 guarantees exact bit-for-bit lossless reconstruction, including IEEE 754 `float16` special values.
4. **Zero-Copy, `mmap`-Friendly DAG Container:** Uses a fixed 64-byte header, a flat $O(1)$ Chunk Directory, a typed DAG Edge Table, and 64-byte-aligned chunk payloads written in 2D Hilbert-curve physical order for HTTP `206 Partial Content` spatial locality.

## 2. Conventions & Terminology

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHALL**, **SHALL NOT**, **SHOULD**, **SHOULD NOT**, **RECOMMENDED**, **MAY**, and **OPTIONAL** in this document are to be interpreted as described in RFC 2119.

All multi-byte integer fields in container headers, tables, tile headers, and entropy headers are stored in **little-endian** byte order (`u8`, `u16`, `u32`, `u64`). All variable-length bitstreams (`lane_data`, `extra_data`, `hdr_r_data`, `q_lane_data`) are packed **LSB-first**: the first bit written occupies bit 0 (the least significant bit) of the first byte, and subsequent bits fill upward toward bit 7 before advancing to the next byte. Unused trailing bits in the final byte of any bitstream MUST be zero.

Signed right shifts `x >> n` denote **arithmetic right shift** (equivalent to $\lfloor x / 2^n \rfloor$ in two's complement arithmetic). Integer division `a / b` on non-negative integers denotes floor division $\lfloor a / b \rfloor$; on signed integers (such as deblocking `diff / 3`), it denotes C truncation toward zero.

All CRC-32 checksums use the IEEE 802.3 polynomial `0xEDB88320` (reflected), initialized to `0xFFFFFFFF` and finalized by bitwise inversion (`~crc`). The CRC-32 of a 0-byte buffer is `0x00000000`.

## 3. Container Binary Layout (`.rwt`)

Conceptually, `.rwt` separates two orthogonal layers: **Layer 1 (Ranset DAG Container)** — the fixed 64-byte header frame, 24-byte Chunk Directory, 12-byte typed DAG Edge Table, 64-byte-aligned payloads, per-chunk CRC-32, and generic `META`/`RWT_META_TENSOR` storage — and **Layer 2 (Ranset Image Codec Profile)** — the image header parameters (`width`, `height`, `tile_size`, `channels`, `bit_depth`, `wavelet_*`, `quality`), `RWT_CHUNK_TILE` bitstreams (Sections 4–6), and 2D Hilbert tile placement (Section 3.4). Conforming container readers MUST preserve and ignore unknown chunk/edge types outside their profile so derivative formats and custom payloads can coexist in the same container without breaking v1 image decoders.

A `.rwt` file consists of four regions: a fixed 64-byte File Header, a Chunk Directory, a DAG Edge Table, and a 64-byte-aligned Payload Region.

### 3.1 File Header (64 bytes)

| Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0` | 4 | `u8[4]` | `magic` | MUST be `0x52, 0x57, 0x54, 0x31` (`"RWT1"`). |
| `4` | 2 | `u16` | `version` | Container version. MUST be `1` for this specification. |
| `6` | 2 | `u16` | `flags` | Bitmask: `0x0001` = `RWT_FLAG_LOSSLESS`, `0x0002` = `RWT_FLAG_FLOAT`, `0x0004` = `RWT_FLAG_HAS_SEQ` (see [SEQ_SPEC.md](SEQ_SPEC.md)). Other bits are reserved and SHOULD be `0` in v1. |
| `8` | 4 | `u32` | `width` | Image width in pixels. MUST be `> 0`. |
| `12` | 4 | `u32` | `height` | Image height in pixels. MUST be `> 0`. |
| `16` | 2 | `u16` | `tile_size` | Nominal square tile dimension. MUST be in `1..512` (encoders clamp to `64..512`, default `256`). |
| `18` | 1 | `u8` | `channels` | Channel count. MUST be `1` (Gray/Depth/Mask), `3` (RGB), or `4` (RGBA). |
| `19` | 1 | `u8` | `bit_depth` | Bits per sample. MUST be `8`, `10`, `12`, or `16`. If `RWT_FLAG_FLOAT` is set, MUST be `16`. |
| `20` | 1 | `u8` | `wavelet_type` | `0` = Le Gall 5/3, `1` = CDF 9/7. |
| `21` | 1 | `u8` | `wavelet_levels` | Decomposition levels (`1..5` for encoders, default `3`; decoder caps effective loop at `min(levels, 8)`). |
| `22` | 1 | `u8` | `quality` | Nominal encoder quality (`1..100`; `100` denotes lossless). Used by optional post-decode deblocking. |
| `23` | 1 | `u8` | `reserved0` | MUST be `0` on write; ignored on read. |
| `24` | 4 | `u32` | `chunk_count` | Number of entries in the Chunk Directory. |
| `28` | 4 | `u32` | `edge_count` | Number of entries in the DAG Edge Table. |
| `32` | 8 | `u64` | `chunk_table_off` | Byte offset from file start to Chunk Directory (`64` in canonical packing). |
| `40` | 8 | `u64` | `edge_table_off` | Byte offset from file start to DAG Edge Table (`64 + chunk_count * 24` in canonical packing). |
| `48` | 8 | `u64` | `payload_off` | Byte offset from file start to Payload Region (`align64(edge_table_off + edge_count * 12)` in canonical packing). |
| `56` | 4 | `u32` | `header_crc32` | IEEE CRC-32 computed over header bytes `[0, 56)`. |
| `60` | 4 | `u32` | `reserved1` | MUST be `0` on write; ignored on read. |

### 3.2 Chunk Directory (`chunk_count * 24` bytes)

Each entry in the Chunk Directory is 24 bytes:

| Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0` | 4 | `u32` | `chunk_id` | Unique non-zero chunk identifier (`1..total_tiles` for primary tiles; `total_tiles+1..` for auxiliary chunks). `0` is reserved for `RWT_CHUNK_ROOT`. |
| `4` | 2 | `u16` | `chunk_type` | `0=ROOT`, `1=TILE`, `2=META`, `3=ALPHA`, `4=DEPTH`, `5=OVERVIEW`, `6=SEQ` (see [SEQ_SPEC.md](SEQ_SPEC.md)). `0x0000..0x7FFF` reserved by this specification; `0x8000..0xFFFF` reserved for private/user-defined extensions. |
| `6` | 2 | `u16` | `flags` | Chunk-specific flags (`0` in v1). |
| `8` | 8 | `u64` | `payload_offset` | Byte offset of chunk payload relative to file offset `0`. |
| `16` | 4 | `u32` | `payload_size` | Payload length in bytes. |
| `20` | 4 | `u32` | `crc32` | IEEE CRC-32 over `[payload_offset, payload_offset + payload_size)`. |

For an image of dimensions `(width, height)` and `tile_size`, the tile grid has `tiles_x = ceil(width / tile_size)` columns and `tiles_y = ceil(height / tile_size)` rows, with `total_tiles = tiles_x * tiles_y`. Primary image tiles MUST occupy Chunk Directory indices `0 .. total_tiles - 1` in logical row-major order (`idx = gy * tiles_x + gx`), enabling $O(1)$ lookup without scanning the Edge Table.

### 3.3 DAG Edge Table (`edge_count * 12` bytes)

Each entry in the DAG Edge Table is 12 bytes and defines a directed typed relationship between chunks:

| Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0` | 4 | `u32` | `src_chunk_id` | Source chunk ID (`0` = `RWT_CHUNK_ROOT` for top-level edges). |
| `4` | 4 | `u32` | `dst_chunk_id` | Destination chunk ID referencing an entry in the Chunk Directory. |
| `8` | 2 | `u16` | `edge_type` | `1=TILE_GRID`, `2=ALPHA`, `3=DEPTH`, `4=META`, `5=OVERVIEW`, `6=SEQ` (see [SEQ_SPEC.md](SEQ_SPEC.md)). `0x0000..0x7FFF` reserved by this specification; `0x8000..0xFFFF` reserved for private/user-defined extensions. |
| `10` | 2 | `u16` | `param` | Edge-type-specific parameter (see below). |

Defined `param` values:
- `RWT_EDGE_TILE_GRID` (`1`): Low 16 bits of the row-major tile index (`(uint16_t)idx`).
- `RWT_EDGE_META` (`4`): `0 = RWT_META_EXIF`, `1 = RWT_META_ICC`, `2 = RWT_META_XMP`, `3 = RWT_META_GAINMAP`, `5 = RWT_META_TENSOR` (see [SEQ_SPEC.md](SEQ_SPEC.md)). `0x0000..0x7FFF` reserved by this specification; `0x8000..0xFFFF` reserved for private/user-defined metadata parameters.
- `RWT_EDGE_DEPTH` (`3`): `0 = RWT_DEPTH_PRIMARY`, `1 = RWT_DEPTH_CONFIDENCE`, `2 = RWT_DEPTH_MASK` (payload MAY be a nested `.rwt` image).
- `RWT_EDGE_OVERVIEW` (`5`): Overview downscale factor (payload MAY be a nested `.rwt` image).

When looking up an auxiliary chunk by `(edge_type, param)`, decoders search the Edge Table in reverse order (last-wins) and verify the target chunk's `crc32`.

### 3.4 Alignment & Hilbert-Curve Physical Tile Ordering

In canonical container packing (`rwt_container_pack`), every chunk payload begins at a 64-byte-aligned file offset `align64(v) = (v + 63) & ~63`, and all alignment padding bytes between tables and payloads MUST be zero-filled.

When `total_tiles > 1`, `total_tiles <= chunk_count`, and Chunk Directory entries `0 .. total_tiles - 1` all have `chunk_type == RWT_CHUNK_TILE`, the encoder writes the physical payloads of those tiles in ascending 2D Hilbert-curve order while preserving row-major order in the Chunk Directory. Let `m = max(tiles_x, tiles_y)` and let `hdim` be the smallest power of two $\ge m$ (capped at $2^{15} = 32768$). For tile `idx` at grid coordinates `(x = idx % tiles_x, y = idx / tiles_x)`, its Hilbert key `d` is computed by `hilbert_xy2d(hdim, x, y)`:

```c
uint64_t hilbert_xy2d(uint32_t n, uint32_t x, uint32_t y) {
    uint64_t d = 0;
    for (uint32_t s = n >> 1; s > 0; s >>= 1) {
        uint32_t rx = (x & s) != 0;
        uint32_t ry = (y & s) != 0;
        d += (uint64_t)s * (uint64_t)s * ((3u * rx) ^ ry);
        if (ry == 0) {
            if (rx == 1) { x = (n - 1u) - x; y = (n - 1u) - y; }
            uint32_t t = x; x = y; y = t;
        }
    }
    return d;
}
```

If an `RWT_CHUNK_SEQ` chunk is present, canonical packing writes it first in the payload region (prefix placement, see [SEQ_SPEC.md](SEQ_SPEC.md) Section 5) before the Hilbert-ordered tile payloads. All other auxiliary chunks (`idx >= total_tiles`) are written after the tile payloads in directory order. Decoders MUST NOT assume physical ordering; they MUST always locate payloads via `chunks[idx].payload_offset`.

## 4. Tile Bitstream Format

For tile `(gx, gy)` with origin `(tx = gx * tile_size, ty = gy * tile_size)`, its expected dimensions are `expected_w = min(tile_size, width - tx)` and `expected_h = min(tile_size, height - ty)`, with `npix = tw * th`.

### 4.1 Tile Header (12 bytes)

| Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0` | 2 | `u16` | `tile_w` | Tile width in pixels. MUST equal `expected_w` and be `> 0`. |
| `2` | 2 | `u16` | `tile_h` | Tile height in pixels. MUST equal `expected_h` and be `> 0`. |
| `4` | 2 | `u16` | `qstep_y` | Base quantization step for luma (`c=0`) and alpha (`c=3`). `<= 1` means no quantization. |
| `6` | 2 | `u16` | `qstep_c` | Base quantization step for chroma (`c=1, 2`). `<= 1` means no quantization. |
| `8` | 1 | `u8` | `levels` | Wavelet decomposition levels for this tile. |
| `9` | 1 | `u8` | `wavelet_type` | `0` = Le Gall 5/3, `1` = CDF 9/7. |
| `10` | 2 | `u16` | `tile_flags` | `0x0001` = `RWT_TILE_FLAG_PALETTE`, `0x0002` = `RWT_TILE_FLAG_SPLIT_HF`. |

### 4.2 Palette Bypass Mode (`tile_flags & 0x0001`)

When `RWT_TILE_FLAG_PALETTE` is set, color transform and wavelet synthesis are bypassed. Encoders MAY select palette mode whenever a tile contains at most `RWT_PALETTE_MAX = 64` unique pixel values. Immediately following the 12-byte tile header, the payload contains:

1. `pal_count` (`u8`): Number of palette entries. MUST be in `1..64`.
2. `palette`: `pal_count * channels * sample_bytes` bytes (`sample_bytes = 1` if `bit_depth == 8`, else `2` bytes little-endian per channel). Entries are stored in packed channel order (`[R, G, B(, A)]` or `[Y]`). For `RWT_FLAG_FLOAT`, palette entries store raw IEEE 754 `binary16` bit patterns directly.
3. `sz_idx` (`u32`): Byte length of the entropy-coded delta index stream. MUST satisfy `pos + sz_idx <= tile_size_bytes`.
4. `idx_stream` (`sz_idx` bytes): Encoded using the 16-bit coefficient entropy coder (`rwt_entropy_encode_coeffs`, supporting both `mode = 0x00` and `mode = 0x01`) for `npix` signed `int16_t` deltas, regardless of `bit_depth`.

Palette index reconstruction proceeds in row-major order with `prev_row_first = 0`. At the start of each row `y`, `prev = (y == 0) ? 0 : prev_row_first`. For each column `x` in `0..tw-1`:

```c
idx = prev + (int32_t)deltas[y * tw + x];
// Decoder MUST reject if idx < 0 || idx >= pal_count
if (x == 0) prev_row_first = idx;
prev = idx;
pixel(x, y) = palette[idx];
```

### 4.3 Standard Wavelet Tile & Split-HF (`(tile_flags & 0x0001) == 0`)

Let `ll_count = ll_w * ll_h` be the number of coefficients in the coarsest `LL` subband after `actual` decomposition levels (Section 5.3), and let `coarse_end = ((tw + 1) / 2) * ((th + 1) / 2)`. If `RWT_TILE_FLAG_SPLIT_HF` (`0x0002`) is set, the tile MUST satisfy `ll_count < coarse_end < npix`. Encoders set `RWT_TILE_FLAG_SPLIT_HF` when `levels >= 2`, `tw > 2`, `th > 2`, `ll_count < coarse_end < npix`, and the number of non-zero coefficients in the luma (`c = 0`) Fine HF band (`linear[coarse_end .. npix - 1]`) is at least `max(128, (npix - coarse_end) / 32)`.

Immediately after the 12-byte tile header, the `channels` planes (`c = 0 .. channels - 1`) are stored sequentially. Each plane record has the layout:

- **Unified HF (`SPLIT_HF == 0`):** `sz_ll (u32) | sz_hf (u32) | ll_stream (sz_ll B) | hf_stream (sz_hf B)`. `ll_stream` encodes `ll_count` coefficients; `hf_stream` encodes `npix - ll_count` coefficients.
- **Split HF (`SPLIT_HF == 1`):** `sz_ll (u32) | sz_chf (u32) | sz_fhf (u32) | ll_stream (sz_ll B) | chf_stream (sz_chf B) | fhf_stream (sz_fhf B)`. `ll_stream` encodes `ll_count` coefficients, `chf_stream` encodes `coarse_end - ll_count` coefficients (`lv >= 1`), and `fhf_stream` encodes `npix - coarse_end` coefficients (`lv == 0`).

For `bit_depth == 8`, all plane streams use the `int16_t` entropy format (`mode = 0x00` 48-symbol `Huff4+H` or `mode = 0x01` `Block Q-R`). For `bit_depth > 8` (`10, 12, 16`), all plane streams use the `int32_t` entropy format (`mode = 0x00` 66-symbol HBD `Huff4+H`).

## 5. Transform Pipeline

On encode, each wavelet tile executes: (1) FP16 bijection (if `RWT_FLAG_FLOAT`), (2) forward YCoCg-R, (3) forward 2D wavelet per plane, (4) quantization (if `qstep > 1`), (5) LL MED prediction and subband packing, (6) entropy encoding. On decode, these steps are executed in exact reverse order.

### 5.1 Order-Preserving `float16 <-> uint16` Bijection

When `RWT_FLAG_FLOAT` (`0x0002`) is set (`bit_depth == 16`), each raw IEEE 754 `binary16` sample `h` (`uint16_t`) is mapped to a monotonically ordered unsigned 16-bit integer `u` before color conversion, and mapped back after inverse color conversion:

```c
uint16_t f16_to_ordered_u16(uint16_t h) {
    uint16_t mask = (uint16_t)(-(int16_t)(h >> 15)) | 0x8000u;
    return (uint16_t)(h ^ mask);
}

uint16_t ordered_u16_to_f16(uint16_t u) {
    uint16_t mask = (uint16_t)(((u >> 15) - 1u) | 0x8000u);
    return (uint16_t)(u ^ mask);
}
```

Positive values (including `+0.0 -> 0x8000`) map monotonically to `[0x8000, 0xFFFF]` and negative values (including `-0.0 -> 0x7FFF`) map monotonically to `[0x0000, 0x7FFF]`. Because this is a bijection on all 65,536 bit patterns, lossless mode (`qstep_y <= 1 && qstep_c <= 1`) preserves `±0.0`, subnormals, `±Inf`, and all `NaN` payloads bit-identically.

In lossy float16 mode (`RWT_FLAG_FLOAT` set and `!(qstep_y <= 1 && qstep_c <= 1)`), the decoder MUST clamp reconstructed ordered `uint16` samples to `[0x0400, 0xFBFF]` (exact finite `binary16` range `[-65504.0, +65504.0]`) before applying `ordered_u16_to_f16`, preventing quantization ringing from producing `±Inf` or `NaN`. In lossless float16 mode, samples are clamped to `[0, 0xFFFF]`. In integer HBD modes (`bit_depth` in `{10, 12, 16}`, `is_float == 0`), samples are clamped to `[0, (1 << bit_depth) - 1]`.

### 5.2 Reversible YCoCg-R Color Transform

For `channels == 1`, samples pass through unchanged to plane `0` (`Y`). For `channels == 3` or `4`, `(R, G, B)` are transformed in integer arithmetic (`int16_t` for 8-bit, `int32_t` for HBD/FP16), and alpha (`channels == 4`) passes through unchanged to plane `3`:

**Forward:**
```c
Co = R - B;
t  = B + (Co >> 1);
Cg = G - t;
Y  = t + (Cg >> 1);
```

**Inverse:**
```c
t = Y - (Cg >> 1);
G = Cg + t;
B = t - (Co >> 1);
R = B + Co;
```

For 8-bit images, reconstructed `(R, G, B[, A])` are clamped to `[0, 255]`. If `channels == 4` and no alpha plane is provided internally, alpha defaults to `255` (8-bit) or `max_val` (HBD/FP16).

### 5.3 Multi-Level 2D Lifting Wavelets

If `tw <= 1 || th <= 1 || levels == 0`, the 2D wavelet transform is a no-op (`actual = 0`). Otherwise, let `w_0 = tw`, `h_0 = th`. For `lv = 0, 1, ..., min(levels, 8) - 1`: if `w_lv <= 1 && h_lv <= 1`, stop; otherwise record `(ws[lv], hs[lv]) = (w_lv, h_lv)`, set `w_{lv+1} = (w_lv + 1) / 2`, `h_{lv+1} = (h_lv + 1) / 2`, and increment `actual`.

- **Forward 2D:** For `lv = 0` to `actual - 1`, apply the 1D forward transform to each of the `hs[lv]` rows of length `ws[lv]`, then to each of the `ws[lv]` columns of length `hs[lv]`.
- **Inverse 2D:** For `lv = actual - 1` down to `0`, apply the 1D inverse transform to each of the `ws[lv]` columns of length `hs[lv]`, then to each of the `hs[lv]` rows of length `ws[lv]`.

For any 1D vector `x[0 .. n-1]` with `n > 1`, let `n_low = (n + 1) / 2` and `n_high = n / 2`. Forward split assigns `low[i] = x[2*i]` (`0 <= i < n_low`) and `high[i] = x[2*i + 1]` (`0 <= i < n_high`). Symmetric boundary extension is defined identically for both 5/3 and 9/7:
- Predict step (`0 <= i < n_high`): `l0 = low[i]`, `l1 = (i + 1 < n_low) ? low[i + 1] : low[i]`.
- Update step (`0 <= i < n_low`): `h0 = (i > 0) ? high[i - 1] : high[0]`, `h1 = (i < n_high) ? high[i] : high[n_high - 1]`.

#### Le Gall 5/3 Integer Lifting (`wavelet_type == 0`)

- **Forward:**
  1. Predict (`0 <= i < n_high`): `high[i] -= (l0 + l1) >> 1`
  2. Update (`0 <= i < n_low`): `low[i] += (h0 + h1 + 2) >> 2`
  3. Store `low[0..n_low-1]` followed by `high[0..n_high-1]`.
- **Inverse:**
  1. Undo Update (`0 <= i < n_low`): `low[i] -= (h0 + h1 + 2) >> 2`
  2. Undo Predict (`0 <= i < n_high`): `high[i] += (l0 + l1) >> 1`
  3. Interleave `x[2*i] = low[i]`, `x[2*i + 1] = high[i]`.

Intermediate sums `(l0 + l1)` and `(h0 + h1 + 2)` are evaluated without 16-bit overflow (e.g., `int32_t` or overflow-free `hadd` `(a & b) + ((a ^ b) >> 1)`).

#### CDF 9/7 Floating-Point Lifting (`wavelet_type == 1`)

The entire plane is converted to IEEE 754 `float32`, transformed across all `actual` levels in `float32`, and converted back to integers at the end using the exact 5 constants:

```c
CDF97_ALPHA = -1.586134342f
CDF97_BETA  = -0.052980118f
CDF97_GAMMA =  0.882911076f
CDF97_DELTA =  0.443506852f
CDF97_K     =  1.230174105f   /* inv_k = 1.0f / CDF97_K */
```

- **Forward 1D:** Split `low`/`high`; then `high[i] += ALPHA * (l0 + l1)`; `low[i] += BETA * (h0 + h1)`; `high[i] += GAMMA * (l0 + l1)`; `low[i] += DELTA * (h0 + h1)`; scale `out[i] = low[i] * inv_k` and `out[n_low + i] = high[i] * K`.
- **Inverse 1D:** Scale `low[i] = in[i] * K` and `high[i] = in[n_low + i] * inv_k`; then `low[i] -= DELTA * (h0 + h1)`; `high[i] -= GAMMA * (l0 + l1)`; `low[i] -= BETA * (h0 + h1)`; `high[i] -= ALPHA * (l0 + l1)`; interleave.

**Float-to-Integer Rounding (Normative Difference):**
- **8-bit (`int16_t` path):** Rounds to nearest integer with ties-to-even (`lrintf` in default IEEE 754 rounding mode; equivalent to NEON `vcvtnq_s32_f32` and SSE2/AVX2 `cvtps_epi32`), clamped to `[-32768, 32767]`.
- **HBD/FP16 (`int32_t` path):** Clamps `v` to `[-2147483520.0f, +2147483520.0f]` and rounds half-away-from-zero: `(int32_t)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f))`.

*Reference API note:* In `include/ranset.h`, `rwt_wavelet_forward_2d`, `rwt_wavelet_inverse_2d`, `rwt_wavelet_forward_2d_i32`, and `rwt_wavelet_inverse_2d_i32` return `rwt_status_t` (`RWT_OK` on success, or `RWT_ERR_OOM` if heap scratch allocation fails for planes exceeding thread-local scratch capacity).

### 5.4 Quantization & Dequantization

If `base_qstep <= 1`, quantization and dequantization are skipped. Otherwise, for each level `lv = 0 .. actual - 1` and plane `channel` (`0=Y, 1=Co, 2=Cg, 3=A`), the subband step sizes are derived from exact inverse 2D synthesis L2-norm ratios:

| Level `lv` | 5/3 `s_lh_hl` | 5/3 `s_hh` | 9/7 `s_lh_hl` | 9/7 `s_hh` |
| --- | --- | --- | --- | --- |
| `0` | `1.000` | `1.445` | `1.000` | `1.942` |
| `1` | `0.652` | `1.127` | `0.506` | `1.045` |
| `2` | `0.356` | `0.655` | `0.242` | `0.486` |
| `>= 3` | `0.193` | `0.356` | `0.120` | `0.242` |

Channel norm multipliers are `ch_mult = 1.00` (`Y`, `A`), `2.45` (`Co`, `channel == 1`), and `2.00` (`Cg`, `channel == 2`). Subband steps are:

```c
q_lh_hl = max(1, (int32_t)((double)base_qstep * s_lh_hl * ch_mult + 0.5));
q_hh    = max(1, (int32_t)((double)base_qstep * s_hh    * ch_mult + 0.5));
```

For the coarsest `LL` subband, `ll_thresh = 32 * (1 << max(0, bit_depth - 8))`, and `q_ll = (base_qstep >= ll_thresh) ? 2 : 1`.

- **Uniform (`lv >= 1` and `LL`):**
  - Quantize: $q = \operatorname{sgn}(v) \cdot \lfloor (|v| + \lfloor Q / 2 \rfloor) / Q \rfloor$.
  - Dequantize: $\hat{v} = \operatorname{clamp}(q \cdot Q)$ (saturated to `[-32768, 32767]` for 8-bit `int16_t`, `[INT32_MIN, INT32_MAX]` for HBD `int32_t`).
- **Soft-Deadzone (`lv == 0`, bands `HL0`, `LH0`, `HH0`):**
  - Quantize: $q = \operatorname{sgn}(v) \cdot \lfloor (|v| + \lfloor Q / 4 \rfloor) / Q \rfloor$.
  - **Dequantize (Normative Precision Difference):**
    - **8-bit (`int16_t` path):** Clamp `Q = min(Q, 32767)`, set `bias = Q / 8` (Laplacian MMSE centroid offset), and compute $\hat{v} = \operatorname{clamp}_{[-32768, 32767]}(q \cdot Q + \operatorname{sgn}(q) \cdot \text{bias})$ where $\operatorname{sgn}(0) = 0$.
    - **HBD/FP16 (`int32_t` path):** Set `off = Q / 4` and compute $\hat{v} = q \cdot Q + \operatorname{sgn}(q) \cdot \text{off}$ where $\operatorname{sgn}(0) = 0$.

*Informative note (encoder quality mapping):* The reference encoder maps `quality` (`1..99`, `inv = (100 - quality) / 100.0`) to `qstep_y = qstep_c` via `round(clamp(1.5 + 16*inv + 75*inv^2, 2.0, 160.0))` for 8-bit, and `round(clamp((0.5 + 16*inv + 75*inv^2) * (1 << (bit_depth - 8)), 2.0, 40960.0))` for `bit_depth > 8`. Decoders MUST use `qstep_y` and `qstep_c` from the tile header rather than recomputing them from `quality` (except in optional deblocking, Section 5.6).

### 5.5 LL MED Prediction & Subband Packing Order

After quantization, a 2D wavelet plane is linearized into `linear[0 .. npix - 1]`:

1. **LL Subband (`[0, ll_w) x [0, ll_h)`):** Packed in row-major order with reversible JPEG-LS Median Edge Detector (MED) prediction:
   - `(0, 0)`: `pred = 0`
   - `y == 0, x > 0`: `pred = LL[0, x - 1]`
   - `y > 0, x == 0`: `pred = LL[y - 1, 0]`
   - `y > 0, x > 0`: let `a = LL[y, x - 1]`, `b = LL[y - 1, x]`, `c = LL[y - 1, x - 1]`; `pred = clamp(a + b - c, min(a, b), max(a, b))`.
   - Encode emits `residual = LL[y, x] - pred`; decode reconstructs `LL[y, x] = residual + pred` (wrapping in `int16_t` for 8-bit, `int32_t` for HBD).
2. **HF Subbands:** Packed from coarsest level `lv = actual - 1` down to finest level `lv = 0`. For each level `(cw, ch) = (ws[lv], hs[lv])` with `nw = (cw + 1) / 2` and `nh = (ch + 1) / 2`, subbands are appended row-major in exact order:
   1. **HL:** `x in [nw, cw)`, `y in [0, nh)`
   2. **LH:** `x in [0, nw)`, `y in [nh, ch)`
   3. **HH:** `x in [nw, cw)`, `y in [nh, ch)`

### 5.6 Optional 4-Tap Tile-Boundary Deblocking

Decoders MAY apply an edge-preserving 4-tap post-filter across internal tile boundaries when `deblock` is enabled, `bit_depth == 8`, `channels >= 3`, neither `RWT_FLAG_LOSSLESS` nor `RWT_FLAG_FLOAT` is set, `quality < 100`, `tile_size >= 4`, at least one non-palette tile exists, and the 8-bit `qy` derived from `quality` satisfies `qy > 2`.

With `beta = clamp(2 * qy, 4, 24)`, `alpha = max(3, beta / 2)`, and `tc = max(1, qy / 2)`, the filter runs first over all vertical tile boundaries `gx = k * tile_size` (with at least 2 pixels on each side inside the decoded output) and then over all horizontal tile boundaries `gy = k * tile_size`, for channels `c in {0, 1, 2}` only (never alpha). For the four samples `(p1, p0, q0, q1)` straddling a boundary:

```c
diff = q0 - p0;
if (abs(diff) > 0 && abs(diff) < beta && abs(p1 - p0) < alpha && abs(q1 - q0) < alpha) {
    delta = clamp(diff / 3, -tc, tc); /* C truncation toward zero */
    p0 = clamp_u8(p0 + delta);
    q0 = clamp_u8(q0 - delta);
}
```

## 6. Entropy Coding

Every entropy stream encodes `count` signed coefficients (`count <= 0x1FFFFFFF`). Signed values are mapped to unsigned integers via **ZigZag coding**:

```c
zigzag_encode(v) = ((uint)v << 1) ^ (0u - ((uint)v >> 31))  /* 0->0, -1->1, 1->2, -2->3, 2->4 */
zigzag_decode(z) = (z >> 1) ^ (0u - (z & 1u))
```

Byte 0 of every stream is `mode`:
- `0x00`: **4-Stream Canonical Huffman + `HybridUint` (`Huff4+H`)** — valid for both `i16` (`bit_depth == 8` and palette deltas) and `i32` (`bit_depth > 8`).
- `0x01`: **4-Lane Block Quotient-Remainder (`Block Q-R`)** — valid for `i16` streams only; MUST be rejected in `i32` HBD streams.
- Any other `mode` value MUST be rejected with `RWT_ERR_CORRUPT`.

### 6.1 `Huff4+H` (`mode = 0x00`)

#### Wire Layout

| Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0` | 1 | `u8` | `mode` | MUST be `0x00`. |
| `1` | 4 | `u32` | `num_tokens` | Number of tokens in the stream. MUST satisfy `num_tokens <= count`. |
| `5` | 4 | `u32` | `extra_len` | Byte length of `extra_data`. |
| `9` | 1 | `u8` | `num_nonzero` | Number of active symbols in the Huffman table (`0` only if `count == 0`). |

If `count == 0`, the stream is exactly 10 bytes and MUST have `num_tokens == 0`. Otherwise (`count > 0`), `num_nonzero` MUST be in `1..ALPHABET` (`ALPHABET = 48` for `i16`, `66` for `i32`), and the remaining layout is:

1. `sym_lens` (`num_nonzero * 2` bytes): Sequence of `(sym: u8, len: u8)` pairs.
   - If `num_nonzero == 1`: MUST have `sym < ALPHABET` and `len == 0`. All 4 `lane_bytes[l]` MUST be `0`. Every one of the `num_tokens` tokens equals `sym` without reading any Huffman bits.
   - If `num_nonzero >= 2`: Every `sym` MUST be `< ALPHABET` and unique; every `len` MUST be in `1..11` (`HUFF_MAX_BITS = 11`); and the Kraft sum MUST satisfy exact tree completeness: $\sum_{i=0}^{\text{num\_nonzero}-1} 2^{11 - \text{len}_i} = 2048$.
2. `lane_bytes[4]` (16 bytes): Four `u32` byte lengths for `lane_data[0..3]`.
3. `lane_data[0..3]` (`sum(lane_bytes)` bytes): Concatenated LSB-first Huffman bitstreams. Token `t` (`0 <= t < num_tokens`) belongs to lane `t & 3`.
4. `extra_data` (`extra_len` bytes): Single shared LSB-first extra-bit stream consumed in sequential token order `t = 0 .. num_tokens - 1`.

#### Canonical Huffman Code Assignment

Let `bl_count[b]` be the count of symbols with `len == b` (`1 <= b <= 11`). Compute `next_code[1] = 0`, and for `b = 2..11`, `next_code[b] = (next_code[b - 1] + bl_count[b - 1]) << 1`. Iterate `s = 0 .. ALPHABET - 1` in ascending symbol order: if `len[s] > 0`, assign `code = next_code[len[s]]++`, then bit-reverse the lowest `len[s]` bits of `code` to obtain `rev_code[s]`. This `rev_code[s]` is written LSB-first into the lane bitstream and expands directly into a 2048-entry (4 KB) `uint16_t` lookup table.

#### `HybridUint` & Zero-Run Token Tables

Single zeros (`run == 1`) are encoded as symbol `0`. Runs of `run >= 2` consecutive zeros are split into chunks of at most `ZRUN_MAX = 32767` and encoded with zero-run tokens (`run = base + extra_bits`, where `base = 2^r` and `eb = r` for `r = 1..14`). Non-zero coefficients (`z = zigzag_encode(v)`) use direct symbols `1..7` (`eb = 0`) and split-MSB tokens for `z >= 8`: let `bl = floor(log2(z))`, `msb = (z >> (bl - 1)) & 1`, `sym = 8 + (bl - 3) * 2 + msb`, `eb = bl - 1`, `base = (1 << bl) | (msb << eb)`, `extra = z - base`.

**16-bit Alphabet (`ALPHABET = 48`: `0..33` coeff, `34..47` zero-run):**

| `sym` | `eb` | `base` | Kind | `sym` | `eb` | `base` | Kind | `sym` | `eb` | `base` | Kind |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0` | 0 | 0 | Direct `z` | `16` | 6 | 128 | Split-MSB | `32` | 14 | 32768 | Split-MSB |
| `1` | 0 | 1 | Direct `z` | `17` | 6 | 192 | Split-MSB | `33` | 14 | 49152 | Split-MSB |
| `2` | 0 | 2 | Direct `z` | `18` | 7 | 256 | Split-MSB | `34` | 1 | 2 | Zero-run (`r=1`) |
| `3` | 0 | 3 | Direct `z` | `19` | 7 | 384 | Split-MSB | `35` | 2 | 4 | Zero-run (`r=2`) |
| `4` | 0 | 4 | Direct `z` | `20` | 8 | 512 | Split-MSB | `36` | 3 | 8 | Zero-run (`r=3`) |
| `5` | 0 | 5 | Direct `z` | `21` | 8 | 768 | Split-MSB | `37` | 4 | 16 | Zero-run (`r=4`) |
| `6` | 0 | 6 | Direct `z` | `22` | 9 | 1024 | Split-MSB | `38` | 5 | 32 | Zero-run (`r=5`) |
| `7` | 0 | 7 | Direct `z` | `23` | 9 | 1536 | Split-MSB | `39` | 6 | 64 | Zero-run (`r=6`) |
| `8` | 2 | 8 | Split-MSB | `24` | 10 | 2048 | Split-MSB | `40` | 7 | 128 | Zero-run (`r=7`) |
| `9` | 2 | 12 | Split-MSB | `25` | 10 | 3072 | Split-MSB | `41` | 8 | 256 | Zero-run (`r=8`) |
| `10` | 3 | 16 | Split-MSB | `26` | 11 | 4096 | Split-MSB | `42` | 9 | 512 | Zero-run (`r=9`) |
| `11` | 3 | 24 | Split-MSB | `27` | 11 | 6144 | Split-MSB | `43` | 10 | 1024 | Zero-run (`r=10`) |
| `12` | 4 | 32 | Split-MSB | `28` | 12 | 8192 | Split-MSB | `44` | 11 | 2048 | Zero-run (`r=11`) |
| `13` | 4 | 48 | Split-MSB | `29` | 12 | 12288 | Split-MSB | `45` | 12 | 4096 | Zero-run (`r=12`) |
| `14` | 5 | 64 | Split-MSB | `30` | 13 | 16384 | Split-MSB | `46` | 13 | 8192 | Zero-run (`r=13`) |
| `15` | 5 | 96 | Split-MSB | `31` | 13 | 24576 | Split-MSB | `47` | 14 | 16384 | Zero-run (`r=14`) |

**32-bit HBD Alphabet (`ALPHABET_HBD = 66`: `0..51` coeff, `52..65` zero-run):** Symbols `0..33` are identical to the 16-bit table above. Symbols `34..51` extend Split-MSB up to `bl = 24` (`i32` encoder input range `[-8388608, 8388607]`):

| `sym` | `eb` | `base` | `sym` | `eb` | `base` | `sym` | `eb` | `base` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `34` | 15 | 65536 | `40` | 18 | 524288 | `46` | 21 | 4194304 |
| `35` | 15 | 98304 | `41` | 18 | 786432 | `47` | 21 | 6291456 |
| `36` | 16 | 131072 | `42` | 19 | 1048576 | `48` | 22 | 8388608 |
| `37` | 16 | 196608 | `43` | 19 | 1572864 | `49` | 22 | 12582912 |
| `38` | 17 | 262144 | `44` | 20 | 2097152 | `50` | 23 | 16777216 |
| `39` | 17 | 393216 | `45` | 20 | 3145728 | `51` | 23 | 25165824 |

Symbols `52..65` encode zero-runs with `r = sym - 51` (`1..14`), `eb = r`, and `base = 2^r` (`2..16384`).

#### End-of-Stream Validation (`Huff4+H`)

After decoding all `num_tokens` tokens, decoders MUST verify:
1. Total emitted coefficients `out_pos == count`.
2. When `num_nonzero >= 2`, for every lane `l in 0..3`: all bytes of `lane_data[l]` have been consumed (`lane_ptr[l] == lane_end[l]`), remaining buffered bits `lane_cnt[l] <= 7`, and all remaining `lane_cnt[l]` padding bits are zero.

### 6.2 `Block Q-R` (`mode = 0x01`, 16-bit Streams Only)

#### Wire Layout (25-byte Header)

| Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0` | 1 | `u8` | `mode` | MUST be `0x01`. |
| `1` | 4 | `u32` | `orig_count` | Expected coefficient count. MUST equal `count`. |
| `5` | 4 | `u32` | `hdr_r_bytes` | Byte length of `hdr_r_data`. |
| `9` | 16 | `u32[4]` | `q_lane_bytes[4]` | Byte lengths of the 4 quotient lanes `q_lane_data[0..3]`. |

Immediately following the 25-byte header are `hdr_r_data` (`hdr_r_bytes` bytes) and `q_lane_data[0..3]` (`sum(q_lane_bytes)` bytes). Decoders MUST verify exact stream framing: `25 + hdr_r_bytes + sum(q_lane_bytes) == in_size`.

#### Block Structure (64-Coefficient Blocks)

Coefficients are partitioned into `ceil(count / 64)` blocks of length `n = min(64, count - off)`. For each block, the decoder reads a 2-bit `bmode` from `hdr_r_data` (LSB-first):

- **`bmode == 0` (`All-Zero`):** Emits `n` zero coefficients. No further bits are read from `hdr_r_data` or `q_lane_data`.
- **`bmode == 1` (`Sparse`):** Reads 4-bit `k` (`0..15`) and 8-bit `gmask` from `hdr_r_data`. Each set bit `g` in `gmask` (iterated in ascending LSB order via `ctz`) reads an 8-bit `smask[g]` from `hdr_r_data`. Each set bit `b` in `smask[g]` (ascending LSB order) specifies a non-zero position `p = g * 8 + b`; decoders MUST reject if `p >= n`. Let `nz_cnt` be the total number of set bits across all `smask[g]`. Next, if `k > 0`, `nz_cnt` `k`-bit remainders `rems[0..nz_cnt-1]` are read from `hdr_r_data`. Finally, for `idx = 0 .. nz_cnt - 1`, one capped-unary quotient is decoded from `q_lane_data[idx & 3]` (note that lane assignment resets to lane `0` at `idx = 0` for every block) to reconstruct `nz = (q << k) | rems[idx]` (or raw 16-bit escape), and `out_coeffs[off + pos[idx]] = zigzag_decode((uint16_t)(nz + 1))`. Unlisted positions are `0`.
- **`bmode == 2` (`Dense-QR`):** Reads 4-bit `k` (`0..15`) from `hdr_r_data`. If `k > 0`, reads `n` `k`-bit remainders `rems[0..n-1]` from `hdr_r_data`. For `i = 0 .. n - 1`, decodes one capped-unary quotient from `q_lane_data[i & 3]` (lane assignment resets to lane `0` at `i = 0` for every block) to reconstruct `z = (q << k) | rems[i]` (or raw 16-bit escape), and `out_coeffs[off + i] = zigzag_decode(z)`.
- **`bmode == 3`:** Reserved; decoders MUST reject with `RWT_ERR_CORRUPT`.

#### Capped-Unary Quotient & 32-Bit Escape (`Q_MAX = 15`)

Each value `v` (`uint16_t`) has quotient `q = v >> k`:
- If `q < 15`: emit `q` zero bits followed by a `1` bit (`1u << q`, total `q + 1` bits). Decoder counts trailing zeros `tz = ctz(acc | (1ULL << 15))`; if `tz < 15`, consumes `tz + 1` bits and reconstructs `v = (tz << k) | rem`.
- If `q >= 15`: emit a 32-bit escape word `0x8000u | ((uint32_t)v << 16)` (15 zero bits, a `1` bit at bit 15, and the raw 16-bit value `v` in bits `16..31`). When `tz == 15`, the decoder MUST verify at least 32 bits remain in the lane and bit 15 is `1`, then extracts `v = (acc >> 16) & 0xFFFFu` and consumes 32 bits.

#### End-of-Stream Validation (`Block Q-R`)

After decoding all `ceil(count / 64)` blocks, decoders MUST verify for `hdr_r_data` and every lane `q_lane_data[l]` (`l in 0..3`) that all bytes have been consumed (`p == end`), remaining buffered bits `cnt <= 7`, and all remaining `cnt` trailing padding bits are zero.

*Informative note (encoder mode selection):* For `i16` streams with `count >= 256`, the reference encoder estimates both `Block Q-R` bit cost and `Huff4+H` Shannon-entropy bit cost in a single pass and chooses `Block Q-R` if `b_qr <= b_huff_est * 1.03`.

## 7. Multi-Resolution, Region-of-Interest & Hybrid Subband Decoding

- **Per-Chunk CRC Verification (`rwt_decode_opts_t.verify_crc`):** The 64-byte File Header CRC-32 is always verified on open/probe. Per-tile chunk CRC-32 verification is controlled by `rwt_decode_opts_t.verify_crc` (default `false` in `rwt_default_decode_opts()`; when `true`, every fetched tile payload is verified against its Chunk Directory `crc32`, returning `RWT_ERR_CRC_MISMATCH` on mismatch).
- **ROI Partial Decode (`rwt_decode_region`):** For a rectangle `(x, y, w, h)` within `[0, width) x [0, height)`, only tiles with `gx in [floor(x/T), floor((x+w-1)/T)]` and `gy in [floor(y/T), floor((y+h-1)/T)]` are fetched and decoded. Full interior tiles decode directly into the output buffer; boundary tiles decode to a tile scratch buffer and copy their intersection.
- **Scaled Decode (`rwt_decode_scaled`):** For `downscale_shift` `s in 1..5`, each tile's output dimensions are `out_tw`, `out_th` obtained by applying `d = (d + 1) / 2` `s` times. Let `eff_shift = min(s, actual)` and `rem_levels = actual - eff_shift`. Both 8-bit (`int16_t`) and HBD/FP16 (`bit_depth > 8`, `int32_t`) wavelet tiles perform true partial wavelet decode:
  - When `rem_levels == 0` (`s >= actual`), decoders decode **only** `ll_stream`, skip all HF streams and inverse wavelets, apply MED reconstruction and LL dequantization (`q_ll = 2` if `qs >= 32 * 2^(bit_depth - 8)`), and run inverse YCoCg-R (with `is_lossless = (qstep_y <= 1 && qstep_c <= 1)` for HBD/FP16).
  - When `rem_levels > 0` and `SPLIT_HF` is set, decoders skip `fhf_stream` (`lv == 0`), decode `ll_stream` + `chf_stream`, unpack `rem_levels`, dequantize with original level indices `orig_lv = rlv + eff_shift` (uniform dequantization since `orig_lv >= 1`), and run `rem_levels` of inverse 2D wavelet.
  - When `s > actual`, decoded planes (`target_w x target_h`) are nearest-neighbor subsampled by `step = 1 << (s - eff_shift)` to `out_tw x out_th`. HBD palette tiles decode 16-bit palette deltas and subsample directly with `step = 1 << s`, preserving raw `float16` bit patterns.
- **Scaled ROI Partial Decode (`rwt_decode_region_scaled`):** Combines `rwt_decode_region` and `rwt_decode_scaled`. For a full-resolution rectangle `roi = (x, y, w, h)` within `[0, width) x [0, height)` and `s in 1..5` (`s == 0` delegates directly to `rwt_decode_region`), let `T = tile_size`, `scaled_tile_step = downscale_dim(T, s)`, `rx_last = x + w - 1`, and `ry_last = y + h - 1`. The scaled output bounds in `rwt_decode_scaled` coordinates are `sx0 = floor(x / T) * scaled_tile_step + ((x % T) >> s)`, `sy0 = floor(y / T) * scaled_tile_step + ((y % T) >> s)`, `sx1 = floor(rx_last / T) * scaled_tile_step + ((rx_last % T) >> s) + 1`, `sy1 = floor(ry_last / T) * scaled_tile_step + ((ry_last % T) >> s) + 1`, with output dimensions `(sx1 - sx0) x (sy1 - sy0)`. Only tiles intersecting `roi` are fetched and partially decoded (zero-copy for tiles fully inside `[sx0, sx1) x [sy0, sy1)`, clipped copy from per-thread scratch for boundary tiles), with no deblocking when `s > 0`, producing pixels bit-for-bit identical to cropping `rwt_decode_scaled`.
- **HTTP Range `206` Tile Range Queries (`rwt_container_roi_ranges`, `rwt_merge_byte_ranges`):** Given only a prefix buffer containing the 64-byte File Header and Chunk Directory (without requiring tile payloads in memory), `rwt_container_roi_ranges()` validates header/ROI bounds and returns the physical `(offset, size, chunk_index)` ranges of all tiles intersecting `roi` sorted by ascending physical offset (matching 2D Hilbert locality); `rwt_merge_byte_ranges()` coalesces nearby/adjacent ranges within `max_gap_bytes` in-place.
- **Hybrid GPU/UMA Subband Decode (`rwt_decode_tiles_to_subbands`):** For 8-bit integer images (`1`, `3`, or `4` channels), decodes tile entropy streams, LL MED prediction, and dequantization (when lossy) directly into a caller-provided planar `int16_t` buffer accompanied by 32-byte-aligned `rwt_tile_subband_meta_t` records, honoring `opts->threads` and `opts->verify_crc` while skipping CPU IDWT, inverse YCoCg-R, and deblocking so GPU compute shaders can complete reconstruction (see [GPU_DESIGN.md](GPU_DESIGN.md)).

## 8. Security & Conformance Requirements

A conforming decoder MUST reject malformed inputs without out-of-bounds memory access, integer overflow, or undefined behavior. Specifically, decoders MUST reject:

1. **Header & Container:** File size `< 64`; `magic != "RWT1"` (`RWT_ERR_BAD_MAGIC`); `version != 1` (`RWT_ERR_UNSUPPORTED`); `header_crc32 != crc32(buf[0..55])` (`RWT_ERR_CRC_MISMATCH`); `width == 0`, `height == 0`, `tile_size == 0`, or `tile_size > 512`; unsupported `(channels, bit_depth, is_float)` combinations (`RWT_ERR_UNSUPPORTED`); integer overflow in `tiles_x * tiles_y` or `width * height * channels * sample_bytes`; `chunk_table_off` or `edge_table_off` out of bounds; `chunk_count < total_tiles`; any chunk `payload_offset + payload_size > file_size` (using overflow-safe subtraction `payload_size > size - payload_offset`); or chunk CRC-32 mismatch when CRC verification is enabled (`opts->verify_crc == true`).
2. **Tile Header & Palette:** `tile_size_bytes < 12`; `tile_w != expected_w` or `tile_h != expected_h` or zero dimensions; palette `pal_count == 0` or `pal_count > 64`; truncated palette or `sz_idx` exceeding tile bounds; reconstructed palette index `< 0` or `>= pal_count`.
3. **Wavelet Tile Streams:** `SPLIT_HF` set when `coarse_end <= ll_count` or `coarse_end >= npix`; any plane stream size `sz_ll`, `sz_chf`, `sz_fhf` exceeding remaining tile bytes.
4. **Entropy (`Huff4+H`):** Unknown `mode`; `count == 0` with `num_tokens != 0`; `num_nonzero == 0` or `num_nonzero > ALPHABET`; `num_tokens > count`; `num_nonzero == 1` with `len != 0`, `sym >= ALPHABET`, or non-zero `lane_bytes`; `num_nonzero >= 2` with `sym >= ALPHABET`, duplicate `sym`, `len == 0`, `len > 11`, or Kraft sum `!= 2048`; `header_sz + sum(lane_bytes) + extra_len > in_size`; truncated lane or `extra_data` reads; zero-run overflowing `count - out_pos`; final `out_pos != count`; unconsumed lane bytes (`lane_ptr[l] != lane_end[l]`), `lane_cnt[l] > 7`, or non-zero trailing padding bits.
5. **Entropy (`Block Q-R`):** `mode = 0x01` in an `i32` HBD stream; `in_size < 25`; `orig_count != count`; `25 + hdr_r_bytes + sum(q_lane_bytes) != in_size`; `bmode == 3`; sparse bit position `p >= n`; truncated `hdr_r_data` or `q_lane_data`; escape sequence with bit 15 equal to `0` or fewer than 32 bits remaining; unconsumed bytes (`p != end` or `cnt > 7`) or non-zero trailing padding bits in `hdr_r_data` or any `q_lane_data[l]`.

## 9. Conformance Test Vectors

Independent implementations SHOULD validate interoperability against the following 6 positive conformance vectors (V1–V6) and 8 negative rejection vectors (N1–N8).

### 9.1 Positive Vectors (V1–V6)

| ID | Description | Key Exercise |
| --- | --- | --- |
| **V1** | 8-bit RGB `64x64`, `quality=100` (5/3 lossless), natural gradient + noise | Bit-exact round-trip of YCoCg-R, 5/3 lifting, LL MED, and `Huff4+H` (`mode=0x00`). |
| **V2** | 8-bit RGBA `300x200` (non-multiple of `tile_size=128`), `quality=85`, CDF 9/7, `levels=3`, with `SPLIT_HF` | Odd edge tile dimensions, symmetric boundary extension, CDF 9/7 `lrintf` rounding, soft-deadzone `bias = Q/8`, `SPLIT_HF`, Hilbert physical tile order, and `rwt_decode_region` / `rwt_decode_scaled`. |
| **V3** | 8-bit RGB `128x128` UI/flat tile ($\le 64$ unique colors) | `RWT_TILE_FLAG_PALETTE` bypass, row/left delta coding, and `Block Q-R` (`mode=0x01`) sparse/all-zero blocks. |
| **V4** | 12-bit RGB `96x96`, `quality=100` (5/3 lossless) and `quality=80` (9/7 lossy) | `int32_t` lifting, 66-symbol HBD `Huff4+H`, `±0.5f` rounding, and `off = Q/4` soft-deadzone dequantization. |
| **V5** | 16-bit IEEE 754 `float16` RGBA `64x64` containing `-0.0`, `+0.0`, subnormals, `±65504.0`, `±Inf`, and quiet/signaling `NaN`s | Bit-exact lossless preservation via `f16_to_ordered_u16` (`quality=100`), plus finite clamping `[0x0400, 0xFBFF]` in lossy mode (`quality=85`). |
| **V6** | 8-bit Gray (`channels=1`) `128x128` with attached `RWT_EDGE_META` (`EXIF`/`ICC`) and nested `RWT_EDGE_DEPTH` `.rwt` chunk | Auxiliary DAG chunk packing, reverse-order lookup, and chunk CRC-32 verification. |

### 9.2 Negative Vectors (N1–N8)

Decoders MUST return an error (and never crash or leak memory) on:
- **N1:** Corrupted byte in header `[0, 56)` (`RWT_ERR_CRC_MISMATCH`).
- **N2:** Unknown `version = 2` (`RWT_ERR_UNSUPPORTED`).
- **N3:** Chunk entry with `payload_offset + payload_size` overflowing `uint64_t` or exceeding file size (`RWT_ERR_CORRUPT`).
- **N4:** `Huff4+H` stream with incomplete Kraft sum (`!= 2048`) or duplicate symbol (`RWT_ERR_CORRUPT`).
- **N5:** `Huff4+H` stream with non-zero trailing padding bit in `lane_data[0]` (`RWT_ERR_CORRUPT`).
- **N6:** `Block Q-R` stream containing reserved `bmode == 3` or sparse `smask` bit `p >= n` (`RWT_ERR_CORRUPT`).
- **N7:** Palette tile with `pal_count = 0`, `pal_count = 65`, or delta reconstructing `idx >= pal_count` (`RWT_ERR_CORRUPT`).
- **N8:** `RWT_FLAG_FLOAT` set with `bit_depth = 8` (`RWT_ERR_UNSUPPORTED`), or `mode = 0x01` inside a 16-bit HBD stream (`RWT_ERR_CORRUPT`).

## 10. Extensions & Future Directions

The `.rwt` DAG container is designed to evolve without breaking v1 decoders:

- **Multi-Frame & ML Dataset Container (`SEQ1`):** See [SEQ_SPEC.md](SEQ_SPEC.md) for the v1-backward-compatible `SEQ1` extension enabling intra-frame sequences, single-file ML datasets with 16-byte-aligned N-D tensor metadata, 1-RTT HTTP Range `206` streaming, and zero-copy cross-frame DAG tile deduplication.
- **GPU Decode & Loader Architecture:** See [GPU_DESIGN.md](GPU_DESIGN.md) for Hybrid UMA and Full GPU Compute decode pipelines targeting Metal, Vulkan, CUDA, and WebGPU.
