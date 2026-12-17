# Quincet (`.qnc`) Bitstream Specification v1.0

> **Status**: v1.0 Reference Specification (matches [`include/quincet.h`](../include/quincet.h))
> **License**: This documentation is dedicated to the public domain under [CC0 1.0 Universal](../LICENSE-CC0). The reference implementation (`include/quincet.h`, `src/`, `tests/`) is dual-licensed under [Apache-2.0](../LICENSE-APACHE) OR [MIT](../LICENSE-MIT).

## 1. Overview

**Quincet** (`.qnc`) is a lossless, tile-independent image bitstream format designed around three architectural principles:

1. **$O(1)$ Random-Access Tiling**: Every image is partitioned into independent `32 × 32` tiles indexed by a compact tile directory supporting Inline-Solid tiles, exact tile deduplication, and four directory encodings (`FLAT32`, `DICT8`, `DICT16`, `D8U16`).
2. **Zero Classical Entropy Coders**: Quincet does not use rANS, FSE, Huffman, Golomb-Rice, arithmetic coding, or LZ77. Transform residuals are coded with a **Centered Coset Noise-Floor Split** over `4 × 4` micro-blocks (with differential shift coding `Delta-s`), **1-cycle table-driven $C(8,M)$ combinadic masks**, **nested Submask64** magnitude layers, and **dyadic composition** for rare large-magnitude tails.
3. **Cross-Architecture Bit-Exact Identity**: Every arithmetic operation — color transforms, 3-level quincunx nonlinear lifting (`Med4_3L` for 8-bit, `CubicRB-3L` for 16-bit), shift selection, and bit packing — is defined in exact fixed-width integer arithmetic so x86_64 AVX2+BMI2, ARM64 NEON, and portable C11 scalar implementations produce **byte-for-byte identical `.qnc` streams**.

### Supported Pixel Formats

| `channels` | `bit_depth` | Format | Pixel Layout | Max Shift (`max_shift`) |
| :---: | :---: | :--- | :--- | :---: |
| `1` | `8` | `Gray8` | Interleaved `uint8_t` (1 byte/px) | `7` |
| `1` | `16` | `Gray16` | Native little-endian `uint16_t` (2 bytes/px) | `14` |
| `3` | `8` | `RGB8` | Interleaved `R, G, B` `uint8_t` (3 bytes/px) | `7` |
| `4` | `8` | `RGBA8` | Interleaved `R, G, B, A` `uint8_t` (4 bytes/px) | `7` |

- **Dimensions**: Arbitrary `width` and `height` from `1 × 1` up to `65535 × 65535`.
- **Endianness**: All multi-byte integers in headers, directories, plane headers, and bitstreams are **little-endian**. All bitstreams are **LSB-first** within each 64-bit word.

---

## 2. Container Layout

A `.qnc` stream consists of four contiguous sections:

```text
+---------------------------------------------------------------+
| 1. File Header (QncHeader)                        20 bytes    |
+---------------------------------------------------------------+
| 2. Global RGB Palette                   3 * gpal_count bytes  |
+---------------------------------------------------------------+
| 3. Tile Directory                               dir_bytes     |
+---------------------------------------------------------------+
| 4. Tile Payloads                             payload_pos B    |
+---------------------------------------------------------------+
```

> **Decoder Read-Ahead**: The bitstream reader (`QncBitReader`) peeks 64 bits at a time via unaligned 8-byte loads, so a tile payload may be read up to 8 bytes past its last byte. Bits past the end of the stream read as zero. The reference decoder never reads beyond `in_len`, for any input bytes and any `in_len`, valid or damaged: tiles with fewer bytes left in the stream than their mode's worst-case read window (up to 14,240 bytes) are decoded from a zero-padded buffer, so callers can pass exactly-sized buffers. That maximum window covers the 8,320-byte tile budget plus the longest read one plane can make from any bit pattern. Every plane after the first must start inside the tile budget, and a tile that does not is rejected. The decoder also never writes outside the caller's output buffer or its own local arrays, and it hits no signed overflow or invalid shift. Damaged input either decodes to arbitrary pixels or is rejected with `-2` (see Decoder Return Codes); valid streams decode identically. Payload offsets are 30-bit, so the encoder fails (returns `0`) if the payload section would exceed 1 GiB.

### 2.1 File Header (`QncHeader`, 20 bytes)

| Offset | Type | Field | Description |
| :---: | :--- | :--- | :--- |
| `0..3` | `uint32_t` | `magic` | `0x31434E51u` (ASCII `"QNC1"` in little-endian: `51 4E 43 31`) |
| `4..5` | `uint16_t` | `width` | Image width in pixels (`1..65535`) |
| `6..7` | `uint16_t` | `height` | Image height in pixels (`1..65535`) |
| `8` | `uint8_t` | `channels` | Channel count: `1`, `3`, or `4` |
| `9` | `uint8_t` | `bit_depth` | Bits per channel: `8` (or `16` when `channels == 1`) |
| `10` | `uint8_t` | `dir_mode` | Tile directory encoding (`0..3`, see Section 2.3) |
| `11` | `uint8_t` | `gpal_count` | Number of entries in the Global RGB Palette (`0..255`) |
| `12..15` | `uint32_t` | `dict_size` | Number of unique directory entries `U` (used by dictionary directory modes) |
| `16..19` | `uint32_t` | `payload_offset` | Byte offset from start of stream to Tile Payloads (`20 + 3 * gpal_count + dir_bytes`) |

### 2.2 Global RGB Palette

Starts at byte offset `20` and occupies `3 * gpal_count` bytes. Each entry `i ∈ [0, gpal_count - 1]` stores three raw bytes `[R, G, B]`. Used by `RGB8` and `RGBA8` tiles encoded in `QNC_COLOR_OS_MONOID_GPAL` mode.

### 2.3 Tile Grid & Edge-Replication Padding

The image is divided into a grid of `32 × 32` tiles (`QUINCET_TILE_SIZE = 32`):

```text
tiles_x = (width  + 31) / 32
tiles_y = (height + 31) / 32
n_tiles = tiles_x * tiles_y
tid     = ty * tiles_x + tx        (row-major order)
```

For boundary tiles where `tx * 32 + 32 > width` or `ty * 32 + 32 > height`:

1. Let `xlim = min(32, width - tx * 32)` and `ylim = min(32, height - ty * 32)`.
2. For each valid row `r ∈ [0, ylim - 1]`, valid pixels `c ∈ [0, xlim - 1]` are copied verbatim, and columns `c ∈ [xlim, 31]` replicate pixel `(r, xlim - 1)`.
3. For bottom padding rows `r ∈ [ylim, 31]`, the entire 32-pixel row `ylim - 1` is replicated verbatim.

Full-frame (`quincet_decode`) and crop (`quincet_decode_crop`) decoders clip decoded tiles back to the requested image bounds; `quincet_decode_tile` writes the full `32 × 32` padded tile buffer.

### 2.4 Tile Directory & Entry Tags

Every tile `tid ∈ [0, n_tiles - 1]` resolves in $O(1)$ time to a 32-bit canonical directory entry `entry`:

| Bit 31 (`0x80000000`) | Bit 30 (`0x40000000`) | Bits `29..0` | Meaning |
| :---: | :---: | :--- | :--- |
| `1` | `0` | Solid pixel value | **Inline-Solid Tile**: uniform tile with zero payload bytes |
| `0` | `1` | Payload byte offset | **Dedup Tile**: exact duplicate of an earlier tile at `payload_offset + offset` |
| `0` | `0` | Payload byte offset | **Regular Tile**: tile payload begins at `payload_offset + offset` |

**Inline-Solid value encoding (bits `23..0`)**:

- `RGB8`: `(R << 16) | (G << 8) | B`
- `RGBA8` (opaque uniform tiles where `A == 255` everywhere): `(R << 16) | (G << 8) | B` (alpha is implicitly `255`)
- `Gray8`: `V` in bits `7..0`
- `Gray16`: `V` in bits `15..0`

**Directory Modes (`hdr.dir_mode`)**:

Starting at byte offset `20 + 3 * gpal_count`, the encoder selects the smallest of four $O(1)$ representations (where `U` is the number of unique canonical entries after clearing bit 30):

| Mode Constant | Value | Binary Layout | Size Formula (bytes) | Selection Condition |
| :--- | :---: | :--- | :--- | :--- |
| `QUINCET_DIR_FLAT32` | `0` | `uint32_t dir[n_tiles]` | `4 * n_tiles` | Fallback when no dictionary mode is smaller |
| `QUINCET_DIR_DICT8` | `1` | `uint32_t dict[U]`, `uint8_t idx[n_tiles]` | `4 * U + n_tiles` | `U <= 256` and smaller than `FLAT32` |
| `QUINCET_DIR_DICT16` | `2` | `uint32_t dict[U]`, `uint16_t idx[n_tiles]` | `4 * U + 2 * n_tiles` | `U <= 65536` and smaller than `FLAT32` |
| `QUINCET_DIR_D8U16` | `3` | `uint8_t n_sol`, `uint32_t sol_tbl[n_sol]`, `uint16_t dict_u16[U]`, `uint8_t idx[n_tiles]` | `1 + 4 * n_sol + 2 * U + n_tiles` | `U <= 256`, `payload_pos < 32768`, `n_sol <= 128`, and smallest |

In `QUINCET_DIR_D8U16`, each `dict_u16[u]` entry encodes either:
- Bit 15 (`0x8000`) set: `sol_tbl[dict_u16[u] & 0x7FFF]` (Inline-Solid entry).
- Bit 15 clear: 15-bit payload byte offset `(uint32_t)dict_u16[u]`.

---

## 3. Tile Payload Formats

### 3.1 Gray8 & Gray16 Tiles

- **`Gray8`**: A single 8-bit transform plane (`qnc_encode_plane_i16` / `qnc_decode_plane_i16`) of `Med4_3L` coefficients (`max_shift = 7`).
- **`Gray16`**: A single 16-bit transform plane (`qnc_encode_plane_i32` / `qnc_decode_plane_i32`) of `CubicRB-3L` coefficients (`max_shift = 14`).

### 3.2 RGB8 Tile Body & Color Modes

Every non-solid `RGB8` tile payload begins with a 1-byte `QncColorMode` tag:

| Enum Constant | Value | Payload Structure |
| :--- | :---: | :--- |
| `QNC_COLOR_YCOCG3` | `0` | 3 `Med4_3L` planes (`Y`, `Co`, `Cg`) |
| `QNC_COLOR_FRACSL3Z` | `1` | `int8_t a`, `int8_t bc`, `int8_t cc`, followed by 3 `Med4_3L` planes (`G`, `R'`, `B'`) |
| `QNC_COLOR_OS_MONOID` | `2` | `uint8_t k_os`, `k_os × 3` RGB bytes, OS Row-XOR bitstream |
| `QNC_COLOR_RGB_ROWXOR` | `3` | `uint32_t row_nz_mask`, per-active-row per-channel delta-packed rows |
| `QNC_COLOR_OS_MONOID_GPAL` | `4` | `uint8_t k_os`, `uint8_t gidx[k_os]`, OS Row-XOR bitstream |

#### Orthogonal `YCoCg-3` (`QNC_COLOR_YCOCG3`, $\Delta = 0$)

Uses exact integer division by 3 (`ediv3`), bit-exact for all `cg ∈ [-512, 511]`:

```c
int16_t ediv3(int16_t cg) {
    uint32_t u = (uint32_t)(uint16_t)(cg + 1023);
    return (int16_t)(((u * 21846u) >> 16) - 341u);
}
```

- **Forward**: `Co = R - B`, `t = B + (Co >> 1)`, `Cg = G - t`, `Y = t + ediv3(Cg)`
- **Inverse**: `t = Y - ediv3(Cg)`, `G = Cg + t`, `B = t - (Co >> 1)`, `R = B + Co`

#### 1-Pass Fractional $SL(3,\mathbb{Z})$ Shear (`QNC_COLOR_FRACSL3Z`)

Fitted in 1 pass over horizontal differences of even rows (`row = 0, 2, ..., 30`), quantized to 1/16 fixed-point parameters `a, bc, cc ∈ [-24, 24]`. Selected over `YCoCg-3` when `|a - 16| >= 2 || |bc - 16| >= 2 || |cc| >= 2`:

- **Forward**:
  - `p0 = G`
  - `p1 = R - ((a * G + 8) >> 4)`
  - `p2 = B - ((bc * G + cc * p1 + 8) >> 4)`
- **Inverse**:
  - `G = p0`
  - `R = p1 + ((a * G + 8) >> 4)`
  - `B = p2 + ((bc * G + cc * p1 + 8) >> 4)`

#### 64-Color Order-Statistic Monoid + Row-XOR (`QNC_COLOR_OS_MONOID` / `QNC_COLOR_OS_MONOID_GPAL`)

Used when a tile contains `2 <= k_os <= 64` unique RGB colors (sorted by descending pixel frequency into ranks `0..k_os - 1`). If all `k_os` colors fit within the 255-entry Global RGB Palette, `QNC_COLOR_OS_MONOID_GPAL` stores `k_os` 1-byte global indices; otherwise `QNC_COLOR_OS_MONOID` stores `k_os × 3` raw RGB bytes.

The `32 × 32` rank map is then encoded with **OS Row-XOR**:
1. `uint32_t row_nz_mask`: bit `y` is set if `ranks[y] XOR ranks[y - 1]` (with `ranks[-1] = 0`) is non-zero. If `row_nz_mask == 0`, encoding ends (4 bytes total).
2. Let `bits_k = ceil(log2(k_os)) ∈ [1, 6]`. For each set row `y` in ascending order, write to an LSB-first bitstream:
   - `1 bit` `use_hx`: `1` if horizontal prefix-XOR `r[x] ^ r[x-1]` has fewer non-zero entries than `r[x]`, else `0`.
   - `1 bit` mask mode: `0` = four 8-bit sparse $C(8,M)$ combinadic codes (Section 5.3); `1` = raw 32-bit `m32`.
   - Values (only if `k_os > 2`; when `k_os == 2` every set position has value `1`):
     - If `popcount(m32) == 1`: `bits_k` bits for the single non-zero value.
     - Else: `1 bit` `uniform` flag. If `1`, a single `bits_k` value is broadcast to all set positions; if `0`, `popcount(m32)` values of `bits_k` bits each follow in LSB-to-MSB bit order.

#### Direct RGB Row-XOR (`QNC_COLOR_RGB_ROWXOR`)

Triggered when a tile has at most 4 distinct rows (`diff_rows <= 4`) and either `k_os == 0` (> 64 colors) or `k_os > 16`:
1. `uint32_t row_nz_mask`: bit `0` is always `1`; bit `y > 0` is `1` if row `y` differs from row `y - 1`.
2. For each set row `y` and each channel `c ∈ {0, 1, 2}`:
   - `uint8_t anchor`: `row[0][c]`
   - `uint8_t mode`: encodes the 31 signed horizontal deltas `d[x] = (int8_t)(row[x+1][c] - row[x][c])`:
     - `0`: `max |d| == 0` (0 bytes)
     - `1`: `max |d| <= 1`, 2-bit biased `(d + 1) & 3` packed into `uint64_t` (8 bytes)
     - `2`: `max |d| <= 3`, 3-bit biased `(d + 3) & 7`, first 21 deltas in `uint64_t` + remaining 10 in `uint32_t` (12 bytes)
     - `3`: `max |d| <= 7`, 4-bit biased `(d + 7) & 15`, first 16 deltas in `uint64_t` + remaining 15 in `uint64_t` (16 bytes)
     - `4`: raw 31 signed `int8_t` bytes (31 bytes)

### 3.3 RGBA8 Tile Payloads

Opaque uniform `RGBA8` tiles (`A == 255` everywhere) use the directory's Inline-Solid entry. All other `RGBA8` tiles start with a 1-byte `QncRgbaMode` tag:

| Enum Constant | Value | Payload Structure |
| :--- | :---: | :--- |
| `QNC_RGBA_OPAQUE` | `0` | Alpha is `255` everywhere; followed directly by an `RGB8` tile body |
| `QNC_RGBA_FULL` | `1` | Self-delimiting `Med4_3L` 8-bit alpha plane **first**, followed by an `RGB8` tile body |
| `QNC_RGBA_SOLID_RGBA` | `2` | Uniform non-opaque tile: 4 raw bytes `[R, G, B, A]` |

---

## 4. Spatial Transforms (Quincunx Red-Black Nonlinear Lifting)

Every `32 × 32` transform plane undergoes a **3-level single-axis Quincunx Red-Black lifting decomposition** (`32×32 → 16×16 → 8×8 → 4×4`), followed by a 2D reversible integer Walsh–Hadamard transform (RWHT) on the `4 × 4` LL subband.

### 4.1 8-bit Lifting: `Med4_3L`

Each level splits a grid of size $N \times N$ ($N \in \{32, 16, 8\}$) into two prediction steps using the exact 4-neighbor median-pair predictor:

```c
int32_t med4(int32_t n, int32_t s, int32_t w, int32_t e) {
    int32_t mn1 = min(n, s), mx1 = max(n, s);
    int32_t mn2 = min(w, e), mx2 = max(w, e);
    int32_t mid1 = max(mn1, mn2), mid2 = min(mx1, mx2);
    return (mid1 + mid2 + 1) >> 1;
}
```

1. **Cardinal (Red) Step**: Predicts odd-parity sites `(r + c) & 1 == 1` from their 4 cardinal even-parity neighbors `(N, S, W, E)` with boundary reflection/clamping (`ru = r > 0 ? r - 1 : 1`, `rd = r < N - 1 ? r + 1 : N - 2`, column indices clamped to `[0, N/2 - 1]`).
2. **Diagonal (Black) Step**: Predicts `(odd, odd)` sites from their 4 diagonal `(even, even)` neighbors `(TL, BR, TR, BL)`.
3. **Subsampling**: The remaining `(even, even)` lattice of size $(N/2) \times (N/2)$ becomes the input to the next level.

### 4.2 16-bit Lifting: `CubicRB-3L` (Deslauriers–Dubuc + Edge Guard)

Uses the identical 3-level quincunx topology and `4 × 4` RWHT LL band in `int32_t` arithmetic, replacing `Med4` with an 8-tap isotropic Deslauriers–Dubuc cubic predictor with a gradient-adaptive `Med4` fallback:

```c
int32_t sum_in  = w + e + n + s;
int32_t sum_out = w2 + e2 + n2 + s2;
int32_t corr    = abs(sum_in - sum_out);
int32_t grad    = abs(w - e) + abs(n - s);
if (corr > grad * 2 + 384)
    pred = med4(n, s, w, e);
else
    pred = (9 * sum_in - sum_out + 16) >> 5;
```

### 4.3 `4 × 4` Reversible Walsh–Hadamard LL Band & Coefficient Buffer Layout

The `4 × 4` LL subband is transformed by applying the 1D reversible 4-point WHT (`qnc_rwht4_1d_fwd`) to its 4 columns, then to its 4 rows:

```c
a1 = a + d;  b1 = b - c;  t = (a1 - b1) >> 1;
c1 = t - c;  d1 = t - d;
o0 = a1 - c1;  o1 = d1;  o2 = b1 + d1;  o3 = c1;
```

All 1,024 coefficients are packed into `coeffs[0..1023]` in `4 × 4` micro-block order (16 superblocks of 64 coefficients, each containing four `4 × 4` micro-blocks of 16 coefficients):

| Buffer Range | Count | Subband |
| :--- | :---: | :--- |
| `coeffs[0]` | `1` | `0` in buffer; `ht[0][0]` stored separately as `dc` |
| `coeffs[1..15]` | `15` | `4 × 4` LL AC coefficients permuted by `slot_map[v][u]` (`{{0,12,1,5},{13,15,7,10},{2,8,3,6},{4,11,9,14}}`) |
| `coeffs[16..31]` | `16` | Level 3 diagonal (`4 × 4`) |
| `coeffs[32..63]` | `32` | Level 3 cardinal (`8 × 4`) |
| `coeffs[64..127]` | `64` | Level 2 diagonal (`8 × 8`, packed as `2 × 2` micro-blocks) |
| `coeffs[128..255]` | `128` | Level 2 cardinal (`16 × 8`, packed as `4 × 2` micro-blocks) |
| `coeffs[256..511]` | `256` | Level 1 diagonal (`16 × 16`, packed as `4 × 4` micro-blocks) |
| `coeffs[512..1023]` | `512` | Level 1 cardinal (`32 × 16`, packed as `8 × 4` micro-blocks) |

---

## 5. Plane Entropy Coding

Each transformed plane of 1,024 coefficients is serialized as:

```text
+--------------------+------------------------+------------------+------------------+-------------------+
| dc (i16 or i32)    | active_mask (uint16_t) | clen (uint16_t)  | coset_buf[clen]  | bit_buf[...]      |
+--------------------+------------------------+------------------+------------------+-------------------+
```

- `dc`: `int16_t` (2 bytes) for 8-bit planes, `int32_t` (4 bytes) for 16-bit planes.
- `active_mask`: 16-bit bitmask; bit `b ∈ [0, 15]` is `1` iff superblock `b` (`coeffs[b*64 .. b*64+63]`) contains at least one non-zero coefficient.
- `coset_buf[clen]`: Byte-aligned concatenation of packed `s`-bit centered coset remainders across all active micro-blocks (`2 * s` bytes per micro-block when `s > 0`).
- `bit_buf`: LSB-first bitstream encoding shift parameters and 64-element quotient blocks for each set bit `b` of `active_mask`.

### 5.1 Centered Coset Noise-Floor Split & `Delta-s` Coding

For a `4 × 4` micro-block of 16 coefficients `x[0..15]` with shift `s ∈ [0, max_shift]`:

- If `s == 0`: `q[i] = x[i]`, no coset bytes emitted.
- If `s > 0`: let `half = 1 << (s - 1)` and `rmask = (1 << s) - 1`.
  - **Encode**: `sh = x[i] + half`, quotient `q[i] = sh >> s` (arithmetic shift), unsigned coset `r_u[i] = sh & rmask` (packed little-endian into `2 * s` bytes in `coset_buf`).
  - **Decode**: `x[i] = (q[i] << s) + r_u[i] - half`.

For each active 64-coefficient superblock (4 micro-blocks `g ∈ {0,1,2,3}`):
1. A 1-bit `split_s` flag is written:
   - `0`: One shared shift `s64` applies to all 4 micro-blocks.
   - `1`: Four individual shifts `s4[0..3]` follow (selected when `sum_g |s4[g] - s64| >= 3`).
2. Each shift is coded differentially against `s_prev` (initialized to `0` at the start of each plane) via a 1-lookup prefix code (Kraft sum = 1):

| Delta `ds = s - s_prev` | Code Bits (LSB-first) | Hex Value | Bit Length |
| :---: | :--- | :---: | :---: |
| `0` | `0` | `0x0` | `1` |
| `+1` | `100` | `0x1` | `3` |
| `-1` | `101` | `0x5` | `3` |
| `+2` | `1110` | `0x7` | `4` |
| `-2` | `1111` | `0xF` | `4` |
| Escape (any other) | `110` + 4-bit raw `s` | `0x3 \| (s << 3)` | `7` |

### 5.2 64-Element Quotient Bitstream

For each active 64-coefficient superblock, the 64 quotients `q[0..63]` are decomposed into bitmasks `mask0` (`|q| >= 1`), `sign64` (`q < 0`), and nested magnitude masks `m2` (`|q| >= 2`), `m3` (`|q| >= 3`), `m4` (`|q| >= 4`), `m5` (`|q| >= 5`):

1. **Support Mask (`mask0`)**:
   - `10` (`0x1`, 2 bits, LSB-first): All 64 quotients are zero (`M0 = 0`); superblock ends here.
   - `0` (1 bit) + 64 raw bits: Uncompressed `mask0` (65 bits total).
   - `11` (`0x3`, 2 bits) + 1-bit `use_dense` + eight 8-bit $C(8,M)$ combinadic codes (Section 5.3). Chosen whenever `3 + comb_cost < 65`.
2. **Signs**: `M0 = popcount(mask0)` bits of `pext(sign64, mask0)`.
3. **Magnitude Depth Prefix (`max_q`)**:
   - `10` (`0x1`, 2 bits, LSB-first): Ternary (`|q| <= 1` everywhere; no further bits).
   - `0` (`0x0`, 1 bit): `n_layers = 0` (`max |q| == 2`; emit `m2` inside `mask0`).
   - `110` (`0x3`, 3 bits): `n_layers = 1` (`max |q| == 3`; emit `m2, m3`).
   - `1110` (`0x7`, 4 bits): `n_layers = 2` (`max |q| == 4`; emit `m2, m3, m4`).
   - `1111` (`0xF`, 4 bits): `n_layers = 3` (`max |q| >= 5`; emit `m2, m3, m4, m5`, followed by tail excess).
4. **Nested Magnitude Submasks (`Submask64`)**: Each layer `m_{k+1}` is packed into its parent `m_k` via `pext(m_{k+1}, m_k)` of width `M_parent = popcount(m_k)`:
   - `M_parent <= 1`: 0 bits (implicit).
   - `2 <= M_parent <= 5`: raw `M_parent` bits.
   - `M_parent >= 6`: chooses shortest among:
     - Raw: `0` (1 bit) + `M_parent` bits.
     - Sparse position list (when `1 <= M_child <= 4`): `1` (1 bit for `M_parent < 8`) or `10` (`0x1`, 2 bits LSB-first, for `M_parent >= 8`) + 2-bit `(M_child - 1)` + `M_child` indices of `ceil(log2(M_parent))` bits.
     - Sparse $C(8,M)$ combinadic chunks (`M_parent >= 8` only): `11` (`0x3`, 2 bits) + `ceil(M_parent / 8)` sparse $C(8,M)$ codes.
5. **Tail Excess (`|q| >= 5`)**: Let `rem_e[0..M4-1]` be `|q[i]| - 5` for set bits of `m5`, and `E_rem = sum(rem_e)`.
   - `E_rem` prefix: `0` + 4 bits (`E_rem < 16`), `10` + 8 bits (`E_rem < 256`), or `11` + `16` bits (`8-bit` plane, `E_rem < 65536`) / `20` bits (`16-bit` plane, `E_rem < 1048576`). For 16-bit planes, the encoder guarantees `E_rem < 2^20` by incrementing the superblock's shift(s) within `[0, max_shift]` whenever the initial heuristic shift would yield `E_rem >= 2^20`.
   - **Dyadic Composition**: Recursively splits `rem_e[0..m-1]` of total sum `E` into halves `half = m >> 1` and `m - half`, emitting `EL = sum(rem_e[0..half-1])` with truncated binary coding over range `[0, E]` (`E + 1` outcomes), stopping when `m <= 1` or `E == 0`.

### 5.3 1-Cycle $C(8,M)$ Combinadic Tables

Each 8-bit byte `m ∈ [0, 255]` with popcount `p = popcount(m)` and lexicographic rank `r ∈ [0, C(8,p) - 1]` is coded as `[popcount prefix] || [truncated binary rank]`:

- **Truncated binary rank** (`p ∈ 1..7`): `b = {3, 4, 5, 6, 5, 4, 3}`, `t = {8, 4, 8, 58, 8, 4, 8}`. If `r < t`, emit `r` in `b` bits; else let `x = r + t`, emit `(x >> 1)` in `b` bits followed by `(x & 1)` in 1 bit.
- **Sparse prefix (`sp`)**: `p=0: 0 (0x00, 1b)`, `p=1: 10 (0x01, 2b)`, `p=2: 110 (0x03, 3b)`, `p=3: 11100 (0x07, 5b)`, `p=4: 11101 (0x17, 5b)`, `p=5..8: 1111 + 2b(p-5) (0x0F | ((p-5)<<4), 6b)` (all LSB-first transmission order; max codeword length 12 bits → 4,096-entry L1 decode LUT).
- **Dense prefix (`dn`)**: `dn_pcode = {0x0B, 0x03, 0x06, 0x00, 0x01, 0x02, 0x0E, 0x13, 0x2B}` with lengths `{6, 5, 4, 2, 2, 3, 4, 5, 6}` (max codeword length 9 bits → 512-entry L1 decode LUT).

---

## 6. C11 Public API (`include/quincet.h`)

Include `quincet.h` normally in headers/sources, and define `QUINCET_IMPLEMENTATION` in **one** translation unit:

```c
#define QUINCET_IMPLEMENTATION
#include "quincet.h"
```

The SIMD backend is chosen at compile time: x86-64 AVX2+BMI2 when compiled with `-mavx2 -mbmi2` (GCC/Clang) or `/arch:AVX2` (MSVC), NEON on AArch64 with GCC/Clang (`__aarch64__` and `__ARM_NEON`), and the portable C11 scalar backend otherwise, including 32-bit targets and native MSVC ARM64. All backends produce identical streams. The reference implementation requires a little-endian target and stops with `#error` on big-endian builds.

The prebuilt x86-64 CLI (`make SIMD_DISPATCH=1`, or CMake `-DQUINCET_CLI_DISPATCH=ON`) links a baseline and an AVX2+BMI2 copy of the codec and picks one at startup with CPUID (the full x86-64-v3 feature set is required for AVX2). Set `QUINCET_FORCE_BASELINE=1` to force the baseline copy, and run `quincet --backend` to see which copy is in use.

Define `QUINCET_NO_SIMD` before including to force the portable C11 scalar backend (e.g., for cross-architecture bit-exact verification or WebAssembly builds without SIMD).

### Functions

- `void quincet_init(void)` — Initializes L1 combinadic and prefix-code LUTs (idempotent; automatically called by encode/decode functions).
- `size_t quincet_max_compressed_size(int width, int height, int channels, int bit_depth)` — Returns a safe upper-bound output buffer size in bytes (including the 16-byte decoder guard).
- `int quincet_get_info(const uint8_t *in, size_t in_len, QuincetInfo *info)` — Parses the 20-byte header in $O(1)$ time. Returns `0` on success, `-1` on invalid magic/size.
- `size_t quincet_encode(const uint8_t *raw, int width, int height, int channels, int bit_depth, uint8_t *out, size_t out_cap, QuincetStats *stats)` — Encodes a full frame. Returns compressed byte count (`0` on error). `stats` is optional (`NULL` allowed). Thread-safe once `quincet_init()` has run.
- `int quincet_decode(const uint8_t *in, size_t in_len, uint8_t *out_raw, size_t out_cap)` — Decodes a full frame into `out_raw`. Returns `0` on success, `-1` on invalid arguments, a short input, a bad magic or an `out_cap` that is too small, and `-2` when the stream itself is structurally invalid (see Decoder Return Codes). On `-2` the contents of `out_raw` are unspecified. Thread-safe.
- `int quincet_decode_tile(const uint8_t *in, size_t in_len, int tx, int ty, uint8_t *tile_out)` — $O(1)$ single `32 × 32` tile decode into `tile_out` (must hold `1024 * channels * (bit_depth / 8)` bytes). Returns `0` on success, `-1` on invalid arguments or tile coordinates, `-2` on a structurally invalid stream. When the tile payload is rejected, `tile_out` is zero-filled.
- `int quincet_decode_crop(const uint8_t *in, size_t in_len, int cx, int cy, int cw, int ch, uint8_t *crop_out)` — $O(1)$ arbitrary rectangular crop decode for `(cx, cy, cw, ch)` within image bounds, touching only intersecting `32 × 32` tiles. Returns `0` on success, `-1` on invalid arguments or a crop outside the image, `-2` on a structurally invalid stream (contents of `crop_out` unspecified).

### Decoder Return Codes

| Code | Meaning |
| :-- | :-- |
| `0` | Success. |
| `-1` | Invalid arguments: null pointer, `in_len` shorter than the 20-byte header, bad magic, `out_cap` smaller than the image, or tile or crop coordinates outside the image. |
| `-2` | Invalid stream. Raised for an unsupported channel and bit-depth pair, a zero width or height, a directory mode above `3`, a global palette or directory that does not fit between the header and `payload_offset`, a `payload_offset` beyond `in_len`, a dictionary or solid-table index outside its table, a tile offset at or beyond `in_len`, a tile whose payload layout leaves the 8,320-byte tile budget, a coset length above 1,792 bytes or shorter than the shifts read, a shift outside `0..14`, a palette with more than 64 colours, a global palette index at or above `gpal_count`, an unknown colour or RGBA mode, or a row-XOR tile whose row mask lacks row 0. |

---

## 7. Formal Verification (Lean 4)

Self-contained Lean 4 (`import Init` only — zero `sorry`, zero custom axioms) formal proofs of the core algebraic transforms, lifting bijections, directory soundness, and prefix-code Kraft inequalities are provided in [`docs/lean/`](lean/README.md).
