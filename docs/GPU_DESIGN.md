# Ranset (`.rwt`) GPU Decode & Loader Architecture

**Status:** Architectural Design Specification & Defensive Prior-Art Disclosure (v1.0-draft)
**License:** [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) (specification text and architecture notes are dedicated to the public domain as royalty-free prior art to encourage independent implementations; reference implementation code remains under Apache License 2.0, see [LICENSE](../LICENSE)).
**Base Specification:** [SPEC.md](SPEC.md) (Ranset `.rwt` v1)

### Implementation Status

| Component | Status | Notes |
| --- | --- | --- |
| **Architecture A — CPU Stage 1 (`rwt_decode_tiles_to_subbands`)** | **Implemented** | `include/ranset.h` / `src/codec.c`; 8-bit integer (1/3/4 ch) only (`RWT_ERR_UNSUPPORTED` for HBD/FP16). |
| **Architecture A — Apple Metal Stage 2 (5/3 IDWT + YCoCg-R)** | **Prototype** | [`examples/metal_hybrid_bench.m`](../examples/metal_hybrid_bench.m); bit-exact verified on Apple Silicon for Le Gall 5/3 (`RGBA8` & `FP16 CHW`). |
| **Architecture A — 9/7 `float32` / FP16 Bijection / Vulkan / CUDA / WebGPU** | **Design Only** | Specified below; not yet implemented in the reference repository. |
| **Architecture B — Full GPU Compute Entropy & Wavefront MED** | **Design Only** | Specified below as architecture blueprint & defensive prior art. |
| **Optional `mode = 0x02` (32-Lane Huffman)** | **Reserved / Design Only** | Rejected deterministically (`RWT_ERR_CORRUPT`) by v1 decoders. |

## 1. Motivation & Hardware Fit

Many general-purpose image codecs (such as JPEG XL, AVIF, WebP, and PNG) optimize for compression ratio using serial entropy streams or wide spatial context windows, which typically favors CPU-side full-frame decoding before texture upload. Ranset (`.rwt`) takes a different trade-off: it eliminates cross-tile dependencies, caps tile dimensions at `512x512` (default `256x256`), and structures every entropy stream into 4 independent lanes (`Huff4+H` and `Block Q-R`).

This design enables two complementary GPU decode architectures targeting **Metal** (Apple Silicon UMA), **Vulkan** (desktop/mobile), **CUDA** (NVIDIA data-center ML), and **WebGPU** (browser):

- **Architecture A (Hybrid UMA / Thin-CPU Decode):** CPU decodes the 4-lane entropy streams into quantized subband buffers; GPU executes dequantization, multi-level 2D inverse DWT (5/3 and 9/7) in 12–16 KB on-chip SRAM, fused inverse YCoCg-R, optional FP16 bijection, and direct output to a GPU texture or ML tensor.
- **Architecture B (Full GPU Compute Decode):** GPU executes the entire tile pipeline — including 4-lane `Huff4+H` / `Block Q-R` entropy decode, 2-stage warp/SIMD-group prefix-sum scatter, anti-diagonal wavefront MED reconstruction, IDWT, and YCoCg-R — reading compressed `.rwt` tile bytes directly from device or unified memory.

## 2. Architecture A: Hybrid UMA & Direct Texture/Tensor Pipeline

Architecture A is optimal on Unified Memory Architectures (Apple Silicon M-series, AMD APUs, mobile SoCs) and high-throughput ML data loaders where CPU SIMD entropy decoding already exceeds 2–4 GB/s and zero-copy shared buffers eliminate PCIe transfer overhead.

### 2.1 Execution Split

1. **CPU Stage (Parallel Across Tiles):** Parses the `.rwt` Chunk Directory, decodes each tile's `LL` + `HF` (or `Coarse HF` + `Fine HF`) entropy streams, and performs LL MED reconstruction into a page-aligned shared buffer (`MTLResourceStorageModeShared` / Vulkan `HOST_VISIBLE | DEVICE_LOCAL` / CUDA pinned memory). For palette tiles (`RWT_TILE_FLAG_PALETTE`), the CPU either expands pixels directly or uploads the 64-entry palette + index map.
2. **GPU Compute Stage (1 Workgroup per Tile Strip / Sub-Tile):**
   - Loads quantized coefficients into threadgroup/shared SRAM.
   - Applies subband dequantization (including `bias = Q/8` for 8-bit or `off = Q/4` for HBD on `lv == 0` soft-deadzone bands).
   - Executes multi-level 2D inverse lifting (vertical then horizontal per level `actual-1` down to `0`) entirely in on-chip SRAM.
   - Fuses final-level horizontal inverse lifting with inverse YCoCg-R, optional FP16 bijection (Section 5), and direct write to `texture2d` (`rgba8unorm` / `rgba16float`) or CHW/HWC ML tensor (`fp16` / `bf16` / `fp32` with optional mean/std normalization).

### 2.2 12–16 KB On-Chip SRAM Tiling (WebGPU-Compatible)

A full `256x256` tile of `int16_t` occupies 128 KB per plane (`256 KB` for `float32` 9/7), which exceeds the **16 KB guaranteed minimum `workgroup` shared memory limit in WebGPU** (and limits occupancy on 32–48 KB Metal/CUDA/Vulkan SMs). To fit strictly within **12–16 KB of SRAM** per workgroup while avoiding redundant global memory round-trips:

- **Coarse Levels (`lv >= 1`, `<= 128x128`):** Processed per level in overlapping vertical strips of width `W_s = 32` columns (with 2-column halo for 5/3 or 4-column halo for 9/7 on each side). For `lv = 1` (`128` rows), a `32 x 128` `int16_t` strip requires `8 KB` (`16 KB` in `float32` using `W_s = 32, H_s = 128` or `12 KB` with `W_s = 24`).
- **Finest Level (`lv = 0`, `256x256`) Fused Vertical-Horizontal-Color Strip:**
  - Each workgroup processes a `16`-column (or `32`-column for `int16_t`) vertical strip of height `256` with symmetric halo clamping.
  - **5/3 `int16_t`:** `32 cols x 256 rows x 2 B = 16 KB` (or `24 cols = 12 KB`).
  - **9/7 `float32`:** Split into two `128`-row vertical slabs with an 8-row lifting overlap (`136 rows x 24 cols x 4 B = 12.75 KB`), keeping peak shared memory **strictly $\le 16$ KB** across Metal, Vulkan, CUDA, and WebGPU.
  - Once the vertical pass completes in SRAM, horizontal inverse lifting runs across each row in registers/warp-shuffle (`simd_shuffle` / `__shfl_sync` / `subgroupShuffle`) and fuses directly into inverse YCoCg-R and final texture/tensor store.

### 2.3 Reference C11 Stage 1 API & Apple Metal Prototype

The reference library exposes the Stage 1 CPU-to-UMA subband decoder in `include/ranset.h` (`src/codec.c`):

- **`rwt_tile_subband_meta_t` (32 bytes, GPU-aligned):** Per-tile metadata struct (`tx`, `ty`, `tw`, `th`, `levels`, `flags`, `wavelet_type`, `reserved`) designed for direct shared-buffer binding in Metal/Vulkan/CUDA/WebGPU shaders.
- **`rwt_decode_tiles_to_subbands(buf, size, opts, out_planes, out_planes_elems, plane_stride_elems, out_meta, max_tiles, out_info)`:** Decodes 8-bit integer (1/3/4-channel) tile entropy streams + LL MED unpack (+ dequantization if lossy) directly into a caller-provided planar `int16_t` UMA buffer, skipping CPU IDWT, inverse YCoCg-R, and deblocking (`opts->deblock` is ignored; `opts->threads` and `opts->verify_crc` are honored; HBD and `float16` bitstreams return `RWT_ERR_UNSUPPORTED`). Tile `idx`, channel `c` starts at `out_planes + ((size_t)idx * channels + c) * plane_stride_elems` with row stride `out_meta[idx].tw`. Palette tiles (`flags & RWT_TILE_FLAG_PALETTE`) write raw 8-bit pixel values (`0..255`) as `int16_t` with `levels == 0`.

[`examples/metal_hybrid_bench.m`](../examples/metal_hybrid_bench.m) implements Architecture A end-to-end on Apple Silicon using `MTLResourceStorageModeShared` buffers and three Metal compute stages: `rwt_idwt53_vert` (`32×8` threadgroup with `256×32` `short` = `16 KB` `threadgroup` SRAM), `rwt_idwt53_horiz` (`lv >= 1`), and fused Level-0 horizontal 5/3 IDWT + inverse YCoCg-R (`rwt_idwt53_horiz_ycocg_rgba8` writing `RGBA8Unorm` `MTLTexture`, and `rwt_idwt53_horiz_ycocg_fp16_chw` writing contiguous `FP16 [3, H, W]` CHW `MTLBuffer`).

**Verified Real-Hardware Measurements (Apple M5 Max, `DIV2K_0801` 2040×1356, lossless 5/3, 30-run median):**

| Stage / Mode | Median Time | Throughput / Verification |
| :--- | ---: | :--- |
| CPU MT Baseline (`rwt_decode`) | `1.070 ms` | Full CPU reference |
| Hybrid Stage 1 (CPU MT → UMA `MTLBuffer`) | `0.742 ms` | `rwt_decode_tiles_to_subbands()` |
| Hybrid Stage 2 (Metal GPU → `RGBA8` `MTLTexture`) | `0.433 ms` wall (`0.290 ms` GPU) | `0` pixel mismatches vs CPU |
| Hybrid Stage 2 (Metal GPU → `FP16 CHW` `MTLBuffer`) | `0.384 ms` wall (`0.231 ms` GPU) | `0` mismatches vs CPU |
| **Pipelined (theoretical `max(S1, S2)`)** | **`0.742 ms`** | **`1,347 FPS` (`3.73 GP/s`), single-buffer bound, `0` mismatches** |

## 3. Architecture B: Full GPU Compute Decode

Architecture B moves entropy decoding onto the GPU so compressed `.rwt` payloads (or GPU-Direct Storage / `MTLIOCommandQueue` reads) flow directly into GPU memory without CPU decompression.

### 3.1 Per-Stream 4-Lane Entropy Decode (`mode = 0x00` & `mode = 0x01`)

Each workgroup (1 warp / 32 threads in Metal/CUDA/WebGPU, or 1 subgroup of 32/64 threads in Vulkan) decodes one tile plane stream (or multiple streams in parallel across warps):

1. **LUT Construction (`Huff4+H`, `mode = 0x00`):** 32 threads cooperatively expand the `<= 66` `(sym, len)` pairs into the 2048-entry (4 KB) `uint16_t` decode LUT in shared memory in `< 64` cycles.
2. **4-Lane Parallel Symbol Decode:** Threads `0..3` of a warp independently decode `lane_data[0..3]` in batches of 512 tokens (128 tokens per lane) into a 512-byte shared-memory `sym_buf` (interleaving `lane_id + 4 * k`). All 4 lanes run completely branch-free without cross-lane synchronization during the batch.
3. **2-Stage `simd_prefix_exclusive_sum` for Shared `extra_data` & Zero-Run Scatter:**
   - Because `extra_data` is a single shared LSB-first bitstream consumed sequentially across tokens `0..511`, and zero-run tokens (`sym >= 34` for i16, `>= 52` for i32) advance the output write cursor by variable lengths `run = 2^r + extra`, the warp parallelizes token expansion in two lockstep prefix-sum stages across 32 threads (16 tokens per thread, or 16 iterations of 32 tokens):
   - **Stage 1 (Extra-Bit Offset Scan):** Each thread looks up `eb = RWT_TOK_EB[sym]` for its token, computes `bit_off = simd_prefix_exclusive_sum(eb)` across the 32-thread SIMD group (plus the running `extra_bit_cursor`), and reads its `eb` bits directly in parallel from `extra_data` using a 64-bit unaligned bit-extract at `bit_off`.
   - **Stage 2 (Output Position Scan & Scatter):** Each thread computes its output advance `step = is_zrun(sym) ? (RWT_TOK_BASE[sym] + extra) : 1` and its write index `dst_pos = out_cursor + simd_prefix_exclusive_sum(step)`. Non-zero coefficient tokens scatter `zigzag_decode(base + extra)` to `linear[dst_pos]` (with `linear[]` pre-zeroed so zero-run tokens perform zero writes).
4. **Block Q-R (`mode = 0x01`) on GPU:** Thread 0 parses the compact block headers (`bmode`, `k`, `gmask`, `smask[]`) and remainder bit offsets from `hdr_r_data`, while threads `0..3` decode the 4 `q_lane_data[0..3]` streams in parallel (`ctz` on 64-bit accumulators) and combine with remainders read via parallel prefix-summed bit offsets.

### 3.2 Anti-Diagonal Wavefront MED Reconstruction

The LL subband (`ll_w x ll_h`, typically `32x32` for a `256x256` tile with `levels = 3`) has a 2D causal dependency `(left, top, top-left)`. On a GPU, a single `32x32` LL subband is reconstructed in `ll_w + ll_h - 1 = 63` lockstep wavefront steps with **zero global memory traffic**:

- Load the `32x32` LL residuals into 2 KB (`int16_t`) or 4 KB (`int32_t`) of shared memory.
- For anti-diagonal `d = 0 .. (ll_w + ll_h - 2)`:
  - Up to `min(d + 1, ll_w, ll_h, ll_w + ll_h - 1 - d)` threads execute in parallel, where thread `tid` processes `(x, y)` with `x + y == d`.
  - All three causal neighbors `(x-1, y)`, `(x, y-1)`, and `(x-1, y-1)` lie on anti-diagonals `d-1` and `d-2` and are guaranteed ready after a single `simdgroup_barrier` / `__syncwarp()`.
  - Because `ll_w <= 32`, the entire wavefront fits inside a **single 32-thread warp/SIMD-group**, requiring no workgroup-wide barriers.

### 3.3 Optional Future 32-Lane Entropy Mode (`mode = 0x02`)

For future v2/extension streams explicitly targeting maximum GPU occupancy (100% warp utilization during Huffman decode with zero idle lanes), `mode = 0x02` is reserved for a **32-lane Canonical Huffman (`Huff32+H`)** format:

- Identical `HybridUint` alphabet (`48` / `66` symbols), `MAX_BITS = 11`, and 4 KB LUT as `mode = 0x00`.
- Replaces `lane_bytes[4]` with `lane_bytes[32]` (`token t` assigned to lane `t & 31`), and optionally partitions `extra_data` per lane (`extra_bytes[32]`) to eliminate Stage 1 cross-lane bit-offset scans.
- Because `mode = 0x02` is cleanly separated by the 1-byte stream mode header, v1 decoders deterministically reject it (`RWT_ERR_CORRUPT`) rather than misinterpreting data, while v2 GPU decoders achieve 32-wide lockstep Huffman decoding per warp.

## 4. API Mapping & WebGPU 16 KB Compatibility

| Primitive | Metal (Apple Silicon) | Vulkan (SPIR-V) | CUDA | WebGPU (WGSL) |
| --- | --- | --- | --- | --- |
| Warp / Subgroup | `simdgroup` (32) | `VK_KHR_shader_subgroup` (32/64) | Warp (32) | `subgroups` extension (or shared-mem scan fallback) |
| Prefix Sum | `simd_prefix_exclusive_sum` | `subgroupExclusiveAdd` | `__shfl_up_sync` Hillis-Steele | `subgroupExclusiveAdd` / workgroup Blelloch scan |
| On-Chip SRAM | `threadgroup` (32 KB) | `shared` (32–48 KB) | `__shared__` (48–164 KB) | `var<workgroup>` (**16 KB min guaranteed**) |
| Direct I/O | `MTLIOCommandQueue` + UMA | `VK_EXT_external_memory_host` | cuFile / GPUDirect Storage | `GPUBuffer` mapped staging + `copyBufferToTexture` |

**WebGPU 16 KB Budget Verification:**
- **Architecture A (IDWT + YCoCg-R):** `12.75 KB` peak (`136 x 24 x 4 B` for 9/7 `f32` vertical slab, or `12 KB` for 5/3 `i16` `256 x 24 x 2 B`) — fits comfortably under the 16 KB WGSL `maxComputeWorkgroupStorageSize` default limit.
- **Architecture B (Entropy + MED):** `4 KB` (Huffman LUT) + `0.5 KB` (`sym_buf[512]`) + `4 KB` (LL `32x32` `i32` MED buffer) + `0.5 KB` (scan scratch) = **`9.0 KB`** total, leaving headroom for double-buffered lane prefetching within 16 KB.

## 5. FP16 Bijection Fusion

For HDR textures (`RWT_FLAG_FLOAT`, `bit_depth == 16`), the GPU fuses the inverse `ordered_u16_to_f16` bijection directly into the final YCoCg-R epilogue before writing `half4` (`rgba16float`) to texture or tensor memory:

```metal
inline half ordered_u16_to_half(uint16_t u) {
    uint16_t mask = uint16_t(((u >> 15) - 1u) | 0x8000u);
    return as_type<half>(uint16_t(u ^ mask));
}
```

In lossy mode, the integer result is clamped to `[0x0400, 0xFBFF]` prior to `ordered_u16_to_half`, guaranteeing finite IEEE 754 `half` outputs in 4 ALU instructions (`shr`, `sub`, `or`, `xor` + bitcast) with zero lookup tables and zero branch divergence. In lossless mode, clamping to `[0, 0xFFFF]` preserves `±0.0`, subnormals, `±Inf`, and `NaN` bit-identically into `r16uint`/`rgba16uint` or raw `half` storage buffers.

## 6. Defensive Prior-Art Disclosure Summary

This specification's text and architecture notes are dedicated to the public domain under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) as defensive prior art (while reference implementation code remains under the Apache License, Version 2.0, see [LICENSE](../LICENSE)), covering the combination of:
1. A hybrid UMA/GPU wavelet decode pipeline pairing CPU 4-lane entropy decoding with $\le 16$ KB on-chip SRAM strip-tiled 2D inverse 5/3 and 9/7 lifting fused directly with inverse YCoCg-R and GPU texture/ML-tensor output.
2. Full GPU compute decoding of 4-lane Canonical Huffman (`Huff4+H`) and 4-lane Block Quotient-Remainder (`Block Q-R`) streams using a 2-stage SIMD-group `prefix_exclusive_sum` to parallelize shared `extra_data` bit extraction and zero-run scatter without serial loops.
3. Single-warp anti-diagonal wavefront MED reconstruction for wavelet `LL` subbands inside shared memory, combined with a reserved 32-lane (`mode = 0x02`) warp-aligned Huffman extension.
4. Register-level GPU shader fusion of the branchless order-preserving `ordered_u16_to_f16` bijection (with `[0x0400, 0xFBFF]` finite clamping in lossy mode) directly into inverse YCoCg-R `rgba16float` / FP16 tensor writes.
