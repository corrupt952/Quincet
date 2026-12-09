# Ranset (`.rwt`)

[![CI](https://github.com/corrupt952/Ranset/actions/workflows/ci.yaml/badge.svg)](https://github.com/corrupt952/Ranset/actions/workflows/ci.yaml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/corrupt952/Ranset/blob/main/examples/colab_div2k_sr_pytorch.ipynb)

Zero-dependency, royalty-free C11 **tiled wavelet + 4-way interleaved Huffman** image codec and zero-copy DAG container — built for **fast ROI crops, sub-millisecond $O(1)$ multi-resolution thumbnails, and multi-layer streaming** in a single header (`dist/ranset.h`).

## Why Ranset?

Modern codecs like JPEG XL and AVIF prioritize maximum compression efficiency with rich context models and larger codebases. Ranset targets a complementary trade-off: **HTJ2K-class wavelet random access and multi-layer DAGs with `stb`-style single-header ergonomics**.

- **Unified Lossless & Lossy**: Reversible YCoCg-R + 2D lifting wavelets (Le Gall 5/3 exact integer lossless at `q=100`, continuous-`float` CDF 9/7 default for lossy) + per-tile Palette bypass for UI/screenshots.
- **4-Stream Canonical Huffman & Block Q-R**: 100% patent-free 4-stream Canonical Huffman (`MAX_BITS=11`, 4 KB L1-resident LUT, HybridUint) with automatic 4-lane capped-unary Block Q-R fast mode for dense high-frequency subbands.
- **Zero-Copy DAG Container (`.rwt`)**: Fixed 64-byte header (`RWT1`), $O(1)$ chunk/edge directory, 64-byte aligned payloads in 2D Hilbert curve order for HTTP `206 Partial Content` locality, and nested `.rwt` layers (16-bit DEM/Depth, discrete masks, EXIF/ICC/XMP, pyramid overviews).
- **Multi-Frame & ML Dataset Container (`SEQ1`)**: v1-backward-compatible sequence/dataset extension (`rwt_seq_*` API in `src/seq.c`) with prefix index placement for 1-RTT HTTP `206` streaming, cross-frame DAG tile deduplication, and 16-byte-aligned `RWT_META_TENSOR` payloads.
- **Hybrid GPU/UMA Decode**: `rwt_decode_tiles_to_subbands()` decodes entropy streams + LL MED directly into shared UMA buffers so GPU compute shaders (see [`examples/metal_hybrid_bench.m`](examples/metal_hybrid_bench.m)) finish 2D IDWT + inverse YCoCg-R directly into textures or `FP16 CHW` tensors.
- **High Bit Depth & `float16`**: Supports 1/3/4 channels, 8/10/12/16-bit integer, and bit-exact lossless IEEE 754 `float16`.
- **Portable SIMD & Native Threading**: C11 `vector_size(16)` SIMD (ARM64 NEON, x86_64 SSE/AVX, WASM SIMD128) + macOS GCD / Win32 Threadpool / POSIX `pthreads`.

### Trade-offs & Limitations

- **White Noise & Spatially Uncorrelated Data**: Like other spatial-transform codecs, Ranset performs poorly on white noise, heavy grain, or spatially uncorrelated tensors (such as noisy `FP16` feature maps), where 2D wavelets do not decorrelate adjacent samples and general-purpose compressors (`zlib` / `zstd`) can be smaller.
- **Minimum Size & Ultra-Low-Bitrate Delivery**: Ranset omits heavy serial context modeling in favor of fast parallel decode and $O(1)$ random access; lossless files are typically ~12–14% larger than JPEG XL, and ultra-low-bitrate lossy web delivery is better served by AVIF / JPEG XL.
- **Temporal Video Compression**: `SEQ1` uses all-intra frames with cross-frame tile deduplication rather than motion-compensated P/B frames. Continuous full-frame motion compresses less tightly than temporal video codecs, trading size for $O(1)$ arbitrary frame and ROI access.
- **Small Flat UI / Icon Assets**: On very small or highly repetitive 8-bit UI images, PNG (`DEFLATE`) can still be slightly smaller and faster than tiled palette encoding.

## Quick Start

### 1. Single-Header Drop-In (`dist/ranset.h`)

Download `ranset.h` from [GitHub Releases](https://github.com/corrupt952/Ranset/releases) (or run `make single-header`):

```c
#define RANSET_IMPLEMENTATION
#include "ranset.h"

// Encode RGB888 buffer
rwt_image_t img = { width, height, 3, 8, rgb_pixels, 0 };
uint8_t *buf = NULL;
size_t size = 0;
rwt_encode(&img, NULL, &buf, &size);

// Full decode, ROI crop, or 1/8 thumbnail
rwt_image_t full, crop, thumb;
rwt_decode(buf, size, NULL, &full);
rwt_decode_region(buf, size, (rwt_rect_t){200, 150, 256, 256}, NULL, &crop);
rwt_decode_scaled(buf, size, 3 /* 1/8 */, NULL, &thumb);

rwt_image_free(&full);
rwt_image_free(&crop);
rwt_image_free(&thumb);
free(buf);
```

### 2. Build, Test & CLI

```bash
make all            # builds ./build/ranset CLI and ./build/libranset.{dylib,so}
make test           # runs unit & integration test suites
make test-asan      # runs all test suites under AddressSanitizer + UBSan
make test-tsan      # runs multi-threaded codec & SEQ1 tests under ThreadSanitizer
make test-cli       # runs CLI integration tests under ASan
make single-header  # regenerates & verifies dist/ranset.h
```

Or with CMake:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

CLI examples:

```bash
./build/ranset encode input.ppm output.rwt -q 85
./build/ranset decode output.rwt decoded.ppm
./build/ranset decode output.rwt crop.ppm --roi 200,150,512,512
./build/ranset decode output.rwt thumb.ppm --scale 8
./build/ranset decode output.rwt roi_thumb.ppm --roi 200,150,512,512 --scale 2
./build/ranset info output.rwt
./build/ranset seq-pack seq.rwt frame0.ppm frame1.ppm -q 100 --dedup --fps 24/1
./build/ranset seq-info seq.rwt
./build/ranset seq-decode seq.rwt out.ppm --frame 1 --roi 200,150,512,512 --scale 2 --verify-crc
```

### 3. Try in Google Colab (Free T4 GPU)

Run the end-to-end DIV2K 4× Super-Resolution PyTorch DataLoader & `SEQ1` benchmark directly in your browser: [`examples/colab_div2k_sr_pytorch.ipynb`](examples/colab_div2k_sr_pytorch.ipynb) ([Open in Colab](https://colab.research.google.com/github/corrupt952/Ranset/blob/main/examples/colab_div2k_sr_pytorch.ipynb)).

## Architecture

![Ranset (.rwt) Container & Codec Architecture](docs/assets/architecture.svg)

- **Container**: Every `.rwt` file starts with a fixed 64-byte `RWT1` header followed by an $O(1)$ Chunk Directory and a typed DAG Edge Table (`TILE_GRID`, `OVERVIEW`, `DEPTH`, `ALPHA`, `META`, `SEQ`, plus `0x8000..0xFFFF` reserved for private/user-defined extensions). Tile payloads are 64-byte aligned and physically laid out along a 2D Hilbert curve so adjacent tiles coalesce into contiguous `mmap` / HTTP `206` reads (assisted by `rwt_container_roi_ranges()`, `rwt_seq_roi_ranges()`, and `rwt_merge_byte_ranges()`).
- **Tile Codec**: Each independent tile (default `256×256`, L2 cache-resident) automatically selects either the **YCoCg-R → 2D Lifting Wavelet → 4-Way Huffman / Block Q-R** path or the **Palette + Row/Left Delta** bypass (`≤ 64` unique colors).
- **Specifications & Design Docs**: See [`docs/SPEC.md`](docs/SPEC.md) for the `.rwt` v1 binary specification, [`docs/SEQ_SPEC.md`](docs/SEQ_SPEC.md) for the `SEQ1` multi-frame and ML dataset extension, and [`docs/GPU_DESIGN.md`](docs/GPU_DESIGN.md) for Hybrid UMA and Full GPU compute decode architectures.

## Benchmarks

> **Note:** These are author-run benchmarks focused on Ranset's target workloads (tiled ROI crops, 1/8 wavelet previews, and lossless random access) and may therefore favor Ranset over general-purpose codecs or default binding settings. Please benchmark on your own datasets and hardware before drawing conclusions.

### Lossless Codec Comparison (`DIV2K_0801`, 2040×1356, bit-exact)

Measured in-memory (`bytes -> uint8 HxWx3`, zero CLI overhead, Apple Silicon ARM64, 3-run median):

![Lossless Codec Speed vs. Size Trade-off (DIV2K_0801, 1T)](docs/assets/benchmark_lossless.svg)

| Codec | Size (KB) | Full Decode 1T | Full Decode MT | 256×256 ROI Crop (1T) | 1/8 Thumbnail |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Ranset (5/3)** | **3,544.0** | **10.46 ms** | **1.07 ms** | **0.97 ms** | **0.34 ms** |
| HTJ2K (`OpenJPH`) | 3,573.7 | 34.60 ms | — | 34.60 ms | 0.52 ms |
| JPEG XL (`libjxl`) | 3,107.3 | 171.56 ms | 18.58 ms | — | — |
| QOI | 5,250.2 | 7.95 ms | — | 7.91 ms | 7.93 ms |
| PNG (`libpng`) | 4,618.4 | 26.61 ms | — | 26.65 ms | 26.70 ms |

For reference on the same machine, a lossy JPEG (`q=95`) 256×256 ROI crop took `6.51 ms`.

### Lossy Codec Comparison (`DIV2K_0801`, 2040×1356, CDF 9/7 `q=85`)

| Codec | Size (KB) | PSNR | Full Decode 1T | Full Decode MT |
| :--- | ---: | ---: | ---: | ---: |
| **Ranset (9/7, `q=85`)** | **792.8** | 41.01 dB | **10.19 ms** | **1.09 ms** |
| HTJ2K (`OpenJPH`) | 817.3 | 41.53 dB | 21.70 ms | — |

### Cross-Platform Single-Thread Decode (`DIV2K_0801`, 2040×1356)

Standalone 1T decode measurements on x86_64 hosts (kept separate from the Apple Silicon multi-codec comparison above):

| Host / Target | Lossless (5/3) | Lossy `q=85` (5/3) | Lossy `q=85` (9/7) |
| :--- | ---: | ---: | ---: |
| AMD Zen 5 (AVX2) | 16.81 ms | 10.11 ms | 15.64 ms |
| AMD Zen 5 (SSE2) | 17.57 ms | 11.27 ms | 16.68 ms |
| Intel Celeron N5105 (GCC 14) | 56.07 ms | 35.03 ms | 47.76 ms |

### ML Dataloader (DIV2K 4× Super-Resolution, Google Colab Free T4)

End-to-end 4× SR training on 100× 2K lossless images (80 steps = 1,280 random `256×256` crops, PSNR `23.85 dB` with bit-exact `0.0000 dB` difference; 3-way `PNG == 100× .rwt == 1-file SEQ1` full/ROI bit-exactness and 100/100 `RWT_META_TENSOR` labels verified; disk size `449.51 MB` PNG → `355.43 MB` for 100× `.rwt` [`-20.9%`] / `355.44 MB` for 1-file `SEQ1` [`-20.9%`, `+12.0 KB` vs 100× `.rwt`], `rwt_seq_open()` latency `22.6 µs` with 0 heap allocations):

| Loader | Total Time | Data Time | GPU Time | Throughput | Speedup (vs 2T PNG) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| PIL PNG (1T) | 129.15 s | 126.92 s (98.3%) | 2.23 s | 9.9 crops/s | 0.83× |
| PIL PNG (2T) | 107.09 s | 104.86 s (97.9%) | 2.23 s | 12.0 crops/s | 1.00× |
| **Ranset 100× `.rwt` (2T)** | **8.48 s** | **6.25 s (73.7%)** | **2.22 s** | **151.0 crops/s** | **12.63×** |
| **Ranset 1-file `SEQ1` (1T)** | **7.98 s** | **5.75 s (72.1%)** | **2.22 s** | **160.5 crops/s** | **13.42×** |
| **Ranset 1-file `SEQ1` (2T)** | **8.19 s** | **5.97 s (73.0%)** | **2.21 s** | **156.4 crops/s** | **13.08×** |

In pure DataLoader microbenchmarks on the same dataset (960 random `256×256` crops), 1T ran in `4.16 s` (`231.0 crops/s`) for 100× `.rwt` and `4.39 s` (`218.7 crops/s`, `21.5×` vs PIL `94.54 s` / `21.2×` vs OpenCV `92.86 s`) for 1-file `SEQ1`; 2T ran in `3.67 s` (`261.8 crops/s`) for 100× `.rwt` and `3.66 s` (`262.2 crops/s`, `21.3×` vs PIL `77.92 s` / `20.9×` vs OpenCV `76.54 s`) for 1-file `SEQ1` (with `PyTorch DataLoader(num_workers=2)` `SEQ1` smoke test at `128 crops` in `0.69 s` / `186.6 crops/s`).

One-time lossless conversion (`100×` 2K PNG) took **27.54 s** for 100× `.rwt` and **21.54 s** for 1-file `SEQ1` on Colab Free T4 (2 vCPU). Converting once to lossless `.rwt` / `SEQ1` stores full images in less disk space than PNG while supporting arbitrary runtime ROI crop sizes and coordinates (`rwt_decode_region`, `rwt_decode_region_scaled`, `rwt_seq_decode_region_into`, `rwt_seq_decode_region_scaled_into`) and native 1/2–1/8 previews (`rwt_decode_scaled`, `rwt_seq_decode_scaled`) without needing to pre-slice fixed patches.

Reproduce directly on Colab Free T4: [`examples/colab_div2k_sr_pytorch.ipynb`](examples/colab_div2k_sr_pytorch.ipynb) ([Open in Colab](https://colab.research.google.com/github/corrupt952/Ranset/blob/main/examples/colab_div2k_sr_pytorch.ipynb)).

### Hybrid GPU/UMA Decode (Apple M5 Max, Metal)

Measured via [`examples/metal_hybrid_bench.m`](examples/metal_hybrid_bench.m) on `DIV2K_0801` (2040×1356, lossless 5/3, 30-run median, `0` pixel mismatches against bit-exact CPU reference):

| Stage / Mode | Median Time | Notes |
| :--- | ---: | :--- |
| CPU MT Baseline (`rwt_decode`) | `1.070 ms` | Full CPU entropy + IDWT + YCoCg-R |
| Hybrid Stage 1 (CPU MT → UMA) | `0.742 ms` | `rwt_decode_tiles_to_subbands()` into shared `MTLBuffer` |
| Hybrid Stage 2 (Metal → `RGBA8` `MTLTexture`) | `0.433 ms` wall (`0.290 ms` GPU) | 2D 5/3 IDWT + fused YCoCg-R in `threadgroup` SRAM |
| Hybrid Stage 2 (Metal → `FP16 CHW` tensor) | `0.384 ms` wall (`0.231 ms` GPU) | Direct `[3, H, W]` `half` `MTLBuffer` output |
| **Pipelined (theoretical `max(S1, S2)`)** | **`0.742 ms`** | **`1,347 FPS` (`3.73 GP/s`), single-buffer bound, `0` mismatches** |

### `SEQ1` Zero-Copy `mmap` Dataset

Measured on a lossless `SEQ1` archive containing `DIV2K_0801` + 3 Kodak images (`+530 B` total container overhead):

- `rwt_seq_open` (`mmap`, zero heap allocations): **`3.00 µs`**
- Random `256×256` ROI crop (`rwt_seq_decode_region_into`): **`1.084 ms/crop`** (1T) / **`0.322 ms/crop`** (MT, **`3,101 crops/s`**)
- `1/8` wavelet thumbnail (`rwt_seq_decode_scaled`): **`0.12 ms`**

## Repository Layout

- `include/ranset.h` — Public C11 API header (codec, DAG container, `SEQ1`, and hybrid subband decode)
- `src/` — Canonical C11 implementation (`entropy.c`, `transform.c`, `container.c`, `codec.c`, `seq.c`, `cli.c`, `rwt_internal.h`)
- `dist/ranset.h` — Standalone single-header distribution (generated by `scripts/make_single_header.py` via `make single-header`)
- `tests/` — Zero-dependency C11 test harness and unit/integration suites (`test_entropy.c`, `test_transform.c`, `test_container.c`, `test_codec.c`, `test_seq.c`)
- `examples/` — Reproducible Google Colab PyTorch SR notebook ([`colab_div2k_sr_pytorch.ipynb`](examples/colab_div2k_sr_pytorch.ipynb)) and Apple Metal Hybrid UMA benchmark ([`metal_hybrid_bench.m`](examples/metal_hybrid_bench.m))
- `docs/` — Normative specifications ([`SPEC.md`](docs/SPEC.md), [`SEQ_SPEC.md`](docs/SEQ_SPEC.md), [`GPU_DESIGN.md`](docs/GPU_DESIGN.md)) and diagrams ([`architecture.svg`](docs/assets/architecture.svg), [`benchmark_lossless.svg`](docs/assets/benchmark_lossless.svg))

## License

- **Reference implementation code**: Apache License 2.0 — see [`LICENSE`](LICENSE).
- **Specifications under `docs/`**: [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) (public domain).
