# Quincet (`.qnc`)

**Quincet** is a single-header C11 lossless image codec (`include/quincet.h`) engineered for high-throughput decoding, $O(1)$ arbitrary rectangular random-access cropping, and strong compression across natural photography, 16-bit scientific/DEM data, and UI/pixel-art — **without rANS, FSE, Huffman, Golomb-Rice, LZ77, or classical 5/3 wavelets**.

Inspired by the peacock mantis shrimp (*Odontodactylus scyllarus*): a compact, zero-dependency structure delivering strike-fast decode and multi-spectral precision.

## Key Properties

- **Single-header C11 (`#define QUINCET_IMPLEMENTATION`)**: Zero external dependencies, thread-safe API (including the first call that builds the lookup tables), clean under `-Wall -Wextra -Werror` and ASan/UBSan.
- **No classical entropy coder**: Replaces rANS/Huffman/LZ77 with **Centered Coset Noise-Floor Split** (4×4 micro-blocks with $\Delta s$) and **1-cycle $C(8,M)$ combinadic support + nested Submask64**.
- **Single-axis Quincunx Red-Black Nonlinear Lifting**:
  - 8-bit (`Gray8`, `RGB8`, `RGBA8`): 3-level `Med4_3L` nonlinear lifting + exact orthogonal `YCoCg-3` ($\Delta = 0$) & 1-pass fractional $SL(3,\mathbb{Z})$ color shear.
  - 16-bit (`Gray16`): 3-level Deslauriers–Dubuc `CubicRB-3L` lifting.
  - UI / Pixel-Art: 64-color Order-Statistic Monoid + Row-XOR closure.
- **$O(1)$ Random-Access Tile Directory**: Independent 32×32 tiles with Inline-Solid, Tile Dedup, and compact `D8U16`/`DICT8`/`DICT16`/`FLAT32` directory modes (`quincet_decode_tile` and arbitrary `quincet_decode_crop`: about **5 µs** per tile-aligned 32×32 crop on ARM64 NEON, about 20 µs when the crop straddles four tiles).
- **Arbitrary Dimensions**: Any width/height from `1×1` up to `65535×65535` (non-multiple-of-32 edges handled transparently via edge-replication padding).
- **Cross-Architecture Bit-Exact Stream Identity**: ARM64 NEON, x86_64 AVX2+BMI2, and portable C11 scalar backends produce **byte-for-byte identical `.qnc` streams**.

## Real-Image Benchmarks (Apple Silicon M5 Max, 1 Thread)

![Lossless Image Codecs: Throughput vs. File Size (Kodak 24, 1T)](docs/assets/lossless_scatter.svg)

### Kodak PhotoCD (24 images aggregate, RGB8, 1T)

| Codec | bpp | Ratio vs PNG | 1T Enc (MiB/s) | 1T Dec (MiB/s) | 32×32 Crop (aligned / unaligned) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Quincet (ARM64 NEON)** | **10.67** | **0.80×** | **291** | **574** | **5.06 / 20.42 µs** |
| Quincet (Scalar C11) | 10.67 | 0.80× | 235 | 415 | 6.98 / 28.17 µs |
| NOI *(sibling 0-SIMD C11)* | 10.85 | 0.81× | 595 | 614 | 4.75 / 19.22 µs |
| QOI | 13.98 | 1.04× | 659 | 896 | — |
| PNG (level 6) | 13.44 | 1.00× | 77 | 325 | — |
| WebP Lossless | 9.60 | 0.71× | 8.8 | 254 | — |
| JPEG 2000 (Reversible) | 9.57 | 0.71× | 27 | 27 | — |
| JPEG XL (`-e 1`) | 10.92 | 0.81× | 1,296 | 161 | — |
| JPEG XL (`-e 7`) | 8.58 | 0.63× | 4.1 | 25 | — |

Throughput is uncompressed pixel bytes per second in MiB/s (1 MiB = 1,048,576 bytes). A crop is *aligned* when it covers exactly one 32×32 tile and *unaligned* when it straddles four tiles. Method and raw data: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Diverse Real Images (Full Original Dimensions, ARM64 NEON, 1T)

| Image | Format | Quincet bpp | Ratio vs PNG | Enc / Dec (MiB/s) | 32×32 Crop (aligned / unaligned) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `DIV2K_0801` (`2040×1356`) | RGB8 | 11.03 | 0.81× | 279 / 525 | 5.46 / 21.88 µs |
| `Web_apple` (`1313×4755`) | RGB8 | 2.16 | 0.95× | 1,021 / 1,856 | 1.59 / 6.73 µs |
| `Game_Xjump` (`542×699`) | RGB8 | 0.15 | 0.72× | 8,029 / 13,986 | 0.86 / 3.50 µs |
| `DEM16_lunar` (`1024×1024`) | Gray16 | 7.95 | 0.77× | 654 / 806 | 2.36 / 9.70 µs |
| `Icon_address_book` (`512×512`) | RGBA8 | 2.82 | 1.28× | 904 / 1,998 | 1.87 / 7.68 µs |

## Quick Start

### Build & Test

```sh
make
make test
make test-san   # AddressSanitizer + UndefinedBehaviorSanitizer
make SIMD_DISPATCH=1 test-dispatch   # x86-64 only: CLI that picks AVX2+BMI2 or baseline at startup
```

Or with CMake:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

### CLI Usage

Supports Netpbm `PGM` (P5, 8-bit/16-bit), `PPM` (P6, RGB8), and `PAM` (P7, Gray8/Gray16/RGB8/RGBA8):

```sh
./build/quincet encode input.ppm output.qnc
./build/quincet info   output.qnc
./build/quincet decode output.qnc decoded.ppm
./build/quincet crop   output.qnc 128 64 256 256 crop.ppm
```

### C API

```c
#define QUINCET_IMPLEMENTATION
#include "quincet.h"

quincet_init();

size_t cap = quincet_max_compressed_size(width, height, channels, bit_depth);
uint8_t *buf = malloc(cap);
size_t len = quincet_encode(pixels, width, height, channels, bit_depth, buf, cap, NULL);

/* Full decode */
quincet_decode(buf, len, decoded_pixels, raw_bytes);

/* O(1) arbitrary rectangular crop decode */
quincet_decode_crop(buf, len, cx, cy, cw, ch, crop_pixels);
```

## Documentation

- [Bitstream & Algorithm Specification (`docs/SPEC.md`)](docs/SPEC.md)
- [Real-Image Benchmarks (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md)
- [Formal Verification Proofs in Lean 4 (`docs/lean/`)](docs/lean/README.md)

## License

- Code: licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT), at your option (`SPDX-License-Identifier: Apache-2.0 OR MIT`).
- Documentation (README, specifications and other docs): dedicated to the public domain under [CC0 1.0 Universal](LICENSE-CC0).
