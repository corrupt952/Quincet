# Quincet (`.qnc`) Benchmarks

> **License**: This documentation is dedicated to the public domain under [CC0 1.0 Universal](../LICENSE-CC0). The codec implementation is dual-licensed under [Apache-2.0](../LICENSE-APACHE) OR [MIT](../LICENSE-MIT).

All measurements below are **single-threaded (1T)** in-memory benchmarks on **Apple Silicon (Apple M5 Max, macOS 27.2.1, Apple clang 21.0.0, `-O3 -std=c11 -mcpu=apple-m4`)**, verifying bit-exact lossless round-trip recovery (`memcmp == 0`) on every image. Throughput is reported in uncompressed MiB/s ($1024^2$ bytes/s).

**Method.** Source images are decoded once before timing; file I/O and PNG/TIFF decoding are excluded. Each encode/decode gets one warm-up call, then is repeated until at least 5 calls and 0.5 s of timed work, and the median call time is used. The whole benchmark is run twice and each value is the average of the two runs. Rival codecs run through `imagecodecs` 2026.11.11 in one process (libpng 1.6.59 level 6, QOI, libwebp 1.6.0 lossless, OpenJPEG 2.5.4 reversible 5/3, libjxl 0.13.0 lossless at effort 1 and 7), limited to one thread wherever the codec allows it; their timings include the Python call overhead. Crop latency is the mean over 1,000 fixed pseudo-random positions per image (24,000 for Kodak): *aligned* crops cover exactly one 32×32 tile, *unaligned* crops straddle four tiles.

![Lossless Image Codecs: Throughput vs. File Size (Kodak 24, 1T)](assets/lossless_scatter.svg)

---

## 1. Kodak PhotoCD (24-Image Aggregate, RGB8, 1T)

Aggregate file size, single-threaded encode/decode throughput, and $O(1)$ `32 × 32` random-access crop latency across all 24 Kodak PhotoCD images (`768 × 512` / `512 × 768`, RGB8):

| Codec | bpp | Ratio vs PNG-L6 | 1T Enc (MiB/s) | 1T Dec (MiB/s) | 32×32 Crop (aligned / unaligned) |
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

### Design Trade-Off Overview

Each codec in this comparison optimizes for a distinct operating point:

- **JPEG XL (`-e 7`) / WebP Lossless / JPEG 2000**: Prioritize high compression efficiency (achieving `8.58–9.60 bpp` on Kodak 24) and rich ecosystem features.
- **JPEG XL (`-e 1`)**: Provides very fast single-threaded encoding (`1,296 MiB/s`) alongside strong compression (`10.92 bpp`).
- **QOI**: Prioritizes extreme specification simplicity and high raw throughput (`659 / 896 MiB/s`).
- **PNG**: Provides universal compatibility across virtually every platform and tool.
- **Quincet (`.qnc`)**: Explores a middle ground — a single-header C11 implementation without classical entropy coders, combining moderate-to-high compression (`10.67 bpp`), high-throughput decoding (`574 MiB/s`), and $O(1)$ arbitrary rectangular cropping (`5.06 µs` per tile-aligned `32 × 32` crop).

---

## 2. Diverse Real Images (Full Original Dimensions, Apple M5 Max, 1T)

Measurements across photography (`DIV2K`), web UI (`Web_apple`), pixel art (`Game_Xjump`), 16-bit lunar elevation data (`DEM16_lunar`), and alpha-channel icons (`Icon_address_book`) at their full original dimensions:

| Image (Dimensions, Format) | Quincet bpp | Ratio vs PNG-L6 | NEON Enc / Dec (MiB/s) | 32×32 Crop (aligned / unaligned) |
| :--- | ---: | ---: | ---: | ---: |
| `DIV2K_0801` (`2040×1356`, RGB8) | 11.03 | 0.81× | 279 / 525 | 5.46 / 21.88 µs |
| `Web_apple` (`1313×4755`, RGB8) | 2.16 | 0.95× | 1,021 / 1,856 | 1.59 / 6.73 µs |
| `Game_Xjump` (`542×699`, RGB8) | 0.15 | 0.72× | 8,029 / 13,986 | 0.86 / 3.50 µs |
| `DEM16_lunar` (`1024×1024`, Gray16) | 7.95 | 0.77× | 654 / 806 | 2.36 / 9.70 µs |
| `Icon_address_book` (`512×512`, RGBA8) | 2.82 | 1.28× | 904 / 1,998 | 1.87 / 7.68 µs |

Sources: `DIV2K_0801` is `0801.png` from the DIV2K validation set; `Web_apple` (`apple.com.png`), `Game_Xjump` (`Xjump.png`) and `Icon_address_book` (`icon_512/actions-address-book-new.png`) come from the QOI benchmark suite (alpha dropped for `Web_apple`); `DEM16_lunar` is the 1024×1024 crop at origin `(2368, 928)` (the centre) of NASA SVS #4720 `ldem_16_uint.tif`.

### Extended Corpus Reference (Apple M5 Max, Portable C11 Scalar)

| Image (Category) | Quincet bpp | PNG-L6 bpp | JXL-e7 bpp |
| :--- | ---: | ---: | ---: |
| `kodim05` *(Photo)* | 12.47 | 16.19 | 10.01 |
| `kodim19` *(Fence Moiré)* | 10.88 | 13.62 | 8.96 |
| `kodim23` *(Sharp Photo)* | 9.53 | 11.74 | 7.62 |
| `tex_photo_5480` *(Texture)* | 9.77 | 14.34 | 7.56 |
| `web_ddg` *(Clean Web UI)* | 0.79 | 0.64 | 0.39 |
| `game_Towdie` *(Pixel Art)* | 0.11 | 0.15 | 0.12 |

`web_ddg` (`duckduckgo.com.png`, alpha dropped), `tex_photo_5480` (`IMGP5480_seamless.png`) and `game_Towdie` (`Towdie_Screenshot.png`, palette expanded to RGB8) come from the QOI benchmark suite.

---

## 3. Cross-Architecture Bit-Exactness

Although the throughput figures above are scoped to Apple Silicon (M5 Max), the reference encoder produces byte-for-byte identical `.qnc` streams across ARM64 NEON, x86_64 AVX2+BMI2, and portable C11 scalar builds (`stream_hash=6c3e76df6d435cb4` across all 102 test cases in `tests/test_quincet.c`).

## 4. Reproducing Locally

```sh
make && make test
make test-san
```
