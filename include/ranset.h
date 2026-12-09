/* SPDX-License-Identifier: Apache-2.0 */
#ifndef RANSET_H
#define RANSET_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* === Portability & Branch-Hint Macros === */

#ifndef RWT_TLS
#if defined(_MSC_VER)
#define RWT_TLS __declspec(thread)
#elif defined(__cplusplus) && __cplusplus >= 201103L
#define RWT_TLS thread_local
#else
#define RWT_TLS _Thread_local
#endif
#endif

#ifndef RWT_ALIGN16
#if defined(_MSC_VER)
#define RWT_ALIGN16 __declspec(align(16))
#elif defined(__cplusplus) && __cplusplus >= 201103L
#define RWT_ALIGN16 alignas(16)
#else
#define RWT_ALIGN16 _Alignas(16)
#endif
#endif

#ifndef RWT_LIKELY
#if defined(__GNUC__) || defined(__clang__)
#define RWT_LIKELY(x) __builtin_expect(!!(x), 1)
#define RWT_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define RWT_LIKELY(x) (x)
#define RWT_UNLIKELY(x) (x)
#endif
#endif

/* === Container, Tile & Entropy Constants (SPEC §3, §4, §6) === */

#define RWT_MAGIC_0 'R'
#define RWT_MAGIC_1 'W'
#define RWT_MAGIC_2 'T'
#define RWT_MAGIC_3 '1'

#define RWT_VERSION 1
#define RWT_HEADER_SIZE 64
#define RWT_CHUNK_ENTRY_SIZE 24
#define RWT_EDGE_ENTRY_SIZE 12

#define RWT_WAVELET_53 0
#define RWT_WAVELET_97 1

#define RWT_FLAG_LOSSLESS 0x0001
#define RWT_FLAG_FLOAT    0x0002
#define RWT_FLAG_HAS_SEQ  0x0004

#define RWT_TILE_FLAG_PALETTE  0x0001
#define RWT_TILE_FLAG_SPLIT_HF 0x0002

#define RWT_CHUNK_ROOT 0
#define RWT_CHUNK_TILE 1
#define RWT_CHUNK_META 2
#define RWT_CHUNK_ALPHA 3
#define RWT_CHUNK_DEPTH 4
#define RWT_CHUNK_OVERVIEW 5
#define RWT_CHUNK_SEQ      6

#define RWT_EDGE_TILE_GRID 1
#define RWT_EDGE_ALPHA 2
#define RWT_EDGE_DEPTH 3
#define RWT_EDGE_META 4
#define RWT_EDGE_OVERVIEW 5
#define RWT_EDGE_SEQ 6

#define RWT_META_EXIF 0
#define RWT_META_ICC  1
#define RWT_META_XMP  2
#define RWT_META_GAINMAP 3
#define RWT_META_TENSOR 5

#define RWT_DEPTH_PRIMARY    0
#define RWT_DEPTH_CONFIDENCE 1
#define RWT_DEPTH_MASK       2

#define RWT_ENTROPY_ALPHABET_SIZE 48
#define RWT_ENTROPY_ALPHABET_SIZE_HBD 66
#define RWT_ENTROPY_LANES 4

/* === Public Types & Options (SPEC §3, §4, §7) === */

/* Status codes returned by all Ranset API functions (RWT_OK == 0 on success). */
typedef enum {
    RWT_OK = 0,
    RWT_ERR_INVALID_ARG = -1,
    RWT_ERR_OOM = -2,
    RWT_ERR_CORRUPT = -3,
    RWT_ERR_BAD_MAGIC = -4,
    RWT_ERR_UNSUPPORTED = -5,
    RWT_ERR_BUFFER_TOO_SMALL = -6,
    RWT_ERR_CRC_MISMATCH = -7
} rwt_status_t;

/* Packed row-major image buffer descriptor for encode input and decode output. */
typedef struct {
    uint32_t width;
    uint32_t height;
    uint8_t channels;
    uint8_t bit_depth;
    uint8_t *data;     /* packed row-major pixels; uint16_t* cast to uint8_t* if bit_depth > 8 */
    uint8_t is_float;  /* 0 = integer, 1 = IEEE 754 binary16 (requires bit_depth == 16) */
} rwt_image_t;

/* Encoder configuration (quality 1..100 where 100 is lossless; threads 0 = auto). */
typedef struct {
    uint8_t quality;
    uint16_t tile_size;
    uint8_t wavelet_type;
    uint8_t wavelet_levels;
    uint32_t threads;
} rwt_encode_opts_t;

/* Decoder configuration (threads 0 = auto; deblock enables 4-tap tile-boundary filtering; verify_crc enables per-chunk CRC-32 checks). */
typedef struct {
    uint32_t threads;
    bool deblock;
    bool verify_crc;
} rwt_decode_opts_t;

/* Axis-aligned pixel rectangle for ROI partial decoding. */
typedef struct {
    uint32_t x;
    uint32_t y;
    uint32_t width;
    uint32_t height;
} rwt_rect_t;

/* Parsed .rwt container header metadata returned by rwt_probe(). */
typedef struct {
    uint32_t width;
    uint32_t height;
    uint16_t tile_size;
    uint8_t channels;
    uint8_t bit_depth;
    uint8_t wavelet_type;
    uint8_t wavelet_levels;
    uint8_t quality;
    uint16_t flags;
    uint32_t chunk_count;
    uint32_t edge_count;
} rwt_info_t;

/* Auxiliary chunk descriptor attached to the container root via a typed DAG edge. */
typedef struct {
    uint16_t chunk_type;
    uint16_t edge_type;
    uint16_t param;
    const uint8_t *data;
    uint32_t size;
} rwt_aux_chunk_t;

/* === High-Level Codec API (SPEC §3, §4, §7) === */

/* Return default encode options (q=85, tile_size=256, CDF 9/7, 3 levels, auto threads). */
rwt_encode_opts_t rwt_default_encode_opts(void);

/* Return default decode options (auto threads, tile-boundary deblocking enabled). */
rwt_decode_opts_t rwt_default_decode_opts(void);

/* Encode an image to a newly allocated .rwt buffer (caller frees *out_buf). */
rwt_status_t rwt_encode(
    const rwt_image_t *img,
    const rwt_encode_opts_t *opts,
    uint8_t **out_buf,
    size_t *out_size);

/* Encode an image along with optional auxiliary DAG chunks (EXIF, ICC, depth, overview). */
rwt_status_t rwt_encode_with_aux(
    const rwt_image_t *img,
    const rwt_encode_opts_t *opts,
    const rwt_aux_chunk_t *aux_chunks,
    uint32_t aux_count,
    uint8_t **out_buf,
    size_t *out_size);

/* Zero-copy lookup of an auxiliary chunk by (edge_type, param) with CRC-32 verification. */
rwt_status_t rwt_find_aux_chunk(
    const uint8_t *buf,
    size_t size,
    uint16_t edge_type,
    uint16_t param,
    const uint8_t **out_ptr,
    uint32_t *out_size);

/* Decode a full .rwt image into out_img (caller releases via rwt_image_free). */
rwt_status_t rwt_decode(
    const uint8_t *buf,
    size_t size,
    const rwt_decode_opts_t *opts,
    rwt_image_t *out_img);

/* Decode only the tiles intersecting roi into a cropped image buffer. */
rwt_status_t rwt_decode_region(
    const uint8_t *buf,
    size_t size,
    rwt_rect_t roi,
    const rwt_decode_opts_t *opts,
    rwt_image_t *out_img);

/*
 * Fast multi-resolution / thumbnail decode (downscale_shift = 0..wavelet_levels).
 *   shift = 0: full resolution
 *   shift = 1: 1/2 resolution (skips Fine HF on split-HF tiles & lv=0 wavelet)
 *   shift = 2: 1/4 resolution (skips lv=0..1)
 *   shift >= levels (e.g. 3): 1/8 thumbnail (decodes ONLY LL stream, skips inverse wavelet)
 */
rwt_status_t rwt_decode_scaled(
    const uint8_t *buf,
    size_t size,
    uint8_t downscale_shift,
    const rwt_decode_opts_t *opts,
    rwt_image_t *out_img);

/*
 * Combined ROI + multi-resolution scaled decode.
 *   roi: full-resolution pixel rectangle within [0, width) x [0, height).
 *   downscale_shift: 0..5 (0 delegates directly to rwt_decode_region).
 *   Output dimensions match the exact scaled sub-rectangle of rwt_decode_scaled().
 */
rwt_status_t rwt_decode_region_scaled(
    const uint8_t *buf,
    size_t size,
    rwt_rect_t roi,
    uint8_t downscale_shift,
    const rwt_decode_opts_t *opts,
    rwt_image_t *out_img);

/* Parse and CRC-verify the 64-byte .rwt header without decoding tile payloads. */
rwt_status_t rwt_probe(
    const uint8_t *buf,
    size_t size,
    rwt_info_t *out_info);

/* Free pixel memory owned by img and zero its fields. */
void rwt_image_free(rwt_image_t *img);

/* Per-tile metadata produced by rwt_decode_tiles_to_subbands() for GPU/UMA hybrid decode. */
typedef struct {
    uint32_t tx;            /* tile origin X in image pixels */
    uint32_t ty;            /* tile origin Y in image pixels */
    uint32_t tw;            /* tile width  (<= tile_size; edge tiles may be smaller) */
    uint32_t th;            /* tile height (<= tile_size; edge tiles may be smaller) */
    uint32_t levels;        /* actual wavelet decomposition levels (0 for palette or 1x1) */
    uint32_t flags;         /* RWT_TILE_FLAG_PALETTE if planes hold raw pixel values */
    uint32_t wavelet_type;  /* RWT_WAVELET_53 or RWT_WAVELET_97 */
    uint32_t reserved;      /* 32-byte aligned for direct GPU buffer sharing */
} rwt_tile_subband_meta_t;

/*
 * Experimental hybrid GPU/UMA helper: decode only entropy streams + MED subband
 * unpack (+ dequant if lossy) into a caller-provided UMA int16_t plane buffer,
 * skipping CPU IDWT and CPU YCoCg-R so a GPU compute shader can finish reconstruction.
 *
 * Tile idx, channel c (0..channels-1) starts at:
 *   out_planes + ((size_t)idx * channels + c) * plane_stride_elems
 * Within each plane, rows are packed with row stride = out_meta[idx].tw.
 * If (out_meta[idx].flags & RWT_TILE_FLAG_PALETTE), planes[0..channels-1] hold
 * raw 8-bit pixel values (0..255) as int16_t and out_meta[idx].levels == 0.
 *
 * Constraints and options:
 * - Supports 8-bit integer images only (1, 3, or 4 channels); returns
 *   RWT_ERR_UNSUPPORTED for 10/12/16-bit or floating-point bitstreams.
 * - Ignores opts->deblock (deblocking is a post-IDWT pixel-domain pass).
 * - Respects opts->threads and opts->verify_crc (returns RWT_ERR_CRC_MISMATCH on
 *   corrupted tile payloads when verify_crc is true).
 * - Writes *out_info (if non-NULL) only on RWT_OK.
 */
rwt_status_t rwt_decode_tiles_to_subbands(
    const uint8_t *buf,
    size_t size,
    const rwt_decode_opts_t *opts,
    int16_t *out_planes,
    size_t out_planes_elems,
    size_t plane_stride_elems,
    rwt_tile_subband_meta_t *out_meta,
    uint32_t max_tiles,
    rwt_info_t *out_info);

/* === Entropy Coder API (SPEC §6) === */

/* Encode signed 16-bit wavelet coefficients using dual-mode Huff4+H / Block Q-R. */
rwt_status_t rwt_entropy_encode_coeffs(
    const int16_t *coeffs,
    size_t count,
    uint8_t **out_buf,
    size_t *out_size);

/* Decode a 16-bit coefficient stream (mode 0x00 Huff4+H or mode 0x01 Block Q-R). */
rwt_status_t rwt_entropy_decode_coeffs(
    const uint8_t *in_buf,
    size_t in_size,
    int16_t *out_coeffs,
    size_t count);

/* Encode signed 32-bit HBD coefficients (range [-8388608, 8388607]) via 66-sym Huff4+H. */
rwt_status_t rwt_entropy_encode_coeffs_i32(
    const int32_t *coeffs,
    size_t count,
    uint8_t **out_buf,
    size_t *out_size);

/* Decode a 32-bit HBD Huff4+H coefficient stream into out_coeffs. */
rwt_status_t rwt_entropy_decode_coeffs_i32(
    const uint8_t *in_buf,
    size_t in_size,
    int32_t *out_coeffs,
    size_t count);

/* === 8-bit Color, Wavelet & Subband API (SPEC §5) === */

/* Reversible forward RGB(A)/Gray (8-bit) to planar YCoCg-R (int16) color transform. */
void rwt_rgb_to_ycocg_r(
    const uint8_t *rgb,
    uint32_t width,
    uint32_t height,
    uint32_t stride_bytes,
    uint8_t channels,
    int16_t *y_out,
    int16_t *co_out,
    int16_t *cg_out,
    int16_t *a_out); /* a_out may be NULL if channels == 3 */

/* Reversible inverse planar YCoCg-R (int16) to packed 8-bit RGB(A)/Gray. */
void rwt_ycocg_r_to_rgb(
    const int16_t *y_in,
    const int16_t *co_in,
    const int16_t *cg_in,
    const int16_t *a_in, /* may be NULL if channels == 3 */
    uint32_t width,
    uint32_t height,
    uint32_t stride_bytes,
    uint8_t channels,
    uint8_t *rgb_out);

/* In-place multi-level 2D forward lifting wavelet (Le Gall 5/3 or CDF 9/7) on int16 plane. */
rwt_status_t rwt_wavelet_forward_2d(
    int16_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint8_t wavelet_type);

/* In-place multi-level 2D inverse lifting wavelet (Le Gall 5/3 or CDF 9/7) on int16 plane. */
rwt_status_t rwt_wavelet_inverse_2d(
    int16_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint8_t wavelet_type);

/* Perceptually weighted in-place quantization of a 2D int16 wavelet plane. */
void rwt_quantize_plane(
    int16_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint16_t base_qstep,
    uint8_t channel,
    uint8_t wavelet_type);

/* In-place inverse quantization matching rwt_quantize_plane(). */
void rwt_dequantize_plane(
    int16_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint16_t base_qstep,
    uint8_t channel,
    uint8_t wavelet_type);

/* Linearize a 2D int16 wavelet plane into [MED-predicted LL | coarse-to-fine HF]. */
void rwt_subband_pack_with_med(
    const int16_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    int16_t *out_linear,
    size_t *out_ll_count);

/* Reconstruct a 2D int16 wavelet plane from linearized MED-predicted LL + HF subbands. */
void rwt_subband_unpack_with_med(
    const int16_t *in_linear,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    int16_t *plane);

/* === High-Bit-Depth (10/12/16-bit & FP16) Transform API (SPEC §5) === */

/* Reversible forward 10/12/16-bit or binary16 RGB(A)/Gray to planar YCoCg-R (int32). */
void rwt_rgb16_to_ycocg_r_i32(
    const uint16_t *src,
    uint32_t width,
    uint32_t height,
    uint32_t stride_samples,
    uint8_t channels,
    uint8_t is_float,
    int32_t *y_out,
    int32_t *co_out,
    int32_t *cg_out,
    int32_t *a_out);

/* Reversible inverse planar YCoCg-R (int32) to packed 10/12/16-bit or binary16 pixels. */
void rwt_ycocg_r_to_rgb16_i32(
    const int32_t *y_in,
    const int32_t *co_in,
    const int32_t *cg_in,
    const int32_t *a_in,
    uint32_t width,
    uint32_t height,
    uint32_t stride_samples,
    uint8_t channels,
    uint8_t bit_depth,
    uint8_t is_float,
    uint8_t is_lossless,
    uint16_t *dst);

/* In-place multi-level 2D forward lifting wavelet (5/3 or 9/7) on an int32 HBD plane. */
rwt_status_t rwt_wavelet_forward_2d_i32(
    int32_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint8_t wavelet_type);

/* In-place multi-level 2D inverse lifting wavelet (5/3 or 9/7) on an int32 HBD plane. */
rwt_status_t rwt_wavelet_inverse_2d_i32(
    int32_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint8_t wavelet_type);

/* Perceptually weighted in-place quantization of a 2D int32 HBD wavelet plane. */
void rwt_quantize_plane_i32(
    int32_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint16_t base_qstep,
    uint8_t channel,
    uint8_t wavelet_type,
    uint8_t bit_depth);

/* In-place inverse quantization matching rwt_quantize_plane_i32(). */
void rwt_dequantize_plane_i32(
    int32_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint16_t base_qstep,
    uint8_t channel,
    uint8_t wavelet_type,
    uint8_t bit_depth);

/* Linearize a 2D int32 HBD wavelet plane into [MED-predicted LL | coarse-to-fine HF]. */
void rwt_subband_pack_with_med_i32(
    const int32_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    int32_t *out_linear,
    size_t *out_ll_count);

/* Reconstruct a 2D int32 HBD wavelet plane from linearized MED-predicted LL + HF subbands. */
void rwt_subband_unpack_with_med_i32(
    const int32_t *in_linear,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    int32_t *plane);

/* === Zero-Copy DAG Container API (SPEC §3) === */

/* Input chunk descriptor passed to rwt_container_pack(). */
typedef struct {
    uint32_t chunk_id;
    uint16_t chunk_type;
    uint16_t flags;
    const uint8_t *data;
    uint32_t size;
} rwt_chunk_input_t;

/* On-disk chunk directory entry parsed by rwt_container_open(). */
typedef struct {
    uint32_t chunk_id;
    uint16_t chunk_type;
    uint16_t flags;
    uint64_t payload_offset;
    uint32_t payload_size;
    uint32_t crc32;
} rwt_chunk_entry_t;

/* Directed typed edge connecting chunks in the container DAG. */
typedef struct {
    uint32_t src_chunk_id;
    uint32_t dst_chunk_id;
    uint16_t edge_type;
    uint16_t param;
} rwt_dag_edge_t;

/* Zero-copy view over an in-memory .rwt container (chunks/edges allocated on open). */
typedef struct {
    rwt_info_t info;
    const uint8_t *base;
    size_t total_size;
    rwt_chunk_entry_t *chunks;
    rwt_dag_edge_t *edges;
} rwt_container_view_t;

/* Compute IEEE 802.3 CRC-32 checksum (hardware-accelerated on ARMv8). */
uint32_t rwt_crc32(const uint8_t *data, size_t len);

/* Pack header, chunk directory, DAG edges, and 64-byte-aligned Hilbert-ordered payloads. */
rwt_status_t rwt_container_pack(
    const rwt_info_t *info,
    const rwt_chunk_input_t *chunks,
    uint32_t chunk_count,
    const rwt_dag_edge_t *edges,
    uint32_t edge_count,
    uint8_t **out_buf,
    size_t *out_size);

/* Validate header/CRC and open a zero-copy view over an in-memory .rwt buffer. */
rwt_status_t rwt_container_open(
    const uint8_t *buf,
    size_t size,
    rwt_container_view_t *out_view);

/* Release chunk/edge tables owned by view without freeing the underlying buffer. */
void rwt_container_close(rwt_container_view_t *view);

/* Return a zero-copy pointer to chunk[index] payload, optionally verifying its CRC-32. */
rwt_status_t rwt_container_get_chunk(
    const rwt_container_view_t *view,
    uint32_t index,
    bool verify_crc,
    const uint8_t **out_ptr,
    uint32_t *out_size);

/* Physical byte range for HTTP Range 206 / partial-read streaming. */
typedef struct {
    uint64_t offset;       /* byte offset from start of .rwt file */
    uint32_t size;         /* byte length of the range */
    uint32_t chunk_index;  /* logical row-major tile index (first tile when merged) */
} rwt_byte_range_t;

/*
 * Compute physical file byte ranges needed to decode roi from a header + Chunk Directory
 * prefix buffer (the full payload does not need to be present in header_and_tables_buf).
 * Ranges are returned sorted by ascending physical file offset (Hilbert locality).
 * Pass out_ranges == NULL to query the required range count in *out_count.
 */
rwt_status_t rwt_container_roi_ranges(
    const uint8_t *header_and_tables_buf,
    size_t buf_size,
    rwt_rect_t roi,
    rwt_byte_range_t *out_ranges,
    uint32_t max_ranges,
    uint32_t *out_count);

/*
 * Coalesce nearby/adjacent byte ranges in-place when the gap between consecutive
 * ranges is <= max_gap_bytes and the merged size fits in uint32_t.
 */
rwt_status_t rwt_merge_byte_ranges(
    rwt_byte_range_t *ranges,
    uint32_t count,
    uint64_t max_gap_bytes,
    uint32_t *out_merged_count);

/* === Sequence & ML Dataset Extension (SEQ1, docs/SEQ_SPEC.md) === */

#define RWT_SEQ_MAGIC_0 'S'
#define RWT_SEQ_MAGIC_1 'E'
#define RWT_SEQ_MAGIC_2 'Q'
#define RWT_SEQ_MAGIC_3 '1'

#define RWT_SEQ_VERSION          1
#define RWT_SEQ_HEADER_SIZE      64
#define RWT_SEQ_FRAME_ENTRY_SIZE 24
#define RWT_SEQ_FRAME_DESC_SIZE  32

#define RWT_SEQ_FLAG_LOOP          0x0001u
#define RWT_SEQ_FLAG_UNORDERED     0x0002u
#define RWT_SEQ_FLAG_HETEROGENEOUS 0x0004u
#define RWT_SEQ_FLAG_DEDUP_TILES   0x0008u

#define RWT_FRAME_FLAG_INTRA        0x0001u
#define RWT_FRAME_FLAG_HAS_META     0x0002u
#define RWT_FRAME_FLAG_SHARED_TILES 0x0004u

#define RWT_TENSOR_MAGIC_0 'R'
#define RWT_TENSOR_MAGIC_1 'W'
#define RWT_TENSOR_MAGIC_2 'T'
#define RWT_TENSOR_MAGIC_3 'N'

#define RWT_TENSOR_DTYPE_U8   0
#define RWT_TENSOR_DTYPE_I8   1
#define RWT_TENSOR_DTYPE_U16  2
#define RWT_TENSOR_DTYPE_I16  3
#define RWT_TENSOR_DTYPE_U32  4
#define RWT_TENSOR_DTYPE_I32  5
#define RWT_TENSOR_DTYPE_I64  6
#define RWT_TENSOR_DTYPE_F16  7
#define RWT_TENSOR_DTYPE_BF16 8
#define RWT_TENSOR_DTYPE_F32  9
#define RWT_TENSOR_DTYPE_F64  10

/* 64-byte SEQ1 chunk header (SEQ_SPEC §3.1). */
typedef struct {
    uint8_t magic[4];
    uint16_t version;
    uint16_t seq_flags;
    uint32_t frame_count;
    uint32_t fps_num;
    uint32_t fps_den;
    uint32_t timescale;
    uint32_t desc_count;
    uint32_t reserved0;
    uint64_t entries_off;
    uint64_t descs_off;
    uint64_t total_duration;
    uint32_t seq_crc32;
    uint32_t reserved1;
} rwt_seq_header_t;

/* 24-byte per-frame index entry (SEQ_SPEC §3.2). */
typedef struct {
    uint32_t root_chunk_id;
    uint32_t first_edge_idx;
    uint64_t pts_ticks;
    uint32_t edge_count;
    uint32_t frame_flags;
} rwt_seq_frame_entry_t;

/* 32-byte per-frame heterogeneous descriptor (SEQ_SPEC §3.3). */
typedef struct {
    uint32_t width;
    uint32_t height;
    uint16_t tile_size;
    uint16_t flags;
    uint8_t channels;
    uint8_t bit_depth;
    uint8_t wavelet_type;
    uint8_t wavelet_levels;
    uint8_t quality;
    uint8_t reserved0[3];
    uint32_t meta_first_edge;
    uint32_t meta_edge_count;
    uint32_t reserved1;
} rwt_seq_frame_desc_t;

/* Per-frame input passed to rwt_seq_encode(). */
typedef struct {
    rwt_image_t image;
    const rwt_encode_opts_t *opts;     /* NULL -> use default_opts */
    uint64_t pts_ticks;                /* presentation timestamp or dataset sample ID */
    uint32_t label_id;                 /* optional class/label ID (stored as RWT_META_TENSOR when unordered or non-zero) */
    const rwt_aux_chunk_t *aux_chunks; /* optional per-frame auxiliary/tensor chunks (NULL if aux_count == 0) */
    uint32_t aux_count;                /* number of entries in aux_chunks */
} rwt_seq_frame_input_t;

/* Zero-copy mmap-ready view over a SEQ1 .rwt buffer (zero persistent heap allocations; no close/free required; O(1) per-frame lookup after open). */
typedef struct {
    const uint8_t *base;
    size_t total_size;
    rwt_info_t info;
    uint64_t chunk_table_off;
    uint64_t edge_table_off;
    rwt_seq_header_t seq;
    const uint8_t *seq_payload;
    uint32_t seq_payload_size;
} rwt_seq_view_t;

/* Encode a multi-frame sequence or heterogeneous ML dataset into a v1-compatible SEQ1 .rwt buffer. */
rwt_status_t rwt_seq_encode(
    const rwt_seq_frame_input_t *frames,
    uint32_t frame_count,
    const rwt_encode_opts_t *default_opts,
    uint32_t seq_flags,
    uint32_t fps_num,
    uint32_t fps_den,
    uint8_t **out_buf,
    size_t *out_size);

/* Open a zero-copy view over an in-memory or mmap'd SEQ1 .rwt container (zero persistent heap allocations; no close/free required; O(1) per-frame lookup after open). */
rwt_status_t rwt_seq_open(
    const uint8_t *buf,
    size_t size,
    rwt_seq_view_t *out_view);

/* Query O(1) frame geometry, codec parameters, and metadata edge range for frame_idx. */
rwt_status_t rwt_seq_frame_info(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    rwt_seq_frame_desc_t *out_desc);

/* Zero-copy lookup of a frame-scoped metadata/auxiliary chunk by (edge_type, param) with CRC-32 verification. */
rwt_status_t rwt_seq_find_frame_meta(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    uint16_t edge_type,
    uint16_t param,
    const uint8_t **out_ptr,
    uint32_t *out_size);

/* Decode full frame frame_idx into a newly allocated rwt_image_t (caller frees via rwt_image_free). */
rwt_status_t rwt_seq_decode_frame(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    const rwt_decode_opts_t *opts,
    rwt_image_t *out_img);

/* Decode an arbitrary ROI of frame_idx directly into caller-owned dst_buf with row stride dst_row_bytes. */
rwt_status_t rwt_seq_decode_region_into(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    rwt_rect_t roi,
    const rwt_decode_opts_t *opts,
    uint8_t *dst_buf,
    size_t dst_row_bytes);

/* Fast multi-resolution / thumbnail decode (downscale_shift = 0..5) of frame_idx. */
rwt_status_t rwt_seq_decode_scaled(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    uint8_t downscale_shift,
    const rwt_decode_opts_t *opts,
    rwt_image_t *out_img);

/*
 * Combined ROI + multi-resolution scaled decode for frame_idx directly into
 * caller-owned dst_buf with row stride dst_row_bytes (0 = tightly packed).
 *   roi: full-resolution pixel rectangle within [0, frame.width) x [0, frame.height).
 *   downscale_shift: 0..5 (0 delegates directly to rwt_seq_decode_region_into).
 *   Output dimensions and pixels match cropping rwt_seq_decode_scaled() bit-for-bit.
 */
rwt_status_t rwt_seq_decode_region_scaled_into(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    rwt_rect_t roi,
    uint8_t downscale_shift,
    const rwt_decode_opts_t *opts,
    uint8_t *dst_buf,
    size_t dst_row_bytes);

/*
 * Combined ROI + multi-resolution scaled decode for frame_idx into a newly allocated rwt_image_t.
 *   roi: full-resolution pixel rectangle within [0, frame.width) x [0, frame.height).
 *   downscale_shift: 0..5 (0 decodes full-resolution ROI).
 *   Output dimensions and pixels match cropping rwt_seq_decode_scaled() bit-for-bit.
 */
rwt_status_t rwt_seq_decode_region_scaled(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    rwt_rect_t roi,
    uint8_t downscale_shift,
    const rwt_decode_opts_t *opts,
    rwt_image_t *out_img);

/* Zero-copy parsed view over an RWT_META_TENSOR ("RWTN") payload (SEQ_SPEC §4). */
typedef struct {
    uint8_t dtype;          /* RWT_TENSOR_DTYPE_* (0..10) */
    uint8_t ndim;           /* 0..8 (0 = scalar) */
    uint16_t name_len;      /* byte length of UTF-8 name (not NUL-terminated) */
    uint32_t shape[8];      /* dimension sizes shape[0..ndim-1], remaining zeroed */
    const char *name;       /* points into input buf (NULL if name_len == 0) */
    const uint8_t *data;    /* 16-byte-aligned pointer into input buf */
    size_t data_size;       /* prod(shape) * elem_bytes */
} rwt_tensor_view_t;

/*
 * Compute physical file byte ranges needed to decode roi of frame_idx in a SEQ1 view.
 * Works on both full containers and prefix-only views (Header + Tables + SEQ1 payload)
 * without dereferencing tile payload offsets.
 * Ranges are returned sorted by ascending physical file offset (Hilbert locality) and
 * may be coalesced in-place via rwt_merge_byte_ranges().
 * Pass out_ranges == NULL to query the required range count in *out_count.
 */
rwt_status_t rwt_seq_roi_ranges(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    rwt_rect_t roi,
    rwt_byte_range_t *out_ranges,
    uint32_t max_ranges,
    uint32_t *out_count);

/* Validate an RWT_META_TENSOR ("RWTN") payload buffer against SEQ_SPEC §4 and §7. */
rwt_status_t rwt_seq_validate_tensor(
    const uint8_t *buf,
    size_t size);

/* Validate and parse an RWT_META_TENSOR ("RWTN") payload into a zero-copy view. */
rwt_status_t rwt_seq_parse_tensor(
    const uint8_t *buf,
    size_t size,
    rwt_tensor_view_t *out_view);

/*
 * Pack raw C-contiguous tensor elements into a 16-byte-aligned RWT_META_TENSOR ("RWTN")
 * payload (caller frees *out_buf). name may be NULL for an unnamed tensor.
 */
rwt_status_t rwt_seq_pack_tensor(
    uint8_t dtype,
    const uint32_t *shape,
    uint8_t ndim,
    const char *name,
    const void *data,
    size_t data_size,
    uint8_t **out_buf,
    size_t *out_size);

#ifdef __cplusplus
}
#endif

#endif
