/* SPDX-License-Identifier: Apache-2.0 */
#ifndef RANSET_INTERNAL_H
#define RANSET_INTERNAL_H

#include "ranset.h"

#define RWT_TILE_HEADER_SIZE 12
#define RWT_TLS_SLAB_ELEMS   (256u * 256u * 5u)
#define RWT_TLS_ROI_BYTES    (256u * 256u * 4u)

#ifndef RWT_INTERNAL_FUNC
#ifdef RANSET_SINGLE_HEADER_BUILD
#define RWT_INTERNAL_FUNC static
#else
#define RWT_INTERNAL_FUNC
#endif
#endif

RWT_INTERNAL_FUNC bool rwt_internal_format_supported(uint8_t ch, uint8_t bd, uint8_t is_float);

RWT_INTERNAL_FUNC bool rwt_internal_calc_tiles_and_bytes(
    uint32_t w, uint32_t h, uint16_t tile_size,
    uint8_t ch, uint8_t bit_depth,
    uint32_t *out_tx, uint32_t *out_ty, uint32_t *out_total, size_t *out_bytes);

RWT_INTERNAL_FUNC void rwt_internal_quality_to_qsteps(
    uint8_t quality, uint8_t bit_depth,
    uint16_t *qstep_y, uint16_t *qstep_c);

RWT_INTERNAL_FUNC uint32_t rwt_internal_select_threads(uint32_t requested, uint32_t total_tiles);

RWT_INTERNAL_FUNC int16_t *rwt_internal_tls_slab(void);
RWT_INTERNAL_FUNC uint8_t *rwt_internal_tls_roi_pixels(void);

RWT_INTERNAL_FUNC rwt_status_t rwt_internal_encode_tile(
    const rwt_image_t *img,
    uint32_t tx,
    uint32_t ty,
    uint32_t tw,
    uint32_t th,
    uint16_t qstep_y,
    uint16_t qstep_c,
    uint8_t levels,
    uint8_t wavelet_type,
    int16_t *slab,
    uint8_t **out_buf,
    uint32_t *out_size);

RWT_INTERNAL_FUNC rwt_status_t rwt_internal_decode_tile(
    const uint8_t *tile_buf,
    uint32_t tile_size_bytes,
    rwt_image_t *img,
    uint32_t tx,
    uint32_t ty,
    uint32_t expected_w,
    uint32_t expected_h,
    int16_t *slab);

RWT_INTERNAL_FUNC rwt_status_t rwt_internal_decode_tile_scaled(
    const uint8_t *tile_buf,
    uint32_t tile_size_bytes,
    rwt_image_t *out_img,
    uint32_t dst_x,
    uint32_t dst_y,
    uint32_t expected_full_w,
    uint32_t expected_full_h,
    uint8_t shift,
    int16_t *slab);

RWT_INTERNAL_FUNC void rwt_internal_deblock_strided(
    uint8_t *data,
    uint32_t width,
    uint32_t height,
    size_t row_bytes,
    uint8_t channels,
    uint32_t origin_x,
    uint32_t origin_y,
    uint32_t tile_size,
    uint8_t quality);

#endif
