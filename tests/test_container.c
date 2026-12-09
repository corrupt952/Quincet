/* SPDX-License-Identifier: Apache-2.0 */
#include "ranset.h"
#include "test_harness.h"

#include <stdlib.h>
#include <string.h>

TEST(pack_open_alignment_and_crc) {
    const uint8_t d0[] = "tile_zero_payload_data";
    const uint8_t d1[] = "tile_one_payload_data_longer_string_12345";

    rwt_chunk_input_t chunks[2] = {
        {1, RWT_CHUNK_TILE, 0, d0, (uint32_t)sizeof(d0)},
        {2, RWT_CHUNK_TILE, 0, d1, (uint32_t)sizeof(d1)},
    };
    rwt_dag_edge_t edges[2] = {
        {RWT_CHUNK_ROOT, 1, RWT_EDGE_TILE_GRID, 0},
        {RWT_CHUNK_ROOT, 2, RWT_EDGE_TILE_GRID, 1},
    };

    rwt_info_t info;
    memset(&info, 0, sizeof(info));
    info.width = 512;
    info.height = 256;
    info.tile_size = 256;
    info.channels = 3;
    info.bit_depth = 8;
    info.wavelet_type = RWT_WAVELET_53;
    info.wavelet_levels = 3;
    info.quality = 100;
    info.flags = RWT_FLAG_LOSSLESS;

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_container_pack(&info, chunks, 2, edges, 2, &buf, &sz), RWT_OK);
    ASSERT_TRUE(buf != NULL && sz >= RWT_HEADER_SIZE);
    ASSERT_EQ(buf[0], 'R');
    ASSERT_EQ(buf[1], 'W');
    ASSERT_EQ(buf[2], 'T');
    ASSERT_EQ(buf[3], '1');

    rwt_container_view_t view;
    ASSERT_EQ(rwt_container_open(buf, sz, &view), RWT_OK);
    ASSERT_EQ(view.info.width, 512);
    ASSERT_EQ(view.info.height, 256);
    ASSERT_EQ(view.info.chunk_count, 2);
    ASSERT_EQ(view.info.edge_count, 2);
    ASSERT_EQ(view.chunks[0].payload_offset % 64, 0);
    ASSERT_EQ(view.chunks[1].payload_offset % 64, 0);

    const uint8_t *p = NULL;
    uint32_t ps = 0;
    ASSERT_EQ(rwt_container_get_chunk(&view, 0, true, &p, &ps), RWT_OK);
    ASSERT_EQ(ps, sizeof(d0));
    ASSERT_MEM_EQ(p, d0, ps);

    ASSERT_EQ(rwt_container_get_chunk(&view, 1, true, &p, &ps), RWT_OK);
    ASSERT_EQ(ps, sizeof(d1));
    ASSERT_MEM_EQ(p, d1, ps);

    buf[view.chunks[1].payload_offset] ^= 0xFF;
    ASSERT_EQ(rwt_container_get_chunk(&view, 1, true, &p, &ps), RWT_ERR_CRC_MISMATCH);
    buf[view.chunks[1].payload_offset] ^= 0xFF;

    buf[0] = 'X';
    rwt_container_view_t bad_view;
    ASSERT_EQ(rwt_container_open(buf, sz, &bad_view), RWT_ERR_BAD_MAGIC);

    rwt_container_close(&view);
    free(buf);
}

TEST(truncated_header_rejected) {
    uint8_t tiny[16] = {'R', 'W', 'T', '1', 0};
    rwt_container_view_t view;
    ASSERT_NE(rwt_container_open(tiny, sizeof(tiny), &view), RWT_OK);
}

TEST(null_chunk_data_and_mixed_types) {
    rwt_info_t info;
    memset(&info, 0, sizeof(info));
    info.width = 512;
    info.height = 256;
    info.tile_size = 256;
    info.channels = 3;
    info.bit_depth = 8;

    rwt_chunk_input_t bad_chunk[1] = {
        {1, RWT_CHUNK_TILE, 0, NULL, 16},
    };
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_container_pack(&info, bad_chunk, 1, NULL, 0, &buf, &sz), RWT_ERR_INVALID_ARG);
    ASSERT_TRUE(buf == NULL);

    const uint8_t d0[] = "tile0";
    const uint8_t m0[] = "meta0";
    rwt_chunk_input_t mixed[2] = {
        {1, RWT_CHUNK_TILE, 0, d0, (uint32_t)sizeof(d0)},
        {2, RWT_CHUNK_META, 0, m0, (uint32_t)sizeof(m0)},
    };
    ASSERT_EQ(rwt_container_pack(&info, mixed, 2, NULL, 0, &buf, &sz), RWT_OK);
    rwt_container_view_t view;
    ASSERT_EQ(rwt_container_open(buf, sz, &view), RWT_OK);
    ASSERT_EQ(view.info.chunk_count, 2);
    const uint8_t *p = NULL;
    uint32_t ps = 0;
    ASSERT_EQ(rwt_container_get_chunk(&view, 1, true, &p, &ps), RWT_OK);
    ASSERT_MEM_EQ(p, m0, sizeof(m0));
    rwt_container_close(&view);
    free(buf);
}

TEST(roi_byte_ranges_and_merge) {
    /* 4x4 tile grid (256x256 image with tile_size=64 -> 16 tiles, Hilbert-ordered payloads) */
    rwt_info_t info;
    memset(&info, 0, sizeof(info));
    info.width = 256;
    info.height = 256;
    info.tile_size = 64;
    info.channels = 3;
    info.bit_depth = 8;
    info.wavelet_type = RWT_WAVELET_53;
    info.wavelet_levels = 2;
    info.quality = 100;

    uint8_t payloads[16][32];
    rwt_chunk_input_t chunks[16];
    for (uint32_t i = 0; i < 16; i++) {
        memset(payloads[i], (int)(i + 1), sizeof(payloads[i]));
        chunks[i].chunk_id = i + 1u;
        chunks[i].chunk_type = RWT_CHUNK_TILE;
        chunks[i].flags = 0;
        chunks[i].data = payloads[i];
        chunks[i].size = (uint32_t)sizeof(payloads[i]);
    }

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_container_pack(&info, chunks, 16, NULL, 0, &buf, &sz), RWT_OK);

    /* Prefix-only buffer containing ONLY header + chunk directory (no payloads!) */
    size_t prefix_sz = RWT_HEADER_SIZE + 16u * RWT_CHUNK_ENTRY_SIZE;
    ASSERT_TRUE(prefix_sz < sz);

    /* ROI covering 2x2 tiles in the top-left quadrant: (0,0)-(127,127) */
    rwt_rect_t roi = {10, 10, 100, 100};
    uint32_t count = 0;
    ASSERT_EQ(rwt_container_roi_ranges(buf, prefix_sz, roi, NULL, 0, &count), RWT_OK);
    ASSERT_EQ(count, 4u);

    /* Buffer too small for out_ranges */
    rwt_byte_range_t small_ranges[2];
    ASSERT_EQ(rwt_container_roi_ranges(buf, prefix_sz, roi, small_ranges, 2, &count), RWT_ERR_BUFFER_TOO_SMALL);
    ASSERT_EQ(count, 4u);

    /* Truncated prefix buffer (missing part of chunk directory) */
    ASSERT_EQ(rwt_container_roi_ranges(buf, prefix_sz - 1u, roi, NULL, 0, &count), RWT_ERR_BUFFER_TOO_SMALL);

    /* Out-of-bounds ROI rejected */
    rwt_rect_t bad_roi = {200, 200, 100, 100};
    ASSERT_EQ(rwt_container_roi_ranges(buf, prefix_sz, bad_roi, NULL, 0, &count), RWT_ERR_INVALID_ARG);

    /* Fetch full 4 ranges and verify ascending physical offset + exact payload match */
    rwt_byte_range_t ranges[4];
    ASSERT_EQ(rwt_container_roi_ranges(buf, prefix_sz, roi, ranges, 4, &count), RWT_OK);
    ASSERT_EQ(count, 4u);
    for (uint32_t i = 0; i < 4; i++) {
        ASSERT_EQ(ranges[i].size, 32u);
        ASSERT_TRUE((ranges[i].offset & 63ull) == 0ull);
        if (i > 0) {
            ASSERT_TRUE(ranges[i].offset > ranges[i - 1].offset);
        }
        /* Verify physical bytes match the logical chunk_index payload */
        ASSERT_EQ(buf[ranges[i].offset], (uint8_t)(ranges[i].chunk_index + 1u));
    }

    /* All 4 top-left tiles are contiguous along the 2D Hilbert curve (64B stride, gap=32B) */
    uint32_t merged_cnt = 0;
    ASSERT_EQ(rwt_merge_byte_ranges(ranges, 4, 64, &merged_cnt), RWT_OK);
    ASSERT_EQ(merged_cnt, 1u);
    ASSERT_EQ(ranges[0].size, 3u * 64u + 32u);

    /* Single-element offset+size overflow must be rejected consistently with count >= 2 */
    rwt_byte_range_t ovf_one[1] = {{UINT64_MAX, 10u, 0u}};
    ASSERT_EQ(rwt_merge_byte_ranges(ovf_one, 1, 0, &merged_cnt), RWT_ERR_CORRUPT);

    free(buf);
}

int main(void) {
    TEST_SUITE_BEGIN("container");
    RUN_TEST(pack_open_alignment_and_crc);
    RUN_TEST(truncated_header_rejected);
    RUN_TEST(null_chunk_data_and_mixed_types);
    RUN_TEST(roi_byte_ranges_and_merge);
    return TEST_SUITE_END();
}
