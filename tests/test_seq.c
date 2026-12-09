/* SPDX-License-Identifier: Apache-2.0 */
#if !defined(_WIN32)
#define _DARWIN_C_SOURCE 1
#define _POSIX_C_SOURCE 200809L
#endif

#include "ranset.h"
#include "test_harness.h"

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t read_u64_le(const uint8_t *p) {
    return (uint64_t)read_u32_le(p) | ((uint64_t)read_u32_le(p + 4) << 32);
}

static void write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void write_u64_le(uint8_t *p, uint64_t v) {
    write_u32_le(p, (uint32_t)(v & 0xFFFFFFFFu));
    write_u32_le(p + 4, (uint32_t)(v >> 32));
}

static uint8_t *make_pattern_u8(uint32_t w, uint32_t h, uint8_t ch, uint32_t seed) {
    size_t n = (size_t)w * (size_t)h * (size_t)ch;
    uint8_t *p = (uint8_t *)malloc(n);
    if (!p) return NULL;
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            for (uint8_t c = 0; c < ch; c++) {
                size_t idx = ((size_t)y * w + x) * ch + c;
                p[idx] = (uint8_t)(((x * 7u + y * 13u + c * 53u + seed * 31u) ^ (x >> 2) ^ (y >> 1)) & 0xFFu);
            }
        }
    }
    return p;
}

static uint8_t *make_pattern_u16(uint32_t w, uint32_t h, uint8_t ch, uint32_t seed) {
    size_t n = (size_t)w * (size_t)h * (size_t)ch;
    uint16_t *p = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!p) return NULL;
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            for (uint8_t c = 0; c < ch; c++) {
                size_t idx = ((size_t)y * w + x) * ch + c;
                p[idx] = (uint16_t)((x * 257u + y * 131u + c * 4099u + seed * 997u) & 0xFFFFu);
            }
        }
    }
    return (uint8_t *)p;
}

static uint8_t *make_pattern_fp16(uint32_t w, uint32_t h, uint8_t ch, uint32_t seed) {
    /* Valid non-NaN positive finite IEEE 754 binary16 values (exponent 1..20). */
    size_t n = (size_t)w * (size_t)h * (size_t)ch;
    uint16_t *p = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!p) return NULL;
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            for (uint8_t c = 0; c < ch; c++) {
                size_t idx = ((size_t)y * w + x) * ch + c;
                uint16_t exp = (uint16_t)(1u + ((x + y + c + seed) % 18u));
                uint16_t mant = (uint16_t)((x * 19u + y * 37u + c * 101u + seed * 13u) & 0x03FFu);
                p[idx] = (uint16_t)((exp << 10) | mant);
            }
        }
    }
    return (uint8_t *)p;
}

/* 1. Heterogeneous multi-image roundtrip + prefix SEQ placement + label tensor + v1 compat. */
TEST(heterogeneous_and_v1_compat) {
    uint8_t *px0 = make_pattern_u8(160, 120, 3, 1);    /* RGB 8-bit */
    uint8_t *px1 = make_pattern_u8(96, 140, 4, 2);     /* RGBA 8-bit */
    uint8_t *px2 = make_pattern_u8(128, 80, 1, 3);     /* Gray 8-bit */
    uint8_t *px3 = make_pattern_u16(100, 90, 3, 4);    /* RGB 16-bit */
    uint8_t *px4 = make_pattern_fp16(72, 68, 3, 5);    /* RGB float16 */
    ASSERT_TRUE(px0 && px1 && px2 && px3 && px4);

    rwt_encode_opts_t opts = rwt_default_encode_opts();
    opts.quality = 100;
    opts.tile_size = 64;

    rwt_seq_frame_input_t inputs[5];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].image = (rwt_image_t){160, 120, 3, 8, px0, 0};
    inputs[0].pts_ticks = 1000;
    inputs[0].label_id = 7;

    inputs[1].image = (rwt_image_t){96, 140, 4, 8, px1, 0};
    inputs[1].pts_ticks = 1001;
    inputs[1].label_id = 42;

    inputs[2].image = (rwt_image_t){128, 80, 1, 8, px2, 0};
    inputs[2].pts_ticks = 1002;
    inputs[2].label_id = 0;

    inputs[3].image = (rwt_image_t){100, 90, 3, 16, px3, 0};
    inputs[3].pts_ticks = 1003;
    inputs[3].label_id = 999;

    inputs[4].image = (rwt_image_t){72, 68, 3, 16, px4, 1};
    inputs[4].pts_ticks = 1004;
    inputs[4].label_id = 12345;

    uint8_t *seq_buf = NULL;
    size_t seq_size = 0;
    rwt_status_t st = rwt_seq_encode(
        inputs, 5, &opts,
        RWT_SEQ_FLAG_UNORDERED | RWT_SEQ_FLAG_HETEROGENEOUS,
        0, 1, &seq_buf, &seq_size);
    ASSERT_EQ(st, RWT_OK);
    ASSERT_TRUE(seq_buf != NULL && seq_size > RWT_HEADER_SIZE);

    /* Verify prefix SEQ placement: RWT_CHUNK_SEQ payload is placed at File Header payload_off. */
    uint64_t payload_off = read_u64_le(seq_buf + 48);
    rwt_seq_view_t view;
    st = rwt_seq_open(seq_buf, seq_size, &view);
    ASSERT_EQ(st, RWT_OK);
    ASSERT_EQ(view.seq.frame_count, 5);
    ASSERT_EQ(view.seq.desc_count, 5);
    ASSERT_TRUE((view.info.flags & RWT_FLAG_HAS_SEQ) != 0);
    ASSERT_TRUE((view.seq.seq_flags & RWT_SEQ_FLAG_HETEROGENEOUS) != 0);
    ASSERT_EQ((uint64_t)(view.seq_payload - view.base), payload_off);

    /* Verify v1 backward compatibility: rwt_decode() decodes Frame 0 bit-identically. */
    rwt_image_t v1_img;
    st = rwt_decode(seq_buf, seq_size, NULL, &v1_img);
    ASSERT_EQ(st, RWT_OK);
    ASSERT_EQ(v1_img.width, 160);
    ASSERT_EQ(v1_img.height, 120);
    ASSERT_EQ(v1_img.channels, 3);
    ASSERT_EQ(v1_img.bit_depth, 8);
    ASSERT_MEM_EQ(v1_img.data, px0, (size_t)160 * 120 * 3);
    rwt_image_free(&v1_img);

    /* Verify all 5 heterogeneous frames decode bit-identically + label_id tensor metadata. */
    for (uint32_t k = 0; k < 5; k++) {
        rwt_seq_frame_desc_t desc;
        st = rwt_seq_frame_info(&view, k, &desc);
        ASSERT_EQ(st, RWT_OK);
        ASSERT_EQ(desc.width, inputs[k].image.width);
        ASSERT_EQ(desc.height, inputs[k].image.height);
        ASSERT_EQ(desc.channels, inputs[k].image.channels);
        ASSERT_EQ(desc.bit_depth, inputs[k].image.bit_depth);
        ASSERT_EQ((desc.flags & RWT_FLAG_FLOAT) ? 1 : 0, inputs[k].image.is_float);
        ASSERT_EQ(desc.meta_edge_count, 1);

        /* Verify 16-byte-aligned RWT_META_TENSOR ("label") matches inputs[k].label_id via rwt_seq_find_frame_meta. */
        const uint8_t *tp = NULL;
        uint32_t t_sz = 0;
        st = rwt_seq_find_frame_meta(&view, k, RWT_EDGE_META, RWT_META_TENSOR, &tp, &t_sz);
        ASSERT_EQ(st, RWT_OK);
        ASSERT_EQ(t_sz, 36);
        ASSERT_EQ(rwt_seq_validate_tensor(tp, t_sz), RWT_OK);
        ASSERT_MEM_EQ(tp, "RWTN", 4);
        ASSERT_EQ(tp[4], RWT_TENSOR_DTYPE_U32);
        ASSERT_EQ(read_u64_le(tp + 8), 32);
        ASSERT_EQ(read_u32_le(tp + 32), inputs[k].label_id);

        rwt_image_t dec;
        st = rwt_seq_decode_frame(&view, k, NULL, &dec);
        ASSERT_EQ(st, RWT_OK);
        ASSERT_EQ(dec.width, inputs[k].image.width);
        ASSERT_EQ(dec.height, inputs[k].image.height);
        ASSERT_EQ(dec.channels, inputs[k].image.channels);
        ASSERT_EQ(dec.bit_depth, inputs[k].image.bit_depth);
        ASSERT_EQ(dec.is_float, inputs[k].image.is_float);
        size_t nbytes = (size_t)dec.width * dec.height * dec.channels * (dec.bit_depth > 8 ? 2u : 1u);
        ASSERT_MEM_EQ(dec.data, inputs[k].image.data, nbytes);
        rwt_image_free(&dec);
    }

    free(seq_buf);
    free(px0); free(px1); free(px2); free(px3); free(px4);
}

/* 2. Cross-frame DAG tile deduplication (4-frame UI/flipbook with static background). */
TEST(cross_frame_dag_dedup) {
    const uint32_t W = 256, H = 256, CH = 3;
    uint8_t *frames_px[4];
    rwt_seq_frame_input_t inputs[4];
    memset(inputs, 0, sizeof(inputs));

    uint8_t *bg = make_pattern_u8(W, H, CH, 77);
    ASSERT_TRUE(bg != NULL);

    for (uint32_t f = 0; f < 4; f++) {
        frames_px[f] = (uint8_t *)malloc((size_t)W * H * CH);
        ASSERT_TRUE(frames_px[f] != NULL);
        memcpy(frames_px[f], bg, (size_t)W * H * CH);
        /* Only modify a small 32x32 sprite inside tile (0,0) of each frame (15 of 16 tiles identical!). */
        for (uint32_t y = 8; y < 40; y++) {
            for (uint32_t x = 8; x < 40; x++) {
                size_t off = ((size_t)y * W + x) * CH;
                frames_px[f][off + 0] = (uint8_t)((f * 60u + x * 3u) & 255u);
                frames_px[f][off + 1] = (uint8_t)((f * 40u + y * 5u) & 255u);
                frames_px[f][off + 2] = (uint8_t)((200u - f * 30u) & 255u);
            }
        }
        inputs[f].image = (rwt_image_t){W, H, CH, 8, frames_px[f], 0};
        inputs[f].pts_ticks = f;
    }

    rwt_encode_opts_t opts = rwt_default_encode_opts();
    opts.quality = 100;
    opts.tile_size = 64; /* 4x4 = 16 tiles/frame -> 64 total tiles across 4 frames */

    uint8_t *buf_nodedup = NULL, *buf_dedup = NULL;
    size_t sz_nodedup = 0, sz_dedup = 0;

    ASSERT_EQ(rwt_seq_encode(inputs, 4, &opts, RWT_SEQ_FLAG_LOOP, 30, 1, &buf_nodedup, &sz_nodedup), RWT_OK);
    ASSERT_EQ(rwt_seq_encode(inputs, 4, &opts, RWT_SEQ_FLAG_LOOP | RWT_SEQ_FLAG_DEDUP_TILES, 30, 1, &buf_dedup, &sz_dedup), RWT_OK);

    rwt_seq_view_t v_no, v_yes;
    ASSERT_EQ(rwt_seq_open(buf_nodedup, sz_nodedup, &v_no), RWT_OK);
    ASSERT_EQ(rwt_seq_open(buf_dedup, sz_dedup, &v_yes), RWT_OK);

    /* Without dedup: 64 tile chunks + 1 SEQ = 65 chunks. With dedup: 16 + 3 = 19 tile chunks + 1 SEQ = 20 chunks! */
    ASSERT_EQ(v_no.info.chunk_count, 65);
    ASSERT_EQ(v_yes.info.chunk_count, 20);
    ASSERT_TRUE(sz_dedup < sz_nodedup / 2);

    /* All 4 frames must decode bit-identically. */
    for (uint32_t f = 0; f < 4; f++) {
        rwt_image_t dec;
        ASSERT_EQ(rwt_seq_decode_frame(&v_yes, f, NULL, &dec), RWT_OK);
        ASSERT_MEM_EQ(dec.data, frames_px[f], (size_t)W * H * CH);
        rwt_image_free(&dec);
    }

    free(buf_nodedup);
    free(buf_dedup);
    for (uint32_t f = 0; f < 4; f++) free(frames_px[f]);
    free(bg);
}

/* 3. mmap + madvise(MADV_RANDOM) + rwt_seq_decode_region_into + rwt_seq_decode_scaled (1/8). */
TEST(mmap_roi_and_scaled) {
    uint8_t *px0 = make_pattern_u8(512, 384, 3, 11);
    uint8_t *px1 = make_pattern_u8(640, 512, 3, 22);
    ASSERT_TRUE(px0 && px1);

    rwt_seq_frame_input_t inputs[2];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].image = (rwt_image_t){512, 384, 3, 8, px0, 0};
    inputs[1].image = (rwt_image_t){640, 512, 3, 8, px1, 0};

    rwt_encode_opts_t opts = rwt_default_encode_opts();
    opts.quality = 100;
    opts.tile_size = 128;
    opts.wavelet_levels = 3;

    uint8_t *seq_buf = NULL;
    size_t seq_size = 0;
    ASSERT_EQ(rwt_seq_encode(inputs, 2, &opts, RWT_SEQ_FLAG_UNORDERED, 0, 1, &seq_buf, &seq_size), RWT_OK);

    rwt_seq_view_t view;
#ifndef _WIN32
    char tmpl[] = "/tmp/rwt_seq_test_XXXXXX";
    int fd = mkstemp(tmpl);
    ASSERT_TRUE(fd >= 0);
    ssize_t wr = write(fd, seq_buf, seq_size);
    ASSERT_EQ((size_t)wr, seq_size);

    struct stat st_buf;
    ASSERT_EQ(fstat(fd, &st_buf), 0);
    void *mapped = mmap(NULL, (size_t)st_buf.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ASSERT_TRUE(mapped != MAP_FAILED);
    ASSERT_EQ(posix_madvise(mapped, (size_t)st_buf.st_size, POSIX_MADV_RANDOM), 0);

    ASSERT_EQ(rwt_seq_open((const uint8_t *)mapped, (size_t)st_buf.st_size, &view), RWT_OK);
#else
    ASSERT_EQ(rwt_seq_open(seq_buf, seq_size, &view), RWT_OK);
#endif

    /* Arbitrary ROI straddling tile boundaries on frame 1, with padded dst_row_bytes stride. */
    rwt_rect_t roi = {100, 90, 200, 180};
    size_t pad_stride = (size_t)roi.width * 3u + 19u;
    uint8_t *roi_dst = (uint8_t *)calloc(roi.height, pad_stride);
    ASSERT_TRUE(roi_dst != NULL);

    rwt_decode_opts_t dopts = rwt_default_decode_opts();
    dopts.threads = 0;
    ASSERT_EQ(rwt_seq_decode_region_into(&view, 1, roi, &dopts, roi_dst, pad_stride), RWT_OK);
    for (uint32_t y = 0; y < roi.height; y++) {
        const uint8_t *expected_row = px1 + ((size_t)(roi.y + y) * 640u + roi.x) * 3u;
        const uint8_t *got_row = roi_dst + (size_t)y * pad_stride;
        ASSERT_MEM_EQ(got_row, expected_row, (size_t)roi.width * 3u);
    }

    /* Also test 1T tightly-packed ROI decode on frame 0. */
    rwt_rect_t roi0 = {64, 64, 256, 256};
    uint8_t *roi0_dst = (uint8_t *)malloc((size_t)roi0.width * roi0.height * 3u);
    ASSERT_TRUE(roi0_dst != NULL);
    dopts.threads = 1;
    ASSERT_EQ(rwt_seq_decode_region_into(&view, 0, roi0, &dopts, roi0_dst, 0), RWT_OK);
    for (uint32_t y = 0; y < roi0.height; y++) {
        const uint8_t *expected_row = px0 + ((size_t)(roi0.y + y) * 512u + roi0.x) * 3u;
        const uint8_t *got_row = roi0_dst + (size_t)y * roi0.width * 3u;
        ASSERT_MEM_EQ(got_row, expected_row, (size_t)roi0.width * 3u);
    }

    /* 1/8 thumbnail decode via rwt_seq_decode_scaled(shift=3) on frame 1 (640x512 -> 80x64). */
    rwt_image_t thumb;
    ASSERT_EQ(rwt_seq_decode_scaled(&view, 1, 3, NULL, &thumb), RWT_OK);
    ASSERT_EQ(thumb.width, 80);
    ASSERT_EQ(thumb.height, 64);
    ASSERT_EQ(thumb.channels, 3);
    ASSERT_EQ(thumb.bit_depth, 8);
    rwt_image_free(&thumb);

    free(roi0_dst);
    free(roi_dst);
#ifndef _WIN32
    munmap(mapped, (size_t)st_buf.st_size);
    close(fd);
    unlink(tmpl);
#endif
    free(seq_buf);
    free(px0);
    free(px1);
}

/* 4. Corrupt / malicious SEQ rejection. */
TEST(corrupt_seq_rejection) {
    uint8_t *px = make_pattern_u8(64, 64, 3, 5);
    ASSERT_TRUE(px != NULL);

    rwt_seq_frame_input_t inputs[2];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].image = (rwt_image_t){64, 64, 3, 8, px, 0};
    inputs[1].image = (rwt_image_t){64, 64, 3, 8, px, 0};

    rwt_encode_opts_t opts = rwt_default_encode_opts();
    opts.quality = 100;
    opts.tile_size = 64;

    uint8_t *valid_buf = NULL;
    size_t valid_size = 0;
    ASSERT_EQ(rwt_seq_encode(inputs, 2, &opts, RWT_SEQ_FLAG_HETEROGENEOUS, 30, 1, &valid_buf, &valid_size), RWT_OK);

    rwt_seq_view_t valid_view;
    ASSERT_EQ(rwt_seq_open(valid_buf, valid_size, &valid_view), RWT_OK);
    uint64_t seq_off = (uint64_t)(valid_view.seq_payload - valid_view.base);
    uint32_t seq_sz = valid_view.seq_payload_size;
    uint32_t seq_chunk_idx = valid_view.info.chunk_count - 1u;
    uint64_t seq_ce_off = valid_view.chunk_table_off + (size_t)seq_chunk_idx * RWT_CHUNK_ENTRY_SIZE;

    /* (a) Invalid frame_idx. */
    rwt_seq_frame_desc_t desc;
    ASSERT_EQ(rwt_seq_frame_info(&valid_view, 2, &desc), RWT_ERR_INVALID_ARG);
    rwt_image_t dummy;
    ASSERT_EQ(rwt_seq_decode_frame(&valid_view, 99, NULL, &dummy), RWT_ERR_INVALID_ARG);

    /* (b) Bad SEQ magic (with recomputed chunk CRC so we specifically hit SEQ magic check). */
    uint8_t *bad_magic = (uint8_t *)malloc(valid_size);
    ASSERT_TRUE(bad_magic != NULL);
    memcpy(bad_magic, valid_buf, valid_size);
    bad_magic[seq_off + 0] = 'X';
    write_u32_le(bad_magic + seq_ce_off + 20, rwt_crc32(bad_magic + seq_off, seq_sz));
    rwt_seq_view_t v_bad;
    ASSERT_EQ(rwt_seq_open(bad_magic, valid_size, &v_bad), RWT_ERR_BAD_MAGIC);
    free(bad_magic);

    /* (c) Truncated descs (shrink SEQ chunk payload_size so descs are out of bounds). */
    uint8_t *trunc_descs = (uint8_t *)malloc(valid_size);
    ASSERT_TRUE(trunc_descs != NULL);
    memcpy(trunc_descs, valid_buf, valid_size);
    uint32_t short_sz = seq_sz - 16u;
    write_u32_le(trunc_descs + seq_ce_off + 16, short_sz);
    write_u32_le(trunc_descs + seq_ce_off + 20, rwt_crc32(trunc_descs + seq_off, short_sz));
    ASSERT_EQ(rwt_seq_open(trunc_descs, valid_size, &v_bad), RWT_ERR_CORRUPT);
    free(trunc_descs);

    /* (d) OOB first_edge_idx on frame 1 (recompute SEQ chunk CRC). */
    uint8_t *oob_edge = (uint8_t *)malloc(valid_size);
    ASSERT_TRUE(oob_edge != NULL);
    memcpy(oob_edge, valid_buf, valid_size);
    uint64_t entry1_off = seq_off + valid_view.seq.entries_off + RWT_SEQ_FRAME_ENTRY_SIZE;
    write_u32_le(oob_edge + entry1_off + 4, 0xFFFFFFF0u);
    write_u32_le(oob_edge + seq_ce_off + 20, rwt_crc32(oob_edge + seq_off, seq_sz));
    ASSERT_EQ(rwt_seq_open(oob_edge, valid_size, &v_bad), RWT_OK);
    ASSERT_EQ(rwt_seq_frame_info(&v_bad, 1, &desc), RWT_ERR_CORRUPT);
    ASSERT_EQ(rwt_seq_decode_frame(&v_bad, 1, NULL, &dummy), RWT_ERR_CORRUPT);
    free(oob_edge);

    /* (e) Standard v1 non-SEQ file rejected by rwt_seq_open. */
    uint8_t *v1_buf = NULL;
    size_t v1_size = 0;
    ASSERT_EQ(rwt_encode(&inputs[0].image, &opts, &v1_buf, &v1_size), RWT_OK);
    ASSERT_EQ(rwt_seq_open(v1_buf, v1_size, &v_bad), RWT_ERR_UNSUPPORTED);
    free(v1_buf);

    free(valid_buf);
    free(px);
}

/* 5. SEQ_SPEC §6.1 cross-frame DAG tile type-confusion rejection. */
TEST(cross_frame_type_confusion_rejected) {
    uint8_t *px0 = make_pattern_u8(64, 64, 3, 1);  /* RGB 8-bit */
    uint8_t *px1 = make_pattern_u16(64, 64, 4, 2); /* RGBA 16-bit */
    ASSERT_TRUE(px0 && px1);

    rwt_seq_frame_input_t inputs[2];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].image = (rwt_image_t){64, 64, 3, 8, px0, 0};
    inputs[1].image = (rwt_image_t){64, 64, 4, 16, px1, 0};

    rwt_encode_opts_t opts = rwt_default_encode_opts();
    opts.quality = 100;
    opts.tile_size = 64;

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_seq_encode(inputs, 2, &opts, RWT_SEQ_FLAG_HETEROGENEOUS, 30, 1, &buf, &sz), RWT_OK);

    rwt_seq_view_t view;
    ASSERT_EQ(rwt_seq_open(buf, sz, &view), RWT_OK);

    /* Mutate Frame 1's TILE_GRID edge (edge index 1) to point to Frame 0's tile chunk_id (1). */
    const uint8_t *ep1 = view.seq_payload + view.seq.entries_off + RWT_SEQ_FRAME_ENTRY_SIZE;
    uint32_t f1_edge_idx = read_u32_le(ep1 + 4);
    uint64_t f1_edge_off = view.edge_table_off + (size_t)f1_edge_idx * RWT_EDGE_ENTRY_SIZE;
    write_u32_le(buf + f1_edge_off + 4, 1u);

    rwt_seq_view_t v_bad;
    ASSERT_EQ(rwt_seq_open(buf, sz, &v_bad), RWT_ERR_CORRUPT);

    free(buf);
    free(px0);
    free(px1);
}

/* 6. HBD (16-bit) ROI decode into an odd-addressed (unaligned) destination buffer (ASan+UBSan safe). */
TEST(hbd_roi_unaligned_dst) {
    uint8_t *px0 = make_pattern_u16(128, 128, 3, 9);
    ASSERT_TRUE(px0 != NULL);

    rwt_seq_frame_input_t inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].image = (rwt_image_t){128, 128, 3, 16, px0, 0};

    rwt_encode_opts_t opts = rwt_default_encode_opts();
    opts.quality = 100;
    opts.tile_size = 64;

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_seq_encode(inputs, 1, &opts, 0, 30, 1, &buf, &sz), RWT_OK);

    rwt_seq_view_t view;
    ASSERT_EQ(rwt_seq_open(buf, sz, &view), RWT_OK);

    /* Full-tile-aligned ROI with tight stride into odd address (raw + 1). */
    rwt_rect_t roi = {0, 0, 128, 128};
    size_t nbytes = (size_t)128 * 128 * 3 * 2;
    uint8_t *raw = (uint8_t *)malloc(nbytes + 1u);
    ASSERT_TRUE(raw != NULL);
    uint8_t *odd_dst = raw + 1u;

    rwt_decode_opts_t dopts = rwt_default_decode_opts();
    dopts.verify_crc = true;
    ASSERT_EQ(rwt_seq_decode_region_into(&view, 0, roi, &dopts, odd_dst, 0), RWT_OK);
    ASSERT_MEM_EQ(odd_dst, px0, nbytes);

    /* Corrupt a tile payload byte and confirm verify_crc=true catches RWT_ERR_CRC_MISMATCH. */
    uint64_t t0_off = read_u64_le(buf + view.chunk_table_off + 8);
    buf[t0_off + 0] ^= 0xFFu;
    ASSERT_EQ(rwt_seq_decode_region_into(&view, 0, roi, &dopts, odd_dst, 0), RWT_ERR_CRC_MISMATCH);

    free(raw);
    free(buf);
    free(px0);
}

/* 7. RWT_META_TENSOR ("RWTN") validation per SEQ_SPEC §4 & §7. */
TEST(tensor_validation) {
    /* Valid 2D f32 tensor (2x3 = 6 floats = 24 bytes), name "box" (3 bytes):
       header(16) + shape(8) + name(3) = 27 -> align16 = 32, total = 56 bytes. */
    uint8_t t[64];
    memset(t, 0, sizeof(t));
    memcpy(t, "RWTN", 4);
    t[4] = RWT_TENSOR_DTYPE_F32;
    t[5] = 2; /* ndim */
    write_u16_le(t + 6, 3); /* name_len */
    write_u64_le(t + 8, 32); /* data_off */
    write_u32_le(t + 16, 2);
    write_u32_le(t + 20, 3);
    memcpy(t + 24, "box", 3);
    ASSERT_EQ(rwt_seq_validate_tensor(t, 56), RWT_OK);

    /* Truncated data payload. */
    ASSERT_EQ(rwt_seq_validate_tensor(t, 55), RWT_ERR_CORRUPT);

    /* Bad magic. */
    uint8_t bad[64];
    memcpy(bad, t, sizeof(t));
    bad[0] = 'X';
    ASSERT_EQ(rwt_seq_validate_tensor(bad, 56), RWT_ERR_BAD_MAGIC);

    /* dtype > 10. */
    memcpy(bad, t, sizeof(t));
    bad[4] = 11;
    ASSERT_EQ(rwt_seq_validate_tensor(bad, 56), RWT_ERR_CORRUPT);

    /* ndim > 8. */
    memcpy(bad, t, sizeof(t));
    bad[5] = 9;
    ASSERT_EQ(rwt_seq_validate_tensor(bad, 56), RWT_ERR_CORRUPT);

    /* Unaligned data_off (not multiple of 16). */
    memcpy(bad, t, sizeof(t));
    write_u64_le(bad + 8, 28);
    ASSERT_EQ(rwt_seq_validate_tensor(bad, 56), RWT_ERR_CORRUPT);

    /* data_off < min_off (16 + 8 + 3 = 27). */
    memcpy(bad, t, sizeof(t));
    write_u64_le(bad + 8, 16);
    ASSERT_EQ(rwt_seq_validate_tensor(bad, 56), RWT_ERR_CORRUPT);

    /* Shape multiplication overflow (0xFFFFFFFF * 0xFFFFFFFF * 0xFFFFFFFF). */
    memset(bad, 0, sizeof(bad));
    memcpy(bad, "RWTN", 4);
    bad[4] = RWT_TENSOR_DTYPE_U8;
    bad[5] = 3;
    write_u16_le(bad + 6, 0);
    write_u64_le(bad + 8, 32);
    write_u32_le(bad + 16, 0xFFFFFFFFu);
    write_u32_le(bad + 20, 0xFFFFFFFFu);
    write_u32_le(bad + 24, 0xFFFFFFFFu);
    ASSERT_EQ(rwt_seq_validate_tensor(bad, 64), RWT_ERR_CORRUPT);
}

/* 8. Non-sequential chunk_ids in mixed-format SEQ1 (valid + type-confused). */
TEST(non_sequential_chunk_ids) {
    uint8_t *px0 = make_pattern_u8(128, 64, 3, 31);   /* RGB 8-bit (2 tiles) */
    uint8_t *px1 = make_pattern_u16(128, 64, 4, 47);  /* RGBA 16-bit (2 tiles) */
    ASSERT_TRUE(px0 && px1);

    rwt_seq_frame_input_t inputs[2];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].image = (rwt_image_t){128, 64, 3, 8, px0, 0};
    inputs[1].image = (rwt_image_t){128, 64, 4, 16, px1, 0};

    rwt_encode_opts_t opts = rwt_default_encode_opts();
    opts.quality = 100;
    opts.tile_size = 64;

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_seq_encode(inputs, 2, &opts, RWT_SEQ_FLAG_HETEROGENEOUS, 30, 1, &buf, &sz), RWT_OK);

    rwt_seq_view_t orig;
    ASSERT_EQ(rwt_seq_open(buf, sz, &orig), RWT_OK);

    /* Remap all chunk_ids to non-sequential descending IDs (1000 + (C - c) * 7). */
    uint32_t C = orig.info.chunk_count;
    for (uint32_t c = 0; c < C; c++) {
        uint64_t ce_off = orig.chunk_table_off + (size_t)c * RWT_CHUNK_ENTRY_SIZE;
        uint32_t new_id = 1000u + (C - c) * 7u;
        write_u32_le(buf + ce_off + 0, new_id);
    }
    for (uint32_t e = 0; e < orig.info.edge_count; e++) {
        uint64_t ee_off = orig.edge_table_off + (size_t)e * RWT_EDGE_ENTRY_SIZE;
        uint32_t old_dst = read_u32_le(buf + ee_off + 4);
        ASSERT_TRUE(old_dst >= 1u && old_dst <= C);
        uint32_t new_dst = 1000u + (C - (old_dst - 1u)) * 7u;
        write_u32_le(buf + ee_off + 4, new_dst);
    }

    rwt_seq_view_t view;
    ASSERT_EQ(rwt_seq_open(buf, sz, &view), RWT_OK);

    for (uint32_t k = 0; k < 2; k++) {
        rwt_image_t dec;
        ASSERT_EQ(rwt_seq_decode_frame(&view, k, NULL, &dec), RWT_OK);
        size_t nbytes = (size_t)dec.width * dec.height * dec.channels * (dec.bit_depth > 8 ? 2u : 1u);
        ASSERT_MEM_EQ(dec.data, inputs[k].image.data, nbytes);
        rwt_image_free(&dec);
    }

    /* Mutate Frame 1's first tile edge to point to Frame 0's non-sequential tile chunk_id -> type confusion. */
    uint32_t f0_tile0_id = 1000u + C * 7u;
    const uint8_t *ep1 = view.seq_payload + view.seq.entries_off + RWT_SEQ_FRAME_ENTRY_SIZE;
    uint32_t f1_edge_idx = read_u32_le(ep1 + 4);
    uint64_t f1_edge_off = view.edge_table_off + (size_t)f1_edge_idx * RWT_EDGE_ENTRY_SIZE;
    write_u32_le(buf + f1_edge_off + 4, f0_tile0_id);

    rwt_seq_view_t v_bad;
    ASSERT_EQ(rwt_seq_open(buf, sz, &v_bad), RWT_ERR_CORRUPT);

    free(buf);
    free(px0);
    free(px1);
}

/* 9. Reserved fields consistency (sh.reserved0, sh.reserved1, desc.reserved0, desc.reserved1). */
TEST(reserved_fields_rejected) {
    uint8_t *px = make_pattern_u8(64, 64, 3, 13);
    ASSERT_TRUE(px != NULL);

    rwt_seq_frame_input_t inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].image = (rwt_image_t){64, 64, 3, 8, px, 0};

    rwt_encode_opts_t opts = rwt_default_encode_opts();
    opts.quality = 100;
    opts.tile_size = 64;

    uint8_t *valid_buf = NULL;
    size_t valid_size = 0;
    ASSERT_EQ(rwt_seq_encode(inputs, 1, &opts, RWT_SEQ_FLAG_HETEROGENEOUS, 30, 1, &valid_buf, &valid_size), RWT_OK);

    rwt_seq_view_t base_v;
    ASSERT_EQ(rwt_seq_open(valid_buf, valid_size, &base_v), RWT_OK);
    uint64_t seq_off = (uint64_t)(base_v.seq_payload - base_v.base);
    uint32_t seq_sz = base_v.seq_payload_size;
    uint64_t seq_ce_off = base_v.chunk_table_off + (size_t)(base_v.info.chunk_count - 1u) * RWT_CHUNK_ENTRY_SIZE;

    uint8_t *mut = (uint8_t *)malloc(valid_size);
    ASSERT_TRUE(mut != NULL);
    rwt_seq_view_t v_bad;
    rwt_seq_frame_desc_t desc;

    /* (a) Non-zero sh.reserved0 (offset 28). */
    memcpy(mut, valid_buf, valid_size);
    write_u32_le(mut + seq_off + 28, 1u);
    write_u32_le(mut + seq_off + 56, rwt_crc32(mut + seq_off, 56));
    write_u32_le(mut + seq_ce_off + 20, rwt_crc32(mut + seq_off, seq_sz));
    ASSERT_EQ(rwt_seq_open(mut, valid_size, &v_bad), RWT_ERR_CORRUPT);

    /* (b) Non-zero sh.reserved1 (offset 60). */
    memcpy(mut, valid_buf, valid_size);
    write_u32_le(mut + seq_off + 60, 1u);
    write_u32_le(mut + seq_ce_off + 20, rwt_crc32(mut + seq_off, seq_sz));
    ASSERT_EQ(rwt_seq_open(mut, valid_size, &v_bad), RWT_ERR_CORRUPT);

    /* (c) Non-zero desc.reserved0[1] (offset descs_off + 18). */
    memcpy(mut, valid_buf, valid_size);
    mut[seq_off + base_v.seq.descs_off + 18] = 0x42u;
    write_u32_le(mut + seq_ce_off + 20, rwt_crc32(mut + seq_off, seq_sz));
    ASSERT_EQ(rwt_seq_open(mut, valid_size, &v_bad), RWT_OK);
    ASSERT_EQ(rwt_seq_frame_info(&v_bad, 0, &desc), RWT_ERR_CORRUPT);

    /* (d) Non-zero desc.reserved1 (offset descs_off + 28). */
    memcpy(mut, valid_buf, valid_size);
    write_u32_le(mut + seq_off + base_v.seq.descs_off + 28, 0xDEADBEEFu);
    write_u32_le(mut + seq_ce_off + 20, rwt_crc32(mut + seq_off, seq_sz));
    ASSERT_EQ(rwt_seq_open(mut, valid_size, &v_bad), RWT_OK);
    ASSERT_EQ(rwt_seq_frame_info(&v_bad, 0, &desc), RWT_ERR_CORRUPT);

    free(mut);
    free(valid_buf);
    free(px);
}

/* 10. rwt_seq_find_frame_meta error handling (missing, no-meta frame, invalid frame, CRC mismatch). */
TEST(find_frame_meta_edge_cases) {
    uint8_t *px = make_pattern_u8(64, 64, 3, 19);
    ASSERT_TRUE(px != NULL);

    rwt_seq_frame_input_t inputs[2];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].image = (rwt_image_t){64, 64, 3, 8, px, 0};
    inputs[0].label_id = 55;
    inputs[1].image = (rwt_image_t){64, 64, 3, 8, px, 0};
    inputs[1].label_id = 0; /* no metadata attached when not UNORDERED */

    rwt_encode_opts_t opts = rwt_default_encode_opts();
    opts.quality = 100;
    opts.tile_size = 64;

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_seq_encode(inputs, 2, &opts, 0, 30, 1, &buf, &sz), RWT_OK);

    rwt_seq_view_t view;
    ASSERT_EQ(rwt_seq_open(buf, sz, &view), RWT_OK);

    const uint8_t *ptr = NULL;
    uint32_t msz = 0;

    /* Valid lookup on frame 0. */
    ASSERT_EQ(rwt_seq_find_frame_meta(&view, 0, RWT_EDGE_META, RWT_META_TENSOR, &ptr, &msz), RWT_OK);
    ASSERT_EQ(msz, 36);
    ASSERT_EQ(read_u32_le(ptr + 32), 55u);

    /* Missing param on frame 0. */
    ASSERT_EQ(rwt_seq_find_frame_meta(&view, 0, RWT_EDGE_META, RWT_META_EXIF, &ptr, &msz), RWT_ERR_UNSUPPORTED);

    /* Frame 1 has meta_edge_count == 0. */
    ASSERT_EQ(rwt_seq_find_frame_meta(&view, 1, RWT_EDGE_META, RWT_META_TENSOR, &ptr, &msz), RWT_ERR_UNSUPPORTED);

    /* Invalid frame_idx and NULL args. */
    ASSERT_EQ(rwt_seq_find_frame_meta(&view, 2, RWT_EDGE_META, RWT_META_TENSOR, &ptr, &msz), RWT_ERR_INVALID_ARG);
    ASSERT_EQ(rwt_seq_find_frame_meta(NULL, 0, RWT_EDGE_META, RWT_META_TENSOR, &ptr, &msz), RWT_ERR_INVALID_ARG);
    ASSERT_EQ(rwt_seq_find_frame_meta(&view, 0, RWT_EDGE_META, RWT_META_TENSOR, NULL, &msz), RWT_ERR_INVALID_ARG);

    /* Corrupt a byte inside frame 0's metadata chunk payload -> RWT_ERR_CRC_MISMATCH. */
    size_t meta_off = (size_t)(ptr - buf);
    buf[meta_off + 32] ^= 0xFFu;
    ASSERT_EQ(rwt_seq_find_frame_meta(&view, 0, RWT_EDGE_META, RWT_META_TENSOR, &ptr, &msz), RWT_ERR_CRC_MISMATCH);

    free(buf);
    free(px);
}

/* 11. Overlapping-edge O(F*E) DoS rejection in rwt_seq_open + quality==0 clamp & invalid wavelet_type rejection. */
TEST(overlapping_edges_dos_and_opts_validation) {
    uint8_t *px0 = make_pattern_u8(128, 64, 3, 7);
    uint8_t *px1 = make_pattern_u16(128, 64, 4, 11);
    ASSERT_TRUE(px0 && px1);

    rwt_seq_frame_input_t inputs[2];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].image = (rwt_image_t){128, 64, 3, 8, px0, 0};
    inputs[1].image = (rwt_image_t){128, 64, 4, 16, px1, 0};

    /* (a) Invalid wavelet_type > RWT_WAVELET_97 rejected with RWT_ERR_INVALID_ARG. */
    rwt_encode_opts_t bad_opts = rwt_default_encode_opts();
    bad_opts.wavelet_type = 99;
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_seq_encode(inputs, 2, &bad_opts, RWT_SEQ_FLAG_HETEROGENEOUS, 30, 1, &buf, &sz),
              RWT_ERR_INVALID_ARG);

    /* (b) quality == 0 clamped cleanly to 1 and roundtrips through rwt_seq_open/frame_info/decode. */
    rwt_encode_opts_t q0_opts = rwt_default_encode_opts();
    q0_opts.quality = 0;
    q0_opts.tile_size = 64;
    ASSERT_EQ(rwt_seq_encode(inputs, 2, &q0_opts, RWT_SEQ_FLAG_HETEROGENEOUS, 30, 1, &buf, &sz), RWT_OK);

    rwt_seq_view_t view;
    ASSERT_EQ(rwt_seq_open(buf, sz, &view), RWT_OK);
    rwt_seq_frame_desc_t desc;
    ASSERT_EQ(rwt_seq_frame_info(&view, 0, &desc), RWT_OK);
    ASSERT_EQ(desc.quality, 1u);
    rwt_image_t dec;
    ASSERT_EQ(rwt_seq_decode_frame(&view, 0, NULL, &dec), RWT_OK);
    ASSERT_EQ(dec.width, 128u);
    ASSERT_EQ(dec.height, 64u);
    rwt_image_free(&dec);

    /* (c) Overlapping-edge DoS: both frames claim [0..edge_count-1], so sum(e_cnt) > info.edge_count. */
    uint64_t seq_off = (uint64_t)(view.seq_payload - view.base);
    uint32_t seq_sz = view.seq_payload_size;
    uint64_t seq_ce_off = view.chunk_table_off + (size_t)(view.info.chunk_count - 1u) * RWT_CHUNK_ENTRY_SIZE;
    uint32_t ec = view.info.edge_count;
    ASSERT_TRUE(ec >= 4u);

    uint64_t e0_off = seq_off + view.seq.entries_off;
    uint64_t e1_off = e0_off + RWT_SEQ_FRAME_ENTRY_SIZE;
    write_u32_le(buf + e0_off + 4, 0u);
    write_u32_le(buf + e0_off + 16, ec);
    write_u32_le(buf + e1_off + 4, 0u);
    write_u32_le(buf + e1_off + 16, ec);
    write_u32_le(buf + seq_ce_off + 20, rwt_crc32(buf + seq_off, seq_sz));

    rwt_seq_view_t v_bad;
    ASSERT_EQ(rwt_seq_open(buf, sz, &v_bad), RWT_ERR_CORRUPT);

    free(buf);
    free(px0);
    free(px1);
}

/* 12. rwt_seq_decode_region_scaled matches cropping rwt_seq_decode_scaled bit-for-bit (8-bit & 16-bit HBD, 1T & MT). */
TEST(region_scaled_matches_full_scaled) {
    const uint32_t w0 = 300, h0 = 260;
    const uint32_t w1 = 280, h1 = 240;
    uint8_t *px0 = make_pattern_u8(w0, h0, 3, 13);
    uint8_t *px1 = make_pattern_u16(w1, h1, 1, 29);
    ASSERT_TRUE(px0 && px1);

    rwt_seq_frame_input_t inputs[2];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].image = (rwt_image_t){w0, h0, 3, 8, px0, 0};
    inputs[1].image = (rwt_image_t){w1, h1, 1, 16, px1, 0};

    rwt_encode_opts_t opts = rwt_default_encode_opts();
    opts.quality = 100;
    opts.tile_size = 128;
    opts.wavelet_type = RWT_WAVELET_53;
    opts.wavelet_levels = 3;

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_seq_encode(inputs, 2, &opts, RWT_SEQ_FLAG_HETEROGENEOUS, 24, 1, &buf, &sz), RWT_OK);

    rwt_seq_view_t view;
    ASSERT_EQ(rwt_seq_open(buf, sz, &view), RWT_OK);

    /* Invalid args */
    rwt_image_t dummy;
    rwt_rect_t bad_roi = {0, 0, 0, 16};
    ASSERT_EQ(rwt_seq_decode_region_scaled(&view, 0, bad_roi, 1, NULL, &dummy), RWT_ERR_INVALID_ARG);
    ASSERT_EQ(rwt_seq_decode_region_scaled(&view, 0, (rwt_rect_t){0, 0, 16, 16}, 6, NULL, &dummy), RWT_ERR_INVALID_ARG);
    ASSERT_EQ(rwt_seq_decode_region_scaled(&view, 2, (rwt_rect_t){0, 0, 16, 16}, 1, NULL, &dummy), RWT_ERR_INVALID_ARG);

    for (uint32_t fi = 0; fi < 2; fi++) {
        uint32_t fw = (fi == 0) ? w0 : w1;
        uint32_t fh = (fi == 0) ? h0 : h1;
        uint8_t ch = (fi == 0) ? 3u : 1u;
        size_t px_bytes = (size_t)ch * ((fi == 0) ? 1u : 2u);
        rwt_rect_t roi = {37, 41, fw - 70u, fh - 80u};

        for (uint8_t shift = 0; shift <= 3; shift++) {
            rwt_image_t full_sc;
            ASSERT_EQ(rwt_seq_decode_scaled(&view, fi, shift, NULL, &full_sc), RWT_OK);

            uint32_t step = 128u;
            for (uint8_t s = 0; s < shift; s++) step = (step + 1u) / 2u;
            uint32_t sx0 = (roi.x / 128u) * step + ((roi.x % 128u) >> shift);
            uint32_t sy0 = (roi.y / 128u) * step + ((roi.y % 128u) >> shift);
            uint32_t sx1 = ((roi.x + roi.width - 1u) / 128u) * step + (((roi.x + roi.width - 1u) % 128u) >> shift) + 1u;
            uint32_t sy1 = ((roi.y + roi.height - 1u) / 128u) * step + (((roi.y + roi.height - 1u) % 128u) >> shift) + 1u;

            uint32_t tmodes[2] = {1, 4};
            for (int tm = 0; tm < 2; tm++) {
                rwt_decode_opts_t dopts = rwt_default_decode_opts();
                dopts.threads = tmodes[tm];
                dopts.verify_crc = true;
                rwt_image_t reg;
                ASSERT_EQ(rwt_seq_decode_region_scaled(&view, fi, roi, shift, &dopts, &reg), RWT_OK);
                ASSERT_EQ(reg.width, sx1 - sx0);
                ASSERT_EQ(reg.height, sy1 - sy0);
                ASSERT_EQ(reg.channels, full_sc.channels);
                ASSERT_EQ(reg.bit_depth, full_sc.bit_depth);
                for (uint32_t y = 0; y < reg.height; y++) {
                    const uint8_t *ref_row = full_sc.data + ((size_t)(sy0 + y) * full_sc.width + sx0) * px_bytes;
                    const uint8_t *got_row = reg.data + (size_t)y * reg.width * px_bytes;
                    ASSERT_MEM_EQ(got_row, ref_row, (size_t)reg.width * px_bytes);
                }
                rwt_image_free(&reg);
            }

            /* Direct zero-malloc _into check with padded stride and unaligned HBD dst_buf */
            uint32_t out_w = sx1 - sx0;
            uint32_t out_h = sy1 - sy0;
            size_t min_row = (size_t)out_w * px_bytes;
            size_t pad_row = min_row + 19u;
            uint8_t *raw_dst = (uint8_t *)malloc(pad_row * (size_t)out_h + 4u);
            ASSERT_TRUE(raw_dst != NULL);
            memset(raw_dst, 0xA5, pad_row * (size_t)out_h + 4u);
            /* Intentionally use +1 byte offset on HBD frame to verify unaligned safe fallback */
            uint8_t *dst_ptr = (fi == 1) ? (raw_dst + 1u) : raw_dst;
            ASSERT_EQ(rwt_seq_decode_region_scaled_into(&view, fi, roi, shift, NULL, dst_ptr, min_row - 1u), RWT_ERR_INVALID_ARG);
            if (out_h > 1u) {
                ASSERT_EQ(rwt_seq_decode_region_scaled_into(&view, fi, roi, shift, NULL, dst_ptr, SIZE_MAX), RWT_ERR_INVALID_ARG);
            }
            ASSERT_EQ(rwt_seq_decode_region_scaled_into(&view, fi, roi, shift, NULL, dst_ptr, pad_row), RWT_OK);
            for (uint32_t y = 0; y < out_h; y++) {
                const uint8_t *ref_row = full_sc.data + ((size_t)(sy0 + y) * full_sc.width + sx0) * px_bytes;
                const uint8_t *got_row = dst_ptr + (size_t)y * pad_row;
                ASSERT_MEM_EQ(got_row, ref_row, min_row);
                for (size_t p = min_row; p < pad_row; p++) {
                    ASSERT_EQ(got_row[p], 0xA5u);
                }
            }
            free(raw_dst);

            rwt_image_free(&full_sc);
        }
    }

    free(buf);
    free(px0);
    free(px1);
}

/* 13. Generic RWT_META_TENSOR pack & zero-copy parse roundtrip (scalar, 2D f32, unnamed, invalid args). */
TEST(tensor_pack_and_parse_roundtrip) {
    /* 2D float32 bounding boxes tensor [2, 4] named "boxes" */
    const uint32_t shape[2] = {2u, 4u};
    const float boxes[8] = {10.5f, 20.25f, 100.0f, 200.0f, 5.0f, 6.0f, 50.0f, 60.0f};
    uint8_t *tbuf = NULL;
    size_t tsz = 0;
    ASSERT_EQ(rwt_seq_pack_tensor(RWT_TENSOR_DTYPE_F32, shape, 2, "boxes", boxes, sizeof(boxes), &tbuf, &tsz), RWT_OK);
    ASSERT_TRUE(tbuf != NULL);
    ASSERT_EQ(rwt_seq_validate_tensor(tbuf, tsz), RWT_OK);

    rwt_tensor_view_t tv;
    ASSERT_EQ(rwt_seq_parse_tensor(tbuf, tsz, &tv), RWT_OK);
    ASSERT_EQ(tv.dtype, RWT_TENSOR_DTYPE_F32);
    ASSERT_EQ(tv.ndim, 2u);
    ASSERT_EQ(tv.shape[0], 2u);
    ASSERT_EQ(tv.shape[1], 4u);
    ASSERT_EQ(tv.name_len, 5u);
    ASSERT_MEM_EQ(tv.name, "boxes", 5);
    ASSERT_EQ(tv.data_size, sizeof(boxes));
    ASSERT_EQ(((size_t)(tv.data - tbuf)) & 15u, 0u);
    ASSERT_MEM_EQ(tv.data, boxes, sizeof(boxes));
    free(tbuf);

    /* Scalar unnamed u32 tensor (ndim == 0) */
    uint32_t scalar_val = 0x12345678u;
    ASSERT_EQ(rwt_seq_pack_tensor(RWT_TENSOR_DTYPE_U32, NULL, 0, NULL, &scalar_val, sizeof(scalar_val), &tbuf, &tsz), RWT_OK);
    ASSERT_EQ(rwt_seq_parse_tensor(tbuf, tsz, &tv), RWT_OK);
    ASSERT_EQ(tv.dtype, RWT_TENSOR_DTYPE_U32);
    ASSERT_EQ(tv.ndim, 0u);
    ASSERT_EQ(tv.name_len, 0u);
    ASSERT_TRUE(tv.name == NULL);
    ASSERT_EQ(tv.data_size, 4u);
    ASSERT_MEM_EQ(tv.data, &scalar_val, 4);
    free(tbuf);

    /* Invalid pack arguments rejected */
    ASSERT_EQ(rwt_seq_pack_tensor(11, shape, 2, "x", boxes, sizeof(boxes), &tbuf, &tsz), RWT_ERR_INVALID_ARG);
    ASSERT_EQ(rwt_seq_pack_tensor(RWT_TENSOR_DTYPE_F32, shape, 9, "x", boxes, sizeof(boxes), &tbuf, &tsz), RWT_ERR_INVALID_ARG);
    ASSERT_EQ(rwt_seq_pack_tensor(RWT_TENSOR_DTYPE_F32, shape, 2, "x", boxes, sizeof(boxes) - 4u, &tbuf, &tsz), RWT_ERR_INVALID_ARG);
}

/* 14. Per-frame custom aux_chunks (generic RWT_META_TENSOR + custom user extension 0x8001) and rwt_seq_roi_ranges(). */
TEST(per_frame_aux_chunks_and_roi_ranges) {
    const uint32_t w = 256, h = 256;
    uint8_t *px0 = make_pattern_u8(w, h, 3, 5);
    uint8_t *px1 = make_pattern_u8(w, h, 3, 17);
    ASSERT_TRUE(px0 && px1);

    /* Pack a 2D float32 "boxes" tensor via rwt_seq_pack_tensor() and attach to frame 1 */
    const uint32_t shape[2] = {2u, 4u};
    const float boxes[8] = {1.0f, 2.0f, 30.0f, 40.0f, 50.0f, 60.0f, 90.0f, 120.0f};
    uint8_t *tbuf = NULL;
    size_t tsz = 0;
    ASSERT_EQ(rwt_seq_pack_tensor(RWT_TENSOR_DTYPE_F32, shape, 2, "boxes", boxes, sizeof(boxes), &tbuf, &tsz), RWT_OK);

    const uint8_t custom_blob[] = {0xDE, 0xAD, 0xBE, 0xEF, 0x42};
    rwt_aux_chunk_t frame1_aux[2];
    frame1_aux[0].chunk_type = RWT_CHUNK_META;
    frame1_aux[0].edge_type = RWT_EDGE_META;
    frame1_aux[0].param = RWT_META_TENSOR;
    frame1_aux[0].data = tbuf;
    frame1_aux[0].size = (uint32_t)tsz;
    frame1_aux[1].chunk_type = 0x8001u; /* private/user-defined extension range (SPEC §3.2) */
    frame1_aux[1].edge_type = 0x8001u;
    frame1_aux[1].param = 0x8002u;
    frame1_aux[1].data = custom_blob;
    frame1_aux[1].size = (uint32_t)sizeof(custom_blob);

    rwt_seq_frame_input_t inputs[2];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].image = (rwt_image_t){w, h, 3, 8, px0, 0};
    inputs[0].label_id = 7;
    inputs[1].image = (rwt_image_t){w, h, 3, 8, px1, 0};
    inputs[1].aux_chunks = frame1_aux;
    inputs[1].aux_count = 2;

    rwt_encode_opts_t opts = rwt_default_encode_opts();
    opts.quality = 100;
    opts.tile_size = 64; /* 4x4 = 16 tiles per frame */
    opts.wavelet_type = RWT_WAVELET_53;

    /* Invalid aux_chunks == NULL or reserved structural chunk/edge types rejected */
    rwt_seq_frame_input_t bad_in = inputs[1];
    bad_in.aux_chunks = NULL;
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_seq_encode(&bad_in, 1, &opts, 0, 24, 1, &buf, &sz), RWT_ERR_INVALID_ARG);

    rwt_aux_chunk_t bad_aux = frame1_aux[0];
    bad_aux.chunk_type = RWT_CHUNK_SEQ;
    bad_in.aux_chunks = &bad_aux;
    bad_in.aux_count = 1;
    ASSERT_EQ(rwt_seq_encode(&bad_in, 1, &opts, 0, 24, 1, &buf, &sz), RWT_ERR_INVALID_ARG);

    bad_aux = frame1_aux[0];
    bad_aux.edge_type = RWT_EDGE_SEQ;
    ASSERT_EQ(rwt_seq_encode(&bad_in, 1, &opts, 0, 24, 1, &buf, &sz), RWT_ERR_INVALID_ARG);

    bad_aux = frame1_aux[0];
    bad_aux.edge_type = RWT_EDGE_TILE_GRID;
    ASSERT_EQ(rwt_seq_encode(&bad_in, 1, &opts, 0, 24, 1, &buf, &sz), RWT_ERR_INVALID_ARG);

    ASSERT_EQ(rwt_seq_encode(inputs, 2, &opts, RWT_SEQ_FLAG_DEDUP_TILES, 24, 1, &buf, &sz), RWT_OK);

    rwt_seq_view_t view;
    ASSERT_EQ(rwt_seq_open(buf, sz, &view), RWT_OK);

    /* Retrieve and parse frame 1's generic RWT_META_TENSOR zero-copy */
    const uint8_t *mptr = NULL;
    uint32_t msz = 0;
    ASSERT_EQ(rwt_seq_find_frame_meta(&view, 1, RWT_EDGE_META, RWT_META_TENSOR, &mptr, &msz), RWT_OK);
    rwt_tensor_view_t tv;
    ASSERT_EQ(rwt_seq_parse_tensor(mptr, msz, &tv), RWT_OK);
    ASSERT_EQ(tv.dtype, RWT_TENSOR_DTYPE_F32);
    ASSERT_EQ(tv.ndim, 2u);
    ASSERT_EQ(tv.shape[0], 2u);
    ASSERT_EQ(tv.shape[1], 4u);
    ASSERT_EQ(tv.name_len, 5u);
    ASSERT_MEM_EQ(tv.name, "boxes", 5);
    ASSERT_EQ(((size_t)(mptr - buf)) & 63u, 0u);
    ASSERT_EQ(((size_t)(tv.data - mptr)) & 15u, 0u);
    ASSERT_MEM_EQ(tv.data, boxes, sizeof(boxes));

    /* Retrieve frame 1's private 0x8001/0x8002 extension chunk */
    ASSERT_EQ(rwt_seq_find_frame_meta(&view, 1, 0x8001u, 0x8002u, &mptr, &msz), RWT_OK);
    ASSERT_EQ(msz, (uint32_t)sizeof(custom_blob));
    ASSERT_MEM_EQ(mptr, custom_blob, sizeof(custom_blob));

    /* rwt_seq_roi_ranges() on frame 1 (2x2 ROI tiles out of 4x4 Hilbert-ordered tiles) */
    rwt_rect_t roi = {10, 10, 100, 100};
    uint32_t rcnt = 0;
    ASSERT_EQ(rwt_seq_roi_ranges(&view, 1, roi, NULL, 0, &rcnt), RWT_OK);
    ASSERT_EQ(rcnt, 4u);

    rwt_byte_range_t ranges[4];
    ASSERT_EQ(rwt_seq_roi_ranges(&view, 1, roi, ranges, 2, &rcnt), RWT_ERR_BUFFER_TOO_SMALL);
    ASSERT_EQ(rcnt, 4u);
    ASSERT_EQ(rwt_seq_roi_ranges(&view, 1, roi, ranges, 4, &rcnt), RWT_OK);
    ASSERT_EQ(rcnt, 4u);
    for (uint32_t i = 0; i < 4; i++) {
        ASSERT_TRUE((ranges[i].offset & 63ull) == 0ull);
        ASSERT_TRUE(ranges[i].size > 0u);
        ASSERT_TRUE(ranges[i].offset + ranges[i].size <= sz);
        if (i > 0) ASSERT_TRUE(ranges[i].offset > ranges[i - 1].offset);
    }

    /* Coalesce Hilbert-adjacent tile ranges into 1 HTTP Range 206 request */
    uint32_t merged_cnt = 0;
    ASSERT_EQ(rwt_merge_byte_ranges(ranges, 4, 64, &merged_cnt), RWT_OK);
    ASSERT_EQ(merged_cnt, 1u);

    free(buf);
    free(tbuf);
    free(px0);
    free(px1);
}

int main(void) {
    TEST_SUITE_BEGIN("SEQ1 Sequence & ML Dataset Extension");
    RUN_TEST(heterogeneous_and_v1_compat);
    RUN_TEST(cross_frame_dag_dedup);
    RUN_TEST(mmap_roi_and_scaled);
    RUN_TEST(corrupt_seq_rejection);
    RUN_TEST(cross_frame_type_confusion_rejected);
    RUN_TEST(hbd_roi_unaligned_dst);
    RUN_TEST(tensor_validation);
    RUN_TEST(non_sequential_chunk_ids);
    RUN_TEST(reserved_fields_rejected);
    RUN_TEST(find_frame_meta_edge_cases);
    RUN_TEST(overlapping_edges_dos_and_opts_validation);
    RUN_TEST(region_scaled_matches_full_scaled);
    RUN_TEST(tensor_pack_and_parse_roundtrip);
    RUN_TEST(per_frame_aux_chunks_and_roi_ranges);
    return TEST_SUITE_END();
}
