/* SPDX-License-Identifier: Apache-2.0 */
/*
 * End-to-End .rwt -> Apple Metal Hybrid Decoder Benchmark (Architecture A — Hybrid UMA)
 *
 * Stage 1 (CPU MT):  rwt_decode_tiles_to_subbands() decodes entropy streams + MED unpack
 *                    directly into a shared UMA MTLBuffer (skips CPU IDWT & YCoCg-R).
 * Stage 2 (Metal):   Multi-level 2D Le Gall 5/3 IDWT + L0 fused YCoCg-R -> RGBA8 MTLTexture
 *                    (and a second L0 fused kernel -> contiguous FP16 [3, H, W] CHW MTLBuffer).
 *
 * Build:
 *   clang -O3 -Wall -Wextra -Iinclude -fobjc-arc \
 *         src/entropy.c src/transform.c src/container.c src/codec.c \
 *         examples/metal_hybrid_bench.m \
 *         -framework Metal -framework Foundation -lm -pthread \
 *         -o build/metal_hybrid_bench
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ranset.h"

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    uint32_t num_tiles;
    uint32_t channels;
    uint32_t plane_stride;
    uint32_t level;
    uint32_t img_w;
    uint32_t img_h;
} rwt_metal_pass_params_t;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_UPTIME_RAW, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_of(double *arr, int n) {
    if (n <= 0) return 0.0;
    qsort(arr, (size_t)n, sizeof(double), cmp_double);
    if (n & 1) return arr[n / 2];
    return 0.5 * (arr[n / 2 - 1] + arr[n / 2]);
}

static double mean_of(const double *arr, int n) {
    if (n <= 0) return 0.0;
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += arr[i];
    return sum / (double)n;
}

/* === Minimal P6 PPM Reader === */

static int ppm_read_token(FILE *fp, char *buf, size_t cap) {
    int c;
    for (;;) {
        c = fgetc(fp);
        if (c == EOF) return 0;
        if (c == '#') {
            while ((c = fgetc(fp)) != EOF && c != '\n') {}
            continue;
        }
        if (!isspace(c)) break;
    }
    size_t len = 0;
    while (c != EOF && !isspace(c)) {
        if (c == '#') {
            while ((c = fgetc(fp)) != EOF && c != '\n') {}
            break;
        }
        if (len + 1 < cap) buf[len++] = (char)c;
        c = fgetc(fp);
    }
    buf[len] = '\0';
    return len > 0;
}

static int load_ppm_p6(const char *path, rwt_image_t *out_img) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;

    char tok[64];
    if (!ppm_read_token(fp, tok, sizeof(tok)) || strcmp(tok, "P6") != 0) {
        fclose(fp);
        return 0;
    }
    if (!ppm_read_token(fp, tok, sizeof(tok))) { fclose(fp); return 0; }
    uint32_t w = (uint32_t)strtoul(tok, NULL, 10);
    if (!ppm_read_token(fp, tok, sizeof(tok))) { fclose(fp); return 0; }
    uint32_t h = (uint32_t)strtoul(tok, NULL, 10);
    if (!ppm_read_token(fp, tok, sizeof(tok))) { fclose(fp); return 0; }
    uint32_t maxv = (uint32_t)strtoul(tok, NULL, 10);

    if (w == 0 || h == 0 || maxv != 255u) {
        fclose(fp);
        return 0;
    }

    if ((uint64_t)w > (uint64_t)SIZE_MAX / 3u ||
        (uint64_t)h > ((uint64_t)SIZE_MAX / 3u) / (uint64_t)w) {
        fclose(fp);
        return 0;
    }

    size_t nbytes = (size_t)w * (size_t)h * 3u;
    uint8_t *data = (uint8_t *)malloc(nbytes);
    if (!data) {
        fclose(fp);
        return 0;
    }
    if (fread(data, 1, nbytes, fp) != nbytes) {
        free(data);
        fclose(fp);
        return 0;
    }
    fclose(fp);

    out_img->width = w;
    out_img->height = h;
    out_img->channels = 3;
    out_img->bit_depth = 8;
    out_img->data = data;
    out_img->is_float = 0;
    return 1;
}

static int synthesize_div2k_sized_image(rwt_image_t *out_img) {
    const uint32_t w = 2040;
    const uint32_t h = 1356;
    size_t nbytes = (size_t)w * (size_t)h * 3u;
    uint8_t *data = (uint8_t *)malloc(nbytes);
    if (!data) return 0;

    uint32_t rng = 0x12345678u;
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            int noise = (int)(rng & 15u) - 8;
            int r = (int)((x * 255u) / w) + (int)(24.0 * sin((double)y * 0.03)) + noise;
            int g = (int)((y * 255u) / h) + (int)(24.0 * cos((double)x * 0.02)) + noise;
            int b = (int)(((x + y) * 127u) / (w + h)) + (int)(32.0 * sin((double)(x ^ y) * 0.01)) + noise;
            if (r < 0) r = 0; else if (r > 255) r = 255;
            if (g < 0) g = 0; else if (g > 255) g = 255;
            if (b < 0) b = 0; else if (b > 255) b = 255;
            size_t idx = ((size_t)y * w + x) * 3u;
            data[idx + 0] = (uint8_t)r;
            data[idx + 1] = (uint8_t)g;
            data[idx + 2] = (uint8_t)b;
        }
    }

    out_img->width = w;
    out_img->height = h;
    out_img->channels = 3;
    out_img->bit_depth = 8;
    out_img->data = data;
    out_img->is_float = 0;
    return 1;
}

/* === IEEE-754 binary16 -> float32 (for host verification of FP16 CHW output) === */

static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x3FFu);
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* === Embedded Metal Shading Language (MSL) Kernels === */

static NSString *const kRwtMetalShaderSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct TileMeta {
    uint tx;
    uint ty;
    uint tw;
    uint th;
    uint levels;
    uint flags;
    uint wavelet_type;
    uint reserved;
};

struct PassParams {
    uint num_tiles;
    uint channels;
    uint plane_stride;
    uint level;
    uint img_w;
    uint img_h;
};

constant uint kTileFlagPalette = 1u;

static inline int3 ycocg_r_to_rgb(int y, int co, int cg) {
    int t = y - (cg >> 1);
    int g = cg + t;
    int b = t - (co >> 1);
    int r = b + co;
    return int3(clamp(r, 0, 255), clamp(g, 0, 255), clamp(b, 0, 255));
}

/*
 * Vertical 1D Le Gall 5/3 inverse lifting pass for level `params.level`.
 * Threadgroup: (32, 8, 1) -> 32 coalesced columns x up to 256 rows in shared memory (16 KB).
 * Grid:        ((max_w_lv + 31) / 32, num_tiles * channels, 1)
 */
kernel void rwt_idwt53_vert(
    device short *planes [[buffer(0)]],
    device const TileMeta *metas [[buffer(1)]],
    constant PassParams &params [[buffer(2)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    uint tile_idx = tgid.y / params.channels;
    uint ch = tgid.y % params.channels;
    if (tile_idx >= params.num_tiles) return;

    TileMeta m = metas[tile_idx];
    if (params.level >= m.levels || (m.flags & kTileFlagPalette) != 0u) return;

    uint w_lv = m.tw;
    uint h_lv = m.th;
    for (uint k = 0u; k < params.level; k++) {
        w_lv = (w_lv + 1u) >> 1;
        h_lv = (h_lv + 1u) >> 1;
    }
    if (h_lv <= 1u || tgid.x * 32u >= w_lv) return;

    uint tx = tid.x;
    uint ty = tid.y;
    uint x = tgid.x * 32u + tx;
    uint n_low = (h_lv + 1u) >> 1;
    uint n_high = h_lv >> 1;

    device short *plane = planes + ((ulong)tile_idx * (ulong)params.channels + (ulong)ch) * (ulong)params.plane_stride;

    threadgroup short s_col[256][32];

    for (uint r = ty; r < h_lv; r += 8u) {
        if (x < w_lv) {
            s_col[r][tx] = plane[(ulong)r * (ulong)m.tw + (ulong)x];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = ty; r < n_low; r += 8u) {
        if (x < w_lv) {
            int h0 = int(s_col[n_low + (r > 0u ? (r - 1u) : 0u)][tx]);
            int h1 = int(s_col[n_low + (r < n_high ? r : (n_high - 1u))][tx]);
            s_col[r][tx] = short(int(s_col[r][tx]) - ((h0 + h1 + 2) >> 2));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = ty; r < n_high; r += 8u) {
        if (x < w_lv) {
            int l0 = int(s_col[r][tx]);
            int l1 = int(s_col[(r + 1u < n_low) ? (r + 1u) : r][tx]);
            s_col[n_low + r][tx] = short(int(s_col[n_low + r][tx]) + ((l0 + l1) >> 1));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = ty; r < n_low; r += 8u) {
        if (x < w_lv) {
            plane[(ulong)(2u * r) * (ulong)m.tw + (ulong)x] = s_col[r][tx];
        }
    }
    for (uint r = ty; r < n_high; r += 8u) {
        if (x < w_lv) {
            plane[(ulong)(2u * r + 1u) * (ulong)m.tw + (ulong)x] = s_col[n_low + r][tx];
        }
    }
}

/*
 * Horizontal 1D Le Gall 5/3 inverse lifting pass for level `params.level` (lv >= 1).
 * Threadgroup: (128, 1, 1) -> 1 row of up to 256 samples.
 * Grid:        (max_h_lv, num_tiles * channels, 1)
 */
kernel void rwt_idwt53_horiz(
    device short *planes [[buffer(0)]],
    device const TileMeta *metas [[buffer(1)]],
    constant PassParams &params [[buffer(2)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    uint row = tgid.x;
    uint tile_idx = tgid.y / params.channels;
    uint ch = tgid.y % params.channels;
    if (tile_idx >= params.num_tiles) return;

    TileMeta m = metas[tile_idx];
    if (params.level >= m.levels || (m.flags & kTileFlagPalette) != 0u) return;

    uint w_lv = m.tw;
    uint h_lv = m.th;
    for (uint k = 0u; k < params.level; k++) {
        w_lv = (w_lv + 1u) >> 1;
        h_lv = (h_lv + 1u) >> 1;
    }
    if (row >= h_lv || w_lv <= 1u) return;

    device short *prow = planes
        + ((ulong)tile_idx * (ulong)params.channels + (ulong)ch) * (ulong)params.plane_stride
        + (ulong)row * (ulong)m.tw;

    threadgroup short s_row[256];
    threadgroup short s_out[256];

    uint i = tid.x;
    if (i < w_lv) s_row[i] = prow[i];
    if (i + 128u < w_lv) s_row[i + 128u] = prow[i + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_low = (w_lv + 1u) >> 1;
    uint n_high = w_lv >> 1;

    if (i < n_low) {
        int h0 = int(s_row[n_low + (i > 0u ? (i - 1u) : 0u)]);
        int h1 = int(s_row[n_low + (i < n_high ? i : (n_high - 1u))]);
        s_row[i] = short(int(s_row[i]) - ((h0 + h1 + 2) >> 2));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i < n_high) {
        int l0 = int(s_row[i]);
        int l1 = int(s_row[(i + 1u < n_low) ? (i + 1u) : i]);
        s_row[n_low + i] = short(int(s_row[n_low + i]) + ((l0 + l1) >> 1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i < n_low) s_out[2u * i] = s_row[i];
    if (i < n_high) s_out[2u * i + 1u] = s_row[n_low + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i < w_lv) prow[i] = s_out[i];
    if (i + 128u < w_lv) prow[i + 128u] = s_out[i + 128u];
}

/*
 * Level-0 Fused Horizontal 5/3 IDWT (Y, Co, Cg) + Inverse YCoCg-R -> RGBA8Unorm MTLTexture.
 * Threadgroup: (128, 1, 1) -> 1 row of 1 tile.
 * Grid:        (tile_size, num_tiles, 1)
 */
kernel void rwt_idwt53_horiz_ycocg_rgba8(
    device const short *planes [[buffer(0)]],
    device const TileMeta *metas [[buffer(1)]],
    constant PassParams &params [[buffer(2)]],
    texture2d<float, access::write> out_tex [[texture(0)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    uint row = tgid.x;
    uint tile_idx = tgid.y;
    if (tile_idx >= params.num_tiles) return;

    TileMeta m = metas[tile_idx];
    if (row >= m.th) return;

    ulong base_y  = ((ulong)tile_idx * (ulong)params.channels + 0ul) * (ulong)params.plane_stride + (ulong)row * (ulong)m.tw;
    ulong base_co = ((ulong)tile_idx * (ulong)params.channels + 1ul) * (ulong)params.plane_stride + (ulong)row * (ulong)m.tw;
    ulong base_cg = ((ulong)tile_idx * (ulong)params.channels + 2ul) * (ulong)params.plane_stride + (ulong)row * (ulong)m.tw;

    uint i = tid.x;
    uint gy = m.ty + row;

    if ((m.flags & kTileFlagPalette) != 0u) {
        if (i < m.tw) {
            int r = clamp(int(planes[base_y + i]), 0, 255);
            int g = clamp(int(planes[base_co + i]), 0, 255);
            int b = clamp(int(planes[base_cg + i]), 0, 255);
            out_tex.write(float4(float(r) / 255.0f, float(g) / 255.0f, float(b) / 255.0f, 1.0f),
                          uint2(m.tx + i, gy));
        }
        uint i2 = i + 128u;
        if (i2 < m.tw) {
            int r = clamp(int(planes[base_y + i2]), 0, 255);
            int g = clamp(int(planes[base_co + i2]), 0, 255);
            int b = clamp(int(planes[base_cg + i2]), 0, 255);
            out_tex.write(float4(float(r) / 255.0f, float(g) / 255.0f, float(b) / 255.0f, 1.0f),
                          uint2(m.tx + i2, gy));
        }
        return;
    }

    if (m.levels == 0u || m.tw <= 1u) {
        if (i < m.tw) {
            int3 rgb = ycocg_r_to_rgb(int(planes[base_y + i]), int(planes[base_co + i]), int(planes[base_cg + i]));
            out_tex.write(float4(float(rgb.x) / 255.0f, float(rgb.y) / 255.0f, float(rgb.z) / 255.0f, 1.0f),
                          uint2(m.tx + i, gy));
        }
        uint i2 = i + 128u;
        if (i2 < m.tw) {
            int3 rgb = ycocg_r_to_rgb(int(planes[base_y + i2]), int(planes[base_co + i2]), int(planes[base_cg + i2]));
            out_tex.write(float4(float(rgb.x) / 255.0f, float(rgb.y) / 255.0f, float(rgb.z) / 255.0f, 1.0f),
                          uint2(m.tx + i2, gy));
        }
        return;
    }

    threadgroup short s_ch[3][256];

    if (i < m.tw) {
        s_ch[0][i] = planes[base_y + i];
        s_ch[1][i] = planes[base_co + i];
        s_ch[2][i] = planes[base_cg + i];
    }
    uint i2 = i + 128u;
    if (i2 < m.tw) {
        s_ch[0][i2] = planes[base_y + i2];
        s_ch[1][i2] = planes[base_co + i2];
        s_ch[2][i2] = planes[base_cg + i2];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_low = (m.tw + 1u) >> 1;
    uint n_high = m.tw >> 1;

    if (i < n_low) {
        uint hi0 = n_low + (i > 0u ? (i - 1u) : 0u);
        uint hi1 = n_low + (i < n_high ? i : (n_high - 1u));
        for (uint c = 0u; c < 3u; c++) {
            int h0 = int(s_ch[c][hi0]);
            int h1 = int(s_ch[c][hi1]);
            s_ch[c][i] = short(int(s_ch[c][i]) - ((h0 + h1 + 2) >> 2));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i < n_high) {
        uint li1 = (i + 1u < n_low) ? (i + 1u) : i;
        for (uint c = 0u; c < 3u; c++) {
            int l0 = int(s_ch[c][i]);
            int l1 = int(s_ch[c][li1]);
            s_ch[c][n_low + i] = short(int(s_ch[c][n_low + i]) + ((l0 + l1) >> 1));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i < n_low) {
        int3 rgb = ycocg_r_to_rgb(int(s_ch[0][i]), int(s_ch[1][i]), int(s_ch[2][i]));
        out_tex.write(float4(float(rgb.x) / 255.0f, float(rgb.y) / 255.0f, float(rgb.z) / 255.0f, 1.0f),
                      uint2(m.tx + 2u * i, gy));
    }
    if (i < n_high) {
        int3 rgb = ycocg_r_to_rgb(int(s_ch[0][n_low + i]), int(s_ch[1][n_low + i]), int(s_ch[2][n_low + i]));
        out_tex.write(float4(float(rgb.x) / 255.0f, float(rgb.y) / 255.0f, float(rgb.z) / 255.0f, 1.0f),
                      uint2(m.tx + 2u * i + 1u, gy));
    }
}

/*
 * Level-0 Fused Horizontal 5/3 IDWT (Y, Co, Cg) + Inverse YCoCg-R -> Contiguous FP16 [3, H, W] CHW MTLBuffer.
 * Zero-copy MLX / PyTorch MPS training tensor output.
 * Threadgroup: (128, 1, 1), Grid: (tile_size, num_tiles, 1)
 */
kernel void rwt_idwt53_horiz_ycocg_fp16_chw(
    device const short *planes [[buffer(0)]],
    device const TileMeta *metas [[buffer(1)]],
    constant PassParams &params [[buffer(2)]],
    device half *out_chw [[buffer(3)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    uint row = tgid.x;
    uint tile_idx = tgid.y;
    if (tile_idx >= params.num_tiles) return;

    TileMeta m = metas[tile_idx];
    if (row >= m.th) return;

    ulong base_y  = ((ulong)tile_idx * (ulong)params.channels + 0ul) * (ulong)params.plane_stride + (ulong)row * (ulong)m.tw;
    ulong base_co = ((ulong)tile_idx * (ulong)params.channels + 1ul) * (ulong)params.plane_stride + (ulong)row * (ulong)m.tw;
    ulong base_cg = ((ulong)tile_idx * (ulong)params.channels + 2ul) * (ulong)params.plane_stride + (ulong)row * (ulong)m.tw;

    uint i = tid.x;
    uint gy = m.ty + row;
    ulong hw = (ulong)params.img_w * (ulong)params.img_h;
    ulong row_pix = (ulong)gy * (ulong)params.img_w + (ulong)m.tx;

    if ((m.flags & kTileFlagPalette) != 0u) {
        if (i < m.tw) {
            int r = clamp(int(planes[base_y + i]), 0, 255);
            int g = clamp(int(planes[base_co + i]), 0, 255);
            int b = clamp(int(planes[base_cg + i]), 0, 255);
            ulong p = row_pix + (ulong)i;
            out_chw[p] = half(float(r) / 255.0f);
            out_chw[hw + p] = half(float(g) / 255.0f);
            out_chw[ulong(2) * hw + p] = half(float(b) / 255.0f);
        }
        uint i2 = i + 128u;
        if (i2 < m.tw) {
            int r = clamp(int(planes[base_y + i2]), 0, 255);
            int g = clamp(int(planes[base_co + i2]), 0, 255);
            int b = clamp(int(planes[base_cg + i2]), 0, 255);
            ulong p = row_pix + (ulong)i2;
            out_chw[p] = half(float(r) / 255.0f);
            out_chw[hw + p] = half(float(g) / 255.0f);
            out_chw[ulong(2) * hw + p] = half(float(b) / 255.0f);
        }
        return;
    }

    if (m.levels == 0u || m.tw <= 1u) {
        if (i < m.tw) {
            int3 rgb = ycocg_r_to_rgb(int(planes[base_y + i]), int(planes[base_co + i]), int(planes[base_cg + i]));
            ulong p = row_pix + (ulong)i;
            out_chw[p] = half(float(rgb.x) / 255.0f);
            out_chw[hw + p] = half(float(rgb.y) / 255.0f);
            out_chw[ulong(2) * hw + p] = half(float(rgb.z) / 255.0f);
        }
        uint i2 = i + 128u;
        if (i2 < m.tw) {
            int3 rgb = ycocg_r_to_rgb(int(planes[base_y + i2]), int(planes[base_co + i2]), int(planes[base_cg + i2]));
            ulong p = row_pix + (ulong)i2;
            out_chw[p] = half(float(rgb.x) / 255.0f);
            out_chw[hw + p] = half(float(rgb.y) / 255.0f);
            out_chw[ulong(2) * hw + p] = half(float(rgb.z) / 255.0f);
        }
        return;
    }

    threadgroup short s_ch[3][256];

    if (i < m.tw) {
        s_ch[0][i] = planes[base_y + i];
        s_ch[1][i] = planes[base_co + i];
        s_ch[2][i] = planes[base_cg + i];
    }
    uint i2 = i + 128u;
    if (i2 < m.tw) {
        s_ch[0][i2] = planes[base_y + i2];
        s_ch[1][i2] = planes[base_co + i2];
        s_ch[2][i2] = planes[base_cg + i2];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_low = (m.tw + 1u) >> 1;
    uint n_high = m.tw >> 1;

    if (i < n_low) {
        uint hi0 = n_low + (i > 0u ? (i - 1u) : 0u);
        uint hi1 = n_low + (i < n_high ? i : (n_high - 1u));
        for (uint c = 0u; c < 3u; c++) {
            int h0 = int(s_ch[c][hi0]);
            int h1 = int(s_ch[c][hi1]);
            s_ch[c][i] = short(int(s_ch[c][i]) - ((h0 + h1 + 2) >> 2));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i < n_high) {
        uint li1 = (i + 1u < n_low) ? (i + 1u) : i;
        for (uint c = 0u; c < 3u; c++) {
            int l0 = int(s_ch[c][i]);
            int l1 = int(s_ch[c][li1]);
            s_ch[c][n_low + i] = short(int(s_ch[c][n_low + i]) + ((l0 + l1) >> 1));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i < n_low) {
        int3 rgb = ycocg_r_to_rgb(int(s_ch[0][i]), int(s_ch[1][i]), int(s_ch[2][i]));
        ulong p = row_pix + (ulong)(2u * i);
        out_chw[p] = half(float(rgb.x) / 255.0f);
        out_chw[hw + p] = half(float(rgb.y) / 255.0f);
        out_chw[ulong(2) * hw + p] = half(float(rgb.z) / 255.0f);
    }
    if (i < n_high) {
        int3 rgb = ycocg_r_to_rgb(int(s_ch[0][n_low + i]), int(s_ch[1][n_low + i]), int(s_ch[2][n_low + i]));
        ulong p = row_pix + (ulong)(2u * i + 1u);
        out_chw[p] = half(float(rgb.x) / 255.0f);
        out_chw[hw + p] = half(float(rgb.y) / 255.0f);
        out_chw[ulong(2) * hw + p] = half(float(rgb.z) / 255.0f);
    }
}
)MSL";

static BOOL encode_stage2_idwt(
    id<MTLCommandBuffer> cmdBuf,
    id<MTLComputePipelineState> psoVert,
    id<MTLComputePipelineState> psoHoriz,
    id<MTLComputePipelineState> psoL0,
    id<MTLBuffer> planesBuf,
    id<MTLBuffer> metaBuf,
    id<MTLTexture> outTex,
    id<MTLBuffer> outChwBuf,
    uint32_t num_tiles,
    uint32_t channels,
    uint32_t tile_size,
    uint32_t levels,
    uint32_t plane_stride,
    uint32_t img_w,
    uint32_t img_h)
{
    if (cmdBuf == nil || tile_size == 0 || tile_size > 256 || channels != 3) {
        return NO;
    }
    id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
    if (enc == nil) {
        fprintf(stderr, "ERROR: Failed to create MTLComputeCommandEncoder\n");
        return NO;
    }
    for (int lv = (int)levels - 1; lv >= 0; lv--) {
        uint32_t max_w_lv = tile_size;
        uint32_t max_h_lv = tile_size;
        for (int k = 0; k < lv; k++) {
            max_w_lv = (max_w_lv + 1u) >> 1;
            max_h_lv = (max_h_lv + 1u) >> 1;
        }

        rwt_metal_pass_params_t params = {
            num_tiles, channels, plane_stride, (uint32_t)lv, img_w, img_h
        };

        /* Vertical 5/3 IDWT */
        [enc setComputePipelineState:psoVert];
        [enc setBuffer:planesBuf offset:0 atIndex:0];
        [enc setBuffer:metaBuf offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
        MTLSize tgVert = MTLSizeMake(32, 8, 1);
        MTLSize gridVert = MTLSizeMake((max_w_lv + 31u) / 32u, num_tiles * channels, 1);
        [enc dispatchThreadgroups:gridVert threadsPerThreadgroup:tgVert];

        if (lv > 0) {
            /* Horizontal 5/3 IDWT */
            [enc setComputePipelineState:psoHoriz];
            [enc setBuffer:planesBuf offset:0 atIndex:0];
            [enc setBuffer:metaBuf offset:0 atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];
            MTLSize tgHoriz = MTLSizeMake(128, 1, 1);
            MTLSize gridHoriz = MTLSizeMake(max_h_lv, num_tiles * channels, 1);
            [enc dispatchThreadgroups:gridHoriz threadsPerThreadgroup:tgHoriz];
        }
    }

    /* Always dispatch Level-0 Fused Horizontal 5/3 IDWT + Inverse YCoCg-R
       (covers levels == 0, palette tiles, tw <= 1, and normal lv == 0). */
    rwt_metal_pass_params_t l0_params = {
        num_tiles, channels, plane_stride, 0u, img_w, img_h
    };
    [enc setComputePipelineState:psoL0];
    [enc setBuffer:planesBuf offset:0 atIndex:0];
    [enc setBuffer:metaBuf offset:0 atIndex:1];
    [enc setBytes:&l0_params length:sizeof(l0_params) atIndex:2];
    if (outTex != nil) {
        [enc setTexture:outTex atIndex:0];
    } else {
        [enc setBuffer:outChwBuf offset:0 atIndex:3];
    }
    MTLSize tgL0 = MTLSizeMake(128, 1, 1);
    MTLSize gridL0 = MTLSizeMake(tile_size, num_tiles, 1);
    [enc dispatchThreadgroups:gridL0 threadsPerThreadgroup:tgL0];

    [enc endEncoding];
    return YES;
}

static BOOL commit_and_check_cmd(id<MTLCommandBuffer> cmdBuf, const char *label) {
    if (cmdBuf == nil) {
        fprintf(stderr, "ERROR: Failed to allocate MTLCommandBuffer (%s)\n", label);
        return NO;
    }
    [cmdBuf commit];
    [cmdBuf waitUntilCompleted];
    if ([cmdBuf status] == MTLCommandBufferStatusError) {
        NSError *err = [cmdBuf error];
        fprintf(stderr, "ERROR: Metal command buffer failed (%s): %s\n",
                label, err ? [[err localizedDescription] UTF8String] : "unknown error");
        return NO;
    }
    return YES;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *ppm_path = NULL;
        int iters = 30;
        int warmup = 5;

        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
                iters = atoi(argv[++i]);
                if (iters < 1) iters = 1;
            } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
                warmup = atoi(argv[++i]);
                if (warmup < 0) warmup = 0;
            } else if (argv[i][0] != '-') {
                ppm_path = argv[i];
            }
        }

        rwt_image_t src_img;
        memset(&src_img, 0, sizeof(src_img));
        int loaded_real = 0;

        if (ppm_path != NULL) {
            loaded_real = load_ppm_p6(ppm_path, &src_img);
            if (!loaded_real) {
                fprintf(stderr, "ERROR: Failed to load P6 PPM from '%s'\n", ppm_path);
                return 1;
            }
        } else {
            const char *candidates[] = {
                "DIV2K_0801.ppm",
                "/tmp/DIV2K_0801.ppm",
                "../../DIV2K_0801.ppm",
                "../bench/DIV2K_0801.ppm"
            };
            for (size_t c = 0; c < sizeof(candidates) / sizeof(candidates[0]); c++) {
                if (load_ppm_p6(candidates[c], &src_img)) {
                    ppm_path = candidates[c];
                    loaded_real = 1;
                    break;
                }
            }
            if (!loaded_real) {
                if (!synthesize_div2k_sized_image(&src_img)) {
                    fprintf(stderr, "ERROR: OOM synthesizing fallback image\n");
                    return 1;
                }
                ppm_path = "<synthetic 2040x1356 RGB>";
            }
        }

        uint32_t img_w = src_img.width;
        uint32_t img_h = src_img.height;
        double megapixels = ((double)img_w * (double)img_h) / 1e6;

        /* Step 1: Encode real .rwt buffer (lossless 5/3, q=100, tile=256, levels=3) */
        rwt_encode_opts_t eopts = rwt_default_encode_opts();
        eopts.quality = 100;
        eopts.tile_size = 256;
        eopts.wavelet_type = RWT_WAVELET_53;
        eopts.wavelet_levels = 3;
        eopts.threads = 0;

        uint8_t *rwt_buf = NULL;
        size_t rwt_size = 0;
        rwt_status_t st = rwt_encode(&src_img, &eopts, &rwt_buf, &rwt_size);
        if (st != RWT_OK) {
            fprintf(stderr, "ERROR: rwt_encode failed (%d)\n", (int)st);
            rwt_image_free(&src_img);
            return 1;
        }

        rwt_info_t info;
        st = rwt_probe(rwt_buf, rwt_size, &info);
        if (st != RWT_OK) {
            fprintf(stderr, "ERROR: rwt_probe failed (%d)\n", (int)st);
            free(rwt_buf);
            rwt_image_free(&src_img);
            return 1;
        }

        if (!(info.tile_size <= 256 && info.channels == 3 &&
              info.wavelet_type == RWT_WAVELET_53 && info.bit_depth == 8 &&
              !(info.flags & RWT_FLAG_FLOAT))) {
            fprintf(stderr,
                    "ERROR: Unsupported bitstream for Metal hybrid 5/3 RGB8 path "
                    "(tile_size=%u, channels=%u, wavelet=%u, bit_depth=%u, flags=0x%x)\n",
                    info.tile_size, info.channels, info.wavelet_type, info.bit_depth, info.flags);
            free(rwt_buf);
            rwt_image_free(&src_img);
            return 1;
        }

        uint32_t tiles_x = (info.width + info.tile_size - 1u) / info.tile_size;
        uint32_t tiles_y = (info.height + info.tile_size - 1u) / info.tile_size;
        uint32_t num_tiles = tiles_x * tiles_y;
        uint32_t plane_stride = (uint32_t)info.tile_size * (uint32_t)info.tile_size;
        size_t total_plane_elems = (size_t)num_tiles * (size_t)info.channels * (size_t)plane_stride;
        size_t total_plane_bytes = total_plane_elems * sizeof(int16_t);
        size_t total_meta_bytes = (size_t)num_tiles * sizeof(rwt_tile_subband_meta_t);

        printf("=== Ranset .rwt -> Apple Metal Hybrid Decoder Benchmark ===\n");
        printf("Input:       %s (%ux%u RGB, %.2f MP)\n", ppm_path, img_w, img_h, megapixels);
        printf("Bitstream:   %.2f MB (%.2f bpp, lossless 5/3, tile=%u, levels=%u, %ux%u = %u tiles)\n",
               (double)rwt_size / (1024.0 * 1024.0),
               ((double)rwt_size * 8.0) / ((double)img_w * (double)img_h),
               info.tile_size, info.wavelet_levels, tiles_x, tiles_y, num_tiles);
        printf("Edge tiles:  right tw=%u, bottom th=%u\n",
               img_w - (tiles_x - 1u) * info.tile_size,
               img_h - (tiles_y - 1u) * info.tile_size);
        printf("Iterations:  %d warmup + %d measured\n\n", warmup, iters);

        /* Step 2: CPU Full MT Decode Baseline & Reference Output */
        rwt_decode_opts_t dopts = rwt_default_decode_opts();
        dopts.threads = 0;

        rwt_image_t cpu_ref;
        memset(&cpu_ref, 0, sizeof(cpu_ref));
        st = rwt_decode(rwt_buf, rwt_size, &dopts, &cpu_ref);
        if (st != RWT_OK) {
            fprintf(stderr, "ERROR: rwt_decode baseline failed (%d)\n", (int)st);
            free(rwt_buf);
            rwt_image_free(&src_img);
            return 1;
        }
        if (memcmp(cpu_ref.data, src_img.data, (size_t)img_w * (size_t)img_h * 3u) != 0) {
            fprintf(stderr, "ERROR: CPU lossless roundtrip mismatch!\n");
            rwt_image_free(&cpu_ref);
            free(rwt_buf);
            rwt_image_free(&src_img);
            return 1;
        }

        double *t_cpu = (double *)malloc((size_t)iters * sizeof(double));
        double *t_s1 = (double *)malloc((size_t)iters * sizeof(double));
        double *t_s2_wall = (double *)malloc((size_t)iters * sizeof(double));
        double *t_s2_gpu = (double *)malloc((size_t)iters * sizeof(double));
        double *t_chw_wall = (double *)malloc((size_t)iters * sizeof(double));
        double *t_chw_gpu = (double *)malloc((size_t)iters * sizeof(double));
        if (!t_cpu || !t_s1 || !t_s2_wall || !t_s2_gpu || !t_chw_wall || !t_chw_gpu) {
            fprintf(stderr, "ERROR: OOM allocating timing arrays\n");
            return 1;
        }

        for (int i = 0; i < warmup; i++) {
            rwt_image_t tmp;
            if (rwt_decode(rwt_buf, rwt_size, &dopts, &tmp) != RWT_OK) return 1;
            rwt_image_free(&tmp);
        }
        for (int i = 0; i < iters; i++) {
            rwt_image_t tmp;
            double t0 = now_ms();
            if (rwt_decode(rwt_buf, rwt_size, &dopts, &tmp) != RWT_OK) return 1;
            double t1 = now_ms();
            t_cpu[i] = t1 - t0;
            rwt_image_free(&tmp);
        }

        double cpu_med = median_of(t_cpu, iters);
        double cpu_mean = mean_of(t_cpu, iters);

        /* Step 3: Initialize Metal Device */
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            /* Sandbox fallback: still verify Stage 1 CPU MT subband decode works */
            int16_t *host_planes = (int16_t *)malloc(total_plane_bytes);
            rwt_tile_subband_meta_t *host_meta = (rwt_tile_subband_meta_t *)malloc(total_meta_bytes);
            if (!host_planes || !host_meta) {
                fprintf(stderr, "ERROR: OOM allocating host fallback buffers\n");
                free(host_planes);
                free(host_meta);
                free(t_cpu); free(t_s1); free(t_s2_wall); free(t_s2_gpu); free(t_chw_wall); free(t_chw_gpu);
                rwt_image_free(&cpu_ref);
                free(rwt_buf);
                rwt_image_free(&src_img);
                return 1;
            }
            for (int i = 0; i < warmup; i++) {
                st = rwt_decode_tiles_to_subbands(
                    rwt_buf, rwt_size, &dopts,
                    host_planes, total_plane_elems, plane_stride,
                    host_meta, num_tiles, NULL);
                if (st != RWT_OK) return 1;
            }
            for (int i = 0; i < iters; i++) {
                double t0 = now_ms();
                st = rwt_decode_tiles_to_subbands(
                    rwt_buf, rwt_size, &dopts,
                    host_planes, total_plane_elems, plane_stride,
                    host_meta, num_tiles, NULL);
                double t1 = now_ms();
                if (st != RWT_OK) return 1;
                t_s1[i] = t1 - t0;
            }
            double s1_med = median_of(t_s1, iters);
            printf("CPU Full MT Decode (rwt_decode):  median %.3f ms (mean %.3f ms, %.1f MP/s)\n",
                   cpu_med, cpu_mean, megapixels / (cpu_med * 1e-3));
            printf("Hybrid Stage 1 (CPU subbands):    median %.3f ms (%.1f MP/s)\n",
                   s1_med, megapixels / (s1_med * 1e-3));
            printf("Metal GPU:                        unavailable in this environment (MTLCreateSystemDefaultDevice() == nil)\n");
            free(host_planes);
            free(host_meta);
            free(t_cpu); free(t_s1); free(t_s2_wall); free(t_s2_gpu); free(t_chw_wall); free(t_chw_gpu);
            rwt_image_free(&cpu_ref);
            free(rwt_buf);
            rwt_image_free(&src_img);
            return 0;
        }

        printf("Metal Device: %s (unifiedMemory=%s)\n\n",
               [[device name] UTF8String],
               [device hasUnifiedMemory] ? "YES" : "NO");

        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kRwtMetalShaderSource options:nil error:&error];
        if (!library) {
            fprintf(stderr, "ERROR: Metal shader compilation failed: %s\n",
                    [[error localizedDescription] UTF8String]);
            return 1;
        }

        id<MTLFunction> fnVert = [library newFunctionWithName:@"rwt_idwt53_vert"];
        id<MTLFunction> fnHoriz = [library newFunctionWithName:@"rwt_idwt53_horiz"];
        id<MTLFunction> fnL0Rgba = [library newFunctionWithName:@"rwt_idwt53_horiz_ycocg_rgba8"];
        id<MTLFunction> fnL0Chw = [library newFunctionWithName:@"rwt_idwt53_horiz_ycocg_fp16_chw"];
        if (!fnVert || !fnHoriz || !fnL0Rgba || !fnL0Chw) {
            fprintf(stderr, "ERROR: Failed to locate Metal kernel functions\n");
            return 1;
        }

        id<MTLComputePipelineState> psoVert = [device newComputePipelineStateWithFunction:fnVert error:&error];
        id<MTLComputePipelineState> psoHoriz = [device newComputePipelineStateWithFunction:fnHoriz error:&error];
        id<MTLComputePipelineState> psoL0Rgba = [device newComputePipelineStateWithFunction:fnL0Rgba error:&error];
        id<MTLComputePipelineState> psoL0Chw = [device newComputePipelineStateWithFunction:fnL0Chw error:&error];
        if (!psoVert || !psoHoriz || !psoL0Rgba || !psoL0Chw) {
            fprintf(stderr, "ERROR: Pipeline state creation failed: %s\n",
                    [[error localizedDescription] UTF8String]);
            return 1;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            fprintf(stderr, "ERROR: Failed to create MTLCommandQueue\n");
            return 1;
        }

        /* Shared UMA Buffers */
        id<MTLBuffer> planesBuf = [device newBufferWithLength:total_plane_bytes
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> metaBuf = [device newBufferWithLength:total_meta_bytes
                                                    options:MTLResourceStorageModeShared];
        size_t chw_elems = (size_t)3u * (size_t)img_w * (size_t)img_h;
        id<MTLBuffer> chwBuf = [device newBufferWithLength:chw_elems * sizeof(uint16_t)
                                                   options:MTLResourceStorageModeShared];

        MTLTextureDescriptor *texDesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:img_w
                                                              height:img_h
                                                           mipmapped:NO];
        if (texDesc == nil) {
            fprintf(stderr, "ERROR: Failed to create MTLTextureDescriptor\n");
            return 1;
        }
        texDesc.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
        texDesc.storageMode = MTLStorageModeShared;
        id<MTLTexture> outTex = [device newTextureWithDescriptor:texDesc];

        if (planesBuf == nil || metaBuf == nil || chwBuf == nil || outTex == nil) {
            fprintf(stderr, "ERROR: Failed to allocate Metal UMA buffers/texture\n");
            return 1;
        }

        int16_t *uma_planes = (int16_t *)[planesBuf contents];
        rwt_tile_subband_meta_t *uma_meta = (rwt_tile_subband_meta_t *)[metaBuf contents];
        if (!uma_planes || !uma_meta) {
            fprintf(stderr, "ERROR: Metal buffer contents pointer is NULL\n");
            return 1;
        }

        /* Step 4: Bit-Exact Verification — Mode 1 (RGBA8 MTLTexture) */
        st = rwt_decode_tiles_to_subbands(
            rwt_buf, rwt_size, &dopts,
            uma_planes, total_plane_elems, plane_stride,
            uma_meta, num_tiles, NULL);
        if (st != RWT_OK) {
            fprintf(stderr, "ERROR: rwt_decode_tiles_to_subbands failed (%d)\n", (int)st);
            return 1;
        }

        id<MTLCommandBuffer> verifyCmd = [queue commandBuffer];
        if (!encode_stage2_idwt(
                verifyCmd, psoVert, psoHoriz, psoL0Rgba,
                planesBuf, metaBuf, outTex, nil,
                num_tiles, info.channels, info.tile_size, info.wavelet_levels,
                plane_stride, img_w, img_h) ||
            !commit_and_check_cmd(verifyCmd, "verify_rgba8")) {
            return 1;
        }

        uint8_t *rgba_readback = (uint8_t *)malloc((size_t)img_w * (size_t)img_h * 4u);
        if (!rgba_readback) {
            fprintf(stderr, "ERROR: OOM allocating RGBA readback buffer\n");
            return 1;
        }
        [outTex getBytes:rgba_readback
             bytesPerRow:(NSUInteger)img_w * 4u
              fromRegion:MTLRegionMake2D(0, 0, img_w, img_h)
             mipmapLevel:0];

        size_t rgba_mismatches = 0;
        for (uint32_t y = 0; y < img_h; y++) {
            for (uint32_t x = 0; x < img_w; x++) {
                size_t p3 = ((size_t)y * img_w + x) * 3u;
                size_t p4 = ((size_t)y * img_w + x) * 4u;
                if (rgba_readback[p4 + 0] != cpu_ref.data[p3 + 0] ||
                    rgba_readback[p4 + 1] != cpu_ref.data[p3 + 1] ||
                    rgba_readback[p4 + 2] != cpu_ref.data[p3 + 2] ||
                    rgba_readback[p4 + 3] != 255u) {
                    if (rgba_mismatches < 5) {
                        fprintf(stderr, "RGBA mismatch at (%u,%u): gpu=(%u,%u,%u,%u) cpu=(%u,%u,%u,255)\n",
                                x, y,
                                rgba_readback[p4 + 0], rgba_readback[p4 + 1],
                                rgba_readback[p4 + 2], rgba_readback[p4 + 3],
                                cpu_ref.data[p3 + 0], cpu_ref.data[p3 + 1], cpu_ref.data[p3 + 2]);
                    }
                    rgba_mismatches++;
                }
            }
        }
        free(rgba_readback);

        /* Step 5: Bit-Exact Verification — Mode 2 (FP16 CHW MTLBuffer) */
        st = rwt_decode_tiles_to_subbands(
            rwt_buf, rwt_size, &dopts,
            uma_planes, total_plane_elems, plane_stride,
            uma_meta, num_tiles, NULL);
        if (st != RWT_OK) return 1;

        id<MTLCommandBuffer> verifyChwCmd = [queue commandBuffer];
        if (!encode_stage2_idwt(
                verifyChwCmd, psoVert, psoHoriz, psoL0Chw,
                planesBuf, metaBuf, nil, chwBuf,
                num_tiles, info.channels, info.tile_size, info.wavelet_levels,
                plane_stride, img_w, img_h) ||
            !commit_and_check_cmd(verifyChwCmd, "verify_fp16_chw")) {
            return 1;
        }

        const uint16_t *chw_ptr = (const uint16_t *)[chwBuf contents];
        if (!chw_ptr) {
            fprintf(stderr, "ERROR: FP16 CHW buffer contents pointer is NULL\n");
            return 1;
        }
        size_t hw = (size_t)img_w * (size_t)img_h;
        size_t chw_mismatches = 0;
        for (uint32_t y = 0; y < img_h; y++) {
            for (uint32_t x = 0; x < img_w; x++) {
                size_t pix = (size_t)y * img_w + x;
                size_t p3 = pix * 3u;
                for (uint32_t c = 0; c < 3u; c++) {
                    float v = half_to_float(chw_ptr[(size_t)c * hw + pix]);
                    int reconstructed = (int)lrintf(v * 255.0f);
                    if (reconstructed != (int)cpu_ref.data[p3 + c]) {
                        if (chw_mismatches < 5) {
                            fprintf(stderr, "FP16 CHW mismatch at (%u,%u) ch=%u: gpu=%d (%.6f) cpu=%u\n",
                                    x, y, c, reconstructed, v, cpu_ref.data[p3 + c]);
                        }
                        chw_mismatches++;
                    }
                }
            }
        }

        printf("Verification:\n");
        printf("  RGBA8 MTLTexture vs CPU rwt_decode(): %zu mismatches (%ux%u = %zu pixels) [%s]\n",
               rgba_mismatches, img_w, img_h, hw, rgba_mismatches == 0 ? "PASS" : "FAIL");
        printf("  FP16 CHW MTLBuffer vs CPU rwt_decode(): %zu mismatches (%zu elements) [%s]\n\n",
               chw_mismatches, chw_elems, chw_mismatches == 0 ? "PASS" : "FAIL");

        if (rgba_mismatches != 0 || chw_mismatches != 0) {
            return 1;
        }

        /* Step 6: Benchmark Hybrid Stage 1 + Stage 2 (RGBA8 MTLTexture) */
        for (int i = 0; i < warmup; i++) {
            st = rwt_decode_tiles_to_subbands(
                rwt_buf, rwt_size, &dopts,
                uma_planes, total_plane_elems, plane_stride,
                uma_meta, num_tiles, NULL);
            if (st != RWT_OK) return 1;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!encode_stage2_idwt(
                    cb, psoVert, psoHoriz, psoL0Rgba,
                    planesBuf, metaBuf, outTex, nil,
                    num_tiles, info.channels, info.tile_size, info.wavelet_levels,
                    plane_stride, img_w, img_h) ||
                !commit_and_check_cmd(cb, "warmup_rgba8")) {
                return 1;
            }
        }

        for (int i = 0; i < iters; i++) {
            double t0 = now_ms();
            st = rwt_decode_tiles_to_subbands(
                rwt_buf, rwt_size, &dopts,
                uma_planes, total_plane_elems, plane_stride,
                uma_meta, num_tiles, NULL);
            double t1 = now_ms();
            if (st != RWT_OK) return 1;

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!encode_stage2_idwt(
                    cb, psoVert, psoHoriz, psoL0Rgba,
                    planesBuf, metaBuf, outTex, nil,
                    num_tiles, info.channels, info.tile_size, info.wavelet_levels,
                    plane_stride, img_w, img_h) ||
                !commit_and_check_cmd(cb, "bench_rgba8")) {
                return 1;
            }
            double t2 = now_ms();

            t_s1[i] = t1 - t0;
            t_s2_wall[i] = t2 - t1;
            t_s2_gpu[i] = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        }

        /* Step 7: Benchmark Hybrid Stage 2 (FP16 [3, H, W] CHW Tensor Kernel) */
        for (int i = 0; i < warmup; i++) {
            st = rwt_decode_tiles_to_subbands(
                rwt_buf, rwt_size, &dopts,
                uma_planes, total_plane_elems, plane_stride,
                uma_meta, num_tiles, NULL);
            if (st != RWT_OK) return 1;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!encode_stage2_idwt(
                    cb, psoVert, psoHoriz, psoL0Chw,
                    planesBuf, metaBuf, nil, chwBuf,
                    num_tiles, info.channels, info.tile_size, info.wavelet_levels,
                    plane_stride, img_w, img_h) ||
                !commit_and_check_cmd(cb, "warmup_fp16_chw")) {
                return 1;
            }
        }

        for (int i = 0; i < iters; i++) {
            st = rwt_decode_tiles_to_subbands(
                rwt_buf, rwt_size, &dopts,
                uma_planes, total_plane_elems, plane_stride,
                uma_meta, num_tiles, NULL);
            if (st != RWT_OK) return 1;

            double t1 = now_ms();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!encode_stage2_idwt(
                    cb, psoVert, psoHoriz, psoL0Chw,
                    planesBuf, metaBuf, nil, chwBuf,
                    num_tiles, info.channels, info.tile_size, info.wavelet_levels,
                    plane_stride, img_w, img_h) ||
                !commit_and_check_cmd(cb, "bench_fp16_chw")) {
                return 1;
            }
            double t2 = now_ms();

            t_chw_wall[i] = t2 - t1;
            t_chw_gpu[i] = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        }

        double s1_med = median_of(t_s1, iters);
        double s2_wall_med = median_of(t_s2_wall, iters);
        double s2_gpu_med = median_of(t_s2_gpu, iters);
        double chw_wall_med = median_of(t_chw_wall, iters);
        double chw_gpu_med = median_of(t_chw_gpu, iters);

        double hybrid_total = s1_med + s2_wall_med;
        double pipelined_ms = (s1_med > s2_wall_med) ? s1_med : s2_wall_med;
        double chw_total = s1_med + chw_wall_med;
        double chw_pipelined = (s1_med > chw_wall_med) ? s1_med : chw_wall_med;

        printf("Results (median over %d runs):\n", iters);
        printf("  CPU Full MT Decode (rwt_decode):      %6.3f ms  (%7.1f MP/s, %6.1f FPS)  [mean %.3f ms]\n",
               cpu_med, megapixels / (cpu_med * 1e-3), 1000.0 / cpu_med, cpu_mean);
        printf("  Hybrid Stage 1 (CPU MT -> UMA):       %6.3f ms  (%7.1f MP/s)\n",
               s1_med, megapixels / (s1_med * 1e-3));
        printf("  Hybrid Stage 2 (Metal -> RGBA8 Tex):  %6.3f ms  (GPU-only: %.3f ms, %7.1f MP/s)\n",
               s2_wall_med, s2_gpu_med, megapixels / (s2_wall_med * 1e-3));
        printf("  Hybrid Total (Stage 1 + Stage 2):     %6.3f ms  (%7.1f MP/s, %6.1f FPS, %.2fx vs CPU)\n",
               hybrid_total, megapixels / (hybrid_total * 1e-3), 1000.0 / hybrid_total, cpu_med / hybrid_total);
        printf("  Hybrid Pipelined (theoretical max(S1, S2)): %6.3f ms  (%7.1f MP/s, %6.1f FPS, %.2fx vs CPU)\n",
               pipelined_ms, megapixels / (pipelined_ms * 1e-3), 1000.0 / pipelined_ms, cpu_med / pipelined_ms);
        printf("  Hybrid FP16 CHW Stage 2 (Metal):      %6.3f ms  (GPU-only: %.3f ms, %7.1f MP/s)\n",
               chw_wall_med, chw_gpu_med, megapixels / (chw_wall_med * 1e-3));
        printf("  Hybrid FP16 CHW Total / Pipelined:    %6.3f ms / %6.3f ms (%.2fx / %.2fx vs CPU)\n",
               chw_total, chw_pipelined, cpu_med / chw_total, cpu_med / chw_pipelined);

        free(t_cpu);
        free(t_s1);
        free(t_s2_wall);
        free(t_s2_gpu);
        free(t_chw_wall);
        free(t_chw_gpu);
        rwt_image_free(&cpu_ref);
        free(rwt_buf);
        rwt_image_free(&src_img);
        return 0;
    }
}
