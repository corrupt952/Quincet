/* SPDX-License-Identifier: Apache-2.0 OR MIT */

#define _POSIX_C_SOURCE 200809L
#ifndef QUINCET_CLI_DISPATCH
#define QUINCET_IMPLEMENTATION
#endif
#include "quincet_dispatch.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double cli_now_sec(void) {
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
static double cli_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    if (sz > 0 && fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp); return NULL;
    }
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

static int write_entire_file(const char *path, const uint8_t *data, size_t len) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    if (len > 0 && fwrite(data, 1, len, fp) != len) { fclose(fp); return -1; }
    fclose(fp);
    return 0;
}

static int pnm_next_token(FILE *fp, char *buf, size_t cap) {
    int c;
    for (;;) {
        c = fgetc(fp);
        if (c == EOF) return -1;
        if (c == '#') {
            while ((c = fgetc(fp)) != EOF && c != '\n') {}
            continue;
        }
        if (!isspace(c)) break;
    }
    size_t n = 0;
    while (c != EOF && !isspace(c) && c != '#') {
        if (n + 1 < cap) buf[n++] = (char)c;
        c = fgetc(fp);
    }
    if (c == '#') {
        while ((c = fgetc(fp)) != EOF && c != '\n') {}
    }
    buf[n] = '\0';
    return (n > 0) ? 0 : -1;
}

static uint8_t *load_netpbm(const char *path, int *out_w, int *out_h, int *out_ch, int *out_bd) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    char magic[16];
    if (pnm_next_token(fp, magic, sizeof(magic)) != 0) { fclose(fp); return NULL; }

    int w = 0, h = 0, ch = 0, maxval = 0;
    if (strcmp(magic, "P5") == 0 || strcmp(magic, "P6") == 0) {
        char tok[64];
        if (pnm_next_token(fp, tok, sizeof(tok)) != 0) { fclose(fp); return NULL; }
        w = atoi(tok);
        if (pnm_next_token(fp, tok, sizeof(tok)) != 0) { fclose(fp); return NULL; }
        h = atoi(tok);
        if (pnm_next_token(fp, tok, sizeof(tok)) != 0) { fclose(fp); return NULL; }
        maxval = atoi(tok);
        ch = (magic[1] == '5') ? 1 : 3;
    } else if (strcmp(magic, "P7") == 0) {
        char line[256];
        while (fgets(line, sizeof(line), fp)) {
            if (line[0] == '#') continue;
            if (strncmp(line, "ENDHDR", 6) == 0) break;
            if (strncmp(line, "WIDTH ", 6) == 0) w = atoi(line + 6);
            else if (strncmp(line, "HEIGHT ", 7) == 0) h = atoi(line + 7);
            else if (strncmp(line, "DEPTH ", 6) == 0) ch = atoi(line + 6);
            else if (strncmp(line, "MAXVAL ", 7) == 0) maxval = atoi(line + 7);
        }
    } else {
        fclose(fp);
        return NULL;
    }

    int bd = (maxval > 255) ? 16 : 8;
    if (w <= 0 || h <= 0 || w > 65535 || h > 65535 ||
        !((ch == 1 && (bd == 8 || bd == 16)) || ((ch == 3 || ch == 4) && bd == 8))) {
        fclose(fp);
        return NULL;
    }

    size_t nbytes = (size_t)w * (size_t)h * (size_t)ch * (size_t)(bd / 8);
    uint8_t *buf = (uint8_t *)malloc(nbytes);
    if (!buf) { fclose(fp); return NULL; }
    if (fread(buf, 1, nbytes, fp) != nbytes) {
        free(buf); fclose(fp); return NULL;
    }
    fclose(fp);

    /* Netpbm stores 16-bit samples most significant byte first. */
    if (bd == 16) {
        size_t n = (size_t)w * (size_t)h * (size_t)ch;
        uint16_t *u16 = (uint16_t *)buf;
        for (size_t i = 0; i < n; i++) {
            uint8_t hi = buf[i * 2], lo = buf[i * 2 + 1];
            u16[i] = (uint16_t)(((uint16_t)hi << 8) | (uint16_t)lo);
        }
    }

    *out_w = w; *out_h = h; *out_ch = ch; *out_bd = bd;
    return buf;
}

static int save_netpbm(const char *path, const uint8_t *raw, int w, int h, int ch, int bd) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    if (ch == 1) {
        fprintf(fp, "P5\n%d %d\n%d\n", w, h, (bd == 16) ? 65535 : 255);
    } else if (ch == 3) {
        fprintf(fp, "P6\n%d %d\n255\n", w, h);
    } else if (ch == 4) {
        fprintf(fp, "P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", w, h);
    } else {
        fclose(fp); return -1;
    }

    if (bd == 16) {
        size_t n = (size_t)w * (size_t)h * (size_t)ch;
        const uint16_t *u16 = (const uint16_t *)raw;
        uint8_t *be = (uint8_t *)malloc(n * 2u);
        if (!be) { fclose(fp); return -1; }
        for (size_t i = 0; i < n; i++) {
            be[i * 2]     = (uint8_t)(u16[i] >> 8);
            be[i * 2 + 1] = (uint8_t)(u16[i] & 0xFFu);
        }
        int rc = (fwrite(be, 1, n * 2u, fp) == n * 2u) ? 0 : -1;
        free(be); fclose(fp); return rc;
    }

    size_t nbytes = (size_t)w * (size_t)h * (size_t)ch;
    int rc = (fwrite(raw, 1, nbytes, fp) == nbytes) ? 0 : -1;
    fclose(fp);
    return rc;
}

static void print_usage(void) {
    fprintf(stderr,
        "Quincet (.qnc) Lossless Image Codec CLI\n"
        "Usage:\n"
        "  quincet encode <in.pgm|ppm|pam> <out.qnc>\n"
        "  quincet decode <in.qnc> <out.pgm|ppm|pam>\n"
        "  quincet crop   <in.qnc> <cx> <cy> <cw> <ch> <out.pgm|ppm|pam>\n"
        "  quincet info   <in.qnc>\n"
        "  quincet --backend\n");
}

int main(int argc, char **argv) {
#ifdef QUINCET_CLI_DISPATCH
    const QncCodec *const codec = qnc_select_codec();
#else
    static const QncCodec native = QNC_CODEC_INITIALIZER;
    const QncCodec *const codec = &native;
#endif
    if (argc == 2 && strcmp(argv[1], "--backend") == 0) {
        puts(codec->backend);
        return 0;
    }
    if (argc < 3) { print_usage(); return 1; }
    codec->init();
    const char *cmd = argv[1];

    if (strcmp(cmd, "encode") == 0) {
        if (argc != 4) { print_usage(); return 1; }
        int w = 0, h = 0, ch = 0, bd = 0;
        uint8_t *raw = load_netpbm(argv[2], &w, &h, &ch, &bd);
        if (!raw) { fprintf(stderr, "error: failed to load '%s' (supported: PGM P5 8/16b, PPM P6, PAM P7)\n", argv[2]); return 1; }
        size_t raw_bytes = (size_t)w * (size_t)h * (size_t)ch * (size_t)(bd / 8);
        size_t cap = codec->max_compressed_size(w, h, ch, bd);
        uint8_t *out = (uint8_t *)malloc(cap);
        if (!out) { free(raw); return 1; }

        QuincetStats st;
        double t0 = cli_now_sec();
        size_t len = codec->encode(raw, w, h, ch, bd, out, cap, &st);
        double dt = cli_now_sec() - t0;
        if (len == 0) {
            fprintf(stderr, "error: quincet_encode failed\n");
            free(raw); free(out); return 1;
        }
        if (write_entire_file(argv[3], out, len) != 0) {
            fprintf(stderr, "error: failed to write '%s'\n", argv[3]);
            free(raw); free(out); return 1;
        }
        double bpp = (double)len * 8.0 / ((double)w * (double)h);
        double mbps = (dt > 0.0) ? ((double)raw_bytes / (1024.0 * 1024.0)) / dt : 0.0;
        printf("Encoded %s -> %s (%dx%d %dch %db): %zu -> %zu bytes (%.4f bpp, %.1f MB/s)\n",
               argv[2], argv[3], w, h, ch, bd, raw_bytes, len, bpp, mbps);
        free(raw); free(out);
        return 0;
    }

    if (strcmp(cmd, "decode") == 0) {
        if (argc != 4) { print_usage(); return 1; }
        size_t in_len = 0;
        uint8_t *in = read_entire_file(argv[2], &in_len);
        if (!in) { fprintf(stderr, "error: failed to read '%s'\n", argv[2]); return 1; }
        QuincetInfo info;
        if (codec->get_info(in, in_len, &info) != 0) {
            fprintf(stderr, "error: invalid .qnc file '%s'\n", argv[2]);
            free(in); return 1;
        }
        size_t raw_bytes = (size_t)info.width * (size_t)info.height * (size_t)info.channels * (size_t)(info.bit_depth / 8);
        uint8_t *raw = (uint8_t *)malloc(raw_bytes);
        if (!raw) { free(in); return 1; }

        double t0 = cli_now_sec();
        int rc = codec->decode(in, in_len, raw, raw_bytes);
        double dt = cli_now_sec() - t0;
        if (rc != 0) {
            fprintf(stderr, "error: quincet_decode failed\n");
            free(in); free(raw); return 1;
        }
        if (save_netpbm(argv[3], raw, info.width, info.height, info.channels, info.bit_depth) != 0) {
            fprintf(stderr, "error: failed to write '%s'\n", argv[3]);
            free(in); free(raw); return 1;
        }
        double mbps = (dt > 0.0) ? ((double)raw_bytes / (1024.0 * 1024.0)) / dt : 0.0;
        printf("Decoded %s -> %s (%dx%d %dch %db, %.1f MB/s)\n",
               argv[2], argv[3], info.width, info.height, info.channels, info.bit_depth, mbps);
        free(in); free(raw);
        return 0;
    }

    if (strcmp(cmd, "crop") == 0) {
        if (argc != 8) { print_usage(); return 1; }
        int cx = atoi(argv[3]), cy = atoi(argv[4]), cw = atoi(argv[5]), ch_h = atoi(argv[6]);
        size_t in_len = 0;
        uint8_t *in = read_entire_file(argv[2], &in_len);
        if (!in) { fprintf(stderr, "error: failed to read '%s'\n", argv[2]); return 1; }
        QuincetInfo info;
        if (codec->get_info(in, in_len, &info) != 0) {
            fprintf(stderr, "error: invalid .qnc file '%s'\n", argv[2]);
            free(in); return 1;
        }
        if (cx < 0 || cy < 0 || cw <= 0 || ch_h <= 0 || cx + cw > info.width || cy + ch_h > info.height) {
            fprintf(stderr, "error: crop (%d,%d,%dx%d) out of bounds (%dx%d)\n",
                    cx, cy, cw, ch_h, info.width, info.height);
            free(in); return 1;
        }
        size_t crop_bytes = (size_t)cw * (size_t)ch_h * (size_t)info.channels * (size_t)(info.bit_depth / 8);
        uint8_t *crop = (uint8_t *)malloc(crop_bytes);
        if (!crop) { free(in); return 1; }

        double t0 = cli_now_sec();
        int rc = codec->decode_crop(in, in_len, cx, cy, cw, ch_h, crop);
        double dt = cli_now_sec() - t0;
        if (rc != 0) {
            fprintf(stderr, "error: quincet_decode_crop failed\n");
            free(in); free(crop); return 1;
        }
        if (save_netpbm(argv[7], crop, cw, ch_h, info.channels, info.bit_depth) != 0) {
            fprintf(stderr, "error: failed to write '%s'\n", argv[7]);
            free(in); free(crop); return 1;
        }
        printf("Cropped %s (%d,%d %dx%d) -> %s (%.2f us)\n",
               argv[2], cx, cy, cw, ch_h, argv[7], dt * 1e6);
        free(in); free(crop);
        return 0;
    }

    if (strcmp(cmd, "info") == 0) {
        if (argc != 3) { print_usage(); return 1; }
        size_t in_len = 0;
        uint8_t *in = read_entire_file(argv[2], &in_len);
        if (!in) { fprintf(stderr, "error: failed to read '%s'\n", argv[2]); return 1; }
        QuincetInfo info;
        if (codec->get_info(in, in_len, &info) != 0) {
            fprintf(stderr, "error: invalid .qnc file '%s'\n", argv[2]);
            free(in); return 1;
        }
        const char *dmode = (info.dir_mode == QUINCET_DIR_FLAT32) ? "FLAT32" :
                            (info.dir_mode == QUINCET_DIR_DICT8)  ? "DICT8"  :
                            (info.dir_mode == QUINCET_DIR_DICT16) ? "DICT16" : "D8U16";
        double bpp = (double)in_len * 8.0 / ((double)info.width * (double)info.height);
        printf("File      : %s (%zu bytes, %.4f bpp)\n"
               "Dimensions: %dx%d (%dx%d tiles)\n"
               "Format    : %dch %d-bit\n"
               "Directory : %s (gpal=%u)\n",
               argv[2], in_len, bpp,
               info.width, info.height, info.tiles_x, info.tiles_y,
               info.channels, info.bit_depth, dmode, (unsigned)info.gpal_count);
        free(in);
        return 0;
    }

    print_usage();
    return 1;
}
