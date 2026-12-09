/* SPDX-License-Identifier: Apache-2.0 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif
#if defined(__MINGW32__) && !defined(__USE_MINGW_ANSI_STDIO)
#define __USE_MINGW_ANSI_STDIO 1
#endif
#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "ranset.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

static double now_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
#endif
}

static int skip_ws_and_comments(FILE *fp) {
    int c;
    while ((c = fgetc(fp)) != EOF) {
        if (isspace(c)) continue;
        if (c == '#') {
            while ((c = fgetc(fp)) != EOF && c != '\n') {}
            continue;
        }
        ungetc(c, fp);
        return 0;
    }
    return -1;
}

static int read_ppm(const char *path, rwt_image_t *img) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;

    char magic[3] = {0};
    if (fscanf(fp, "%2s", magic) != 1 || strcmp(magic, "P6") != 0) {
        fclose(fp);
        return -1;
    }

    uint32_t w = 0, h = 0, maxval = 0;
    if (skip_ws_and_comments(fp) != 0 || fscanf(fp, "%u", &w) != 1) { fclose(fp); return -1; }
    if (skip_ws_and_comments(fp) != 0 || fscanf(fp, "%u", &h) != 1) { fclose(fp); return -1; }
    if (skip_ws_and_comments(fp) != 0 || fscanf(fp, "%u", &maxval) != 1 || maxval != 255) {
        fclose(fp);
        return -1;
    }
    fgetc(fp);

    if (w == 0 || h == 0) {
        fclose(fp);
        return -1;
    }
    uint64_t nbytes64 = (uint64_t)w * (uint64_t)h * 3ull;
    if (nbytes64 / 3ull / (uint64_t)w != (uint64_t)h || nbytes64 > (uint64_t)SIZE_MAX) {
        fclose(fp);
        return -1;
    }
    size_t nbytes = (size_t)nbytes64;
    uint8_t *data = (uint8_t *)malloc(nbytes);
    if (!data) { fclose(fp); return -1; }
    if (fread(data, 1, nbytes, fp) != nbytes) {
        free(data);
        fclose(fp);
        return -1;
    }
    fclose(fp);

    img->width = w;
    img->height = h;
    img->channels = 3;
    img->bit_depth = 8;
    img->data = data;
    img->is_float = 0;
    return 0;
}

static int write_ppm(const char *path, const rwt_image_t *img) {
    if (!img || !img->data) return -1;
    if (img->bit_depth != 8 || img->is_float) {
        fprintf(stderr, "PPM output only supports 8-bit integer images (got %u-bit%s)\n",
                img->bit_depth, img->is_float ? " float16" : "");
        return -1;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    if (fprintf(fp, "P6\n%u %u\n255\n", img->width, img->height) < 0) {
        fclose(fp);
        return -1;
    }
    int ok = 0;
    size_t npix = (size_t)img->width * (size_t)img->height;
    if (img->channels == 3) {
        size_t nbytes = npix * 3;
        if (fwrite(img->data, 1, nbytes, fp) != nbytes) ok = -1;
    } else if (img->channels == 4) {
        for (size_t i = 0; i < npix; i++) {
            if (fwrite(img->data + i * 4, 1, 3, fp) != 3) { ok = -1; break; }
        }
    } else if (img->channels == 1) {
        for (size_t i = 0; i < npix; i++) {
            uint8_t v = img->data[i];
            uint8_t rgb[3] = {v, v, v};
            if (fwrite(rgb, 1, 3, fp) != 3) { ok = -1; break; }
        }
    } else {
        ok = -1;
    }
    if (fclose(fp) != 0) ok = -1;
    return ok;
}

static bool parse_u32_range(const char *s, uint32_t min_v, uint32_t max_v, uint32_t *out) {
    if (!s || s[0] == '\0' || s[0] == '-' || s[0] == '+' || isspace((unsigned char)s[0])) return false;
    errno = 0;
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return false;
    if (v < (unsigned long)min_v || v > (unsigned long)max_v) return false;
    *out = (uint32_t)v;
    return true;
}

static bool parse_roi_arg(const char *s, rwt_rect_t *out) {
    if (!s || !out) return false;
    uint32_t vals[4] = {0, 0, 0, 0};
    const char *p = s;
    for (int i = 0; i < 4; i++) {
        const char *sep = (i < 3) ? strchr(p, ',') : NULL;
        if (i < 3 && !sep) return false;
        size_t len = sep ? (size_t)(sep - p) : strlen(p);
        if (len == 0 || len >= 16u) return false;
        char tok[16];
        memcpy(tok, p, len);
        tok[len] = '\0';
        if (!parse_u32_range(tok, 0u, UINT32_MAX, &vals[i])) return false;
        if (i < 3) p = sep + 1;
    }
    if (vals[2] == 0 || vals[3] == 0) return false;
    out->x = vals[0];
    out->y = vals[1];
    out->width = vals[2];
    out->height = vals[3];
    return true;
}

static bool parse_fps_arg(const char *s, uint32_t *out_num, uint32_t *out_den) {
    if (!s || !out_num || !out_den) return false;
    const char *slash = strchr(s, '/');
    if (!slash) {
        if (!parse_u32_range(s, 0u, UINT32_MAX, out_num)) return false;
        *out_den = 1u;
        return true;
    }
    size_t nlen = (size_t)(slash - s);
    if (nlen == 0 || nlen >= 16u) return false;
    char ntok[16];
    memcpy(ntok, s, nlen);
    ntok[nlen] = '\0';
    uint32_t fn = 0, fd = 0;
    if (!parse_u32_range(ntok, 0u, UINT32_MAX, &fn)) return false;
    if (!parse_u32_range(slash + 1, 1u, UINT32_MAX, &fd)) return false;
    *out_num = fn;
    *out_den = fd;
    return true;
}

static uint8_t *read_file_all(const char *path, size_t *out_size) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(sz > 0 ? (size_t)sz : 1u);
    if (!buf) { fclose(fp); return NULL; }
    if (sz > 0 && fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_size = (size_t)sz;
    return buf;
}

static int write_file_all(const char *path, const uint8_t *buf, size_t size) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    int ok = (fwrite(buf, 1, size, fp) == size) ? 0 : -1;
    fclose(fp);
    return ok;
}

static double compute_psnr(const rwt_image_t *a, const rwt_image_t *b) {
    size_t n = (size_t)a->width * (size_t)a->height * (size_t)a->channels;
    double sse = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a->data[i] - (double)b->data[i];
        sse += d * d;
    }
    if (sse == 0.0) return 999.99;
    double mse = sse / (double)n;
    return 10.0 * log10((255.0 * 255.0) / mse);
}

static void usage(void) {
    fprintf(stderr,
        "Usage:\n"
        "  ranset encode <in.ppm> <out.rwt> [-q 1..100] [-t threads] [--tile 256] [--wavelet 53|97]\n"
        "  ranset decode <in.rwt> <out.ppm> [-t threads] [--roi x,y,w,h] [--scale 1|2|4|8]\n"
        "  ranset info <in.rwt>\n"
        "  ranset bench <in.ppm> [-q 1..100] [-t threads] [-n iters] [--tile 256] [--wavelet 53|97]\n"
        "  ranset seq-pack <out.rwt> <f0.ppm> [f1.ppm ...] [-q 1..100] [-t threads] [--tile 256] [--wavelet 53|97] [--dedup] [--fps num[/den]]\n"
        "  ranset seq-info <in.rwt>\n"
        "  ranset seq-decode <in.rwt> <out.ppm> [--frame N] [-t threads] [--roi x,y,w,h] [--scale 1|2|4|8] [--verify-crc]\n");
}

int main(int argc, char **argv) {
    if (argc < 3) {
        usage();
        return 1;
    }

    const char *cmd = argv[1];

    if (strcmp(cmd, "encode") == 0) {
        if (argc < 4) { usage(); return 1; }
        const char *in_path = argv[2];
        const char *out_path = argv[3];
        rwt_encode_opts_t opts = rwt_default_encode_opts();

        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "-q") == 0) {
                uint32_t q = 0;
                if (i + 1 >= argc || !parse_u32_range(argv[++i], 1, 100, &q)) {
                    fprintf(stderr, "Invalid -q value (expected 1..100)\n");
                    return 1;
                }
                opts.quality = (uint8_t)q;
            } else if (strcmp(argv[i], "-t") == 0) {
                uint32_t t = 0;
                if (i + 1 >= argc || !parse_u32_range(argv[++i], 0, 1024, &t)) {
                    fprintf(stderr, "Invalid -t value (expected 0..1024)\n");
                    return 1;
                }
                opts.threads = t;
            } else if (strcmp(argv[i], "--tile") == 0) {
                uint32_t ts = 0;
                if (i + 1 >= argc || !parse_u32_range(argv[++i], 64, 512, &ts)) {
                    fprintf(stderr, "Invalid --tile value (expected 64..512)\n");
                    return 1;
                }
                opts.tile_size = (uint16_t)ts;
            } else if (strcmp(argv[i], "--wavelet") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Missing --wavelet value (expected 53 or 97)\n");
                    return 1;
                }
                const char *wv = argv[++i];
                if (strcmp(wv, "97") == 0) opts.wavelet_type = RWT_WAVELET_97;
                else if (strcmp(wv, "53") == 0) opts.wavelet_type = RWT_WAVELET_53;
                else {
                    fprintf(stderr, "Invalid --wavelet value (expected 53 or 97)\n");
                    return 1;
                }
            } else {
                fprintf(stderr, "Unknown option: %s\n", argv[i]);
                usage();
                return 1;
            }
        }

        rwt_image_t img;
        if (read_ppm(in_path, &img) != 0) {
            fprintf(stderr, "Failed to read PPM: %s\n", in_path);
            return 1;
        }

        uint8_t *buf = NULL;
        size_t sz = 0;
        double t0 = now_ms();
        rwt_status_t st = rwt_encode(&img, &opts, &buf, &sz);
        double t1 = now_ms();
        if (st != RWT_OK) {
            fprintf(stderr, "Encode failed: %d\n", (int)st);
            rwt_image_free(&img);
            return 1;
        }
        if (write_file_all(out_path, buf, sz) != 0) {
            fprintf(stderr, "Failed to write RWT: %s\n", out_path);
            free(buf);
            rwt_image_free(&img);
            return 1;
        }

        double mp = ((double)img.width * (double)img.height) / 1e6;
        double dt = t1 - t0;
        double mps = (dt > 0.0) ? (mp / (dt / 1000.0)) : 0.0;
        printf("Encoded %ux%u -> %zu bytes (%.2f bpp) in %.2f ms (%.1f MP/s)\n",
               img.width, img.height, sz,
               (double)sz * 8.0 / ((double)img.width * (double)img.height),
               dt, mps);
        free(buf);
        rwt_image_free(&img);
        return 0;
    }

    if (strcmp(cmd, "decode") == 0) {
        if (argc < 4) { usage(); return 1; }
        const char *in_path = argv[2];
        const char *out_path = argv[3];
        rwt_decode_opts_t opts = rwt_default_decode_opts();
        bool use_roi = false;
        uint8_t downscale_shift = 0;
        rwt_rect_t roi = {0, 0, 0, 0};

        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "-t") == 0) {
                uint32_t t = 0;
                if (i + 1 >= argc || !parse_u32_range(argv[++i], 0, 1024, &t)) {
                    fprintf(stderr, "Invalid -t value (expected 0..1024)\n");
                    return 1;
                }
                opts.threads = t;
            } else if (strcmp(argv[i], "--roi") == 0) {
                if (i + 1 < argc && parse_roi_arg(argv[++i], &roi)) {
                    use_roi = true;
                } else {
                    fprintf(stderr, "Invalid --roi format (expected x,y,w,h)\n");
                    return 1;
                }
            } else if (strcmp(argv[i], "--scale") == 0) {
                uint32_t sc = 0;
                if (i + 1 >= argc || !parse_u32_range(argv[++i], 1, 8, &sc)) {
                    fprintf(stderr, "Invalid --scale value (expected 1, 2, 4, or 8)\n");
                    return 1;
                }
                if (sc == 1) downscale_shift = 0;
                else if (sc == 2) downscale_shift = 1;
                else if (sc == 4) downscale_shift = 2;
                else if (sc == 8) downscale_shift = 3;
                else {
                    fprintf(stderr, "Invalid --scale value (expected 1, 2, 4, or 8)\n");
                    return 1;
                }
            } else {
                fprintf(stderr, "Unknown option: %s\n", argv[i]);
                usage();
                return 1;
            }
        }
        size_t sz = 0;
        uint8_t *buf = read_file_all(in_path, &sz);
        if (!buf) {
            fprintf(stderr, "Failed to read RWT: %s\n", in_path);
            return 1;
        }

        rwt_image_t img;
        double t0 = now_ms();
        rwt_status_t st;
        if (use_roi && downscale_shift > 0) {
            st = rwt_decode_region_scaled(buf, sz, roi, downscale_shift, &opts, &img);
        } else if (use_roi) {
            st = rwt_decode_region(buf, sz, roi, &opts, &img);
        } else if (downscale_shift > 0) {
            st = rwt_decode_scaled(buf, sz, downscale_shift, &opts, &img);
        } else {
            st = rwt_decode(buf, sz, &opts, &img);
        }
        double t1 = now_ms();
        free(buf);
        if (st != RWT_OK) {
            fprintf(stderr, "Decode failed: %d\n", (int)st);
            return 1;
        }

        if (write_ppm(out_path, &img) != 0) {
            fprintf(stderr, "Failed to write PPM: %s\n", out_path);
            rwt_image_free(&img);
            return 1;
        }

        double mp = ((double)img.width * (double)img.height) / 1e6;
        double dt = t1 - t0;
        double mps = (dt > 0.0) ? (mp / (dt / 1000.0)) : 0.0;
        printf("Decoded %ux%u in %.2f ms (%.1f MP/s)\n",
               img.width, img.height, dt, mps);
        rwt_image_free(&img);
        return 0;
    }

    if (strcmp(cmd, "info") == 0) {
        size_t sz = 0;
        uint8_t *buf = read_file_all(argv[2], &sz);
        if (!buf) { fprintf(stderr, "Failed to read %s\n", argv[2]); return 1; }
        rwt_info_t info;
        rwt_status_t st = rwt_probe(buf, sz, &info);
        free(buf);
        if (st != RWT_OK) { fprintf(stderr, "Invalid RWT: %d\n", (int)st); return 1; }
        printf("Ranset Image (.rwt)\n");
        printf("  Dimensions : %ux%u (%u ch, %u-bit%s)\n",
               info.width, info.height, info.channels, info.bit_depth,
               (info.flags & RWT_FLAG_FLOAT) ? " float16" : "");
        printf("  Tile Size  : %u\n", info.tile_size);
        printf("  Wavelet    : %s (levels=%u)\n", info.wavelet_type == RWT_WAVELET_97 ? "CDF 9/7" : "Le Gall 5/3", info.wavelet_levels);
        printf("  Quality    : %u (%s)\n", info.quality, (info.flags & RWT_FLAG_LOSSLESS) ? "lossless" : "lossy");
        printf("  DAG Graph  : %u chunks, %u edges\n", info.chunk_count, info.edge_count);
        printf("  File Size  : %zu bytes\n", sz);
        return 0;
    }

    if (strcmp(cmd, "bench") == 0) {
        const char *in_path = argv[2];
        rwt_encode_opts_t eopts = rwt_default_encode_opts();
        rwt_decode_opts_t dopts = rwt_default_decode_opts();
        int iters = 5;

        for (int i = 3; i < argc; i++) {
            if (strcmp(argv[i], "-q") == 0) {
                uint32_t q = 0;
                if (i + 1 >= argc || !parse_u32_range(argv[++i], 1, 100, &q)) {
                    fprintf(stderr, "Invalid -q value (expected 1..100)\n");
                    return 1;
                }
                eopts.quality = (uint8_t)q;
            } else if (strcmp(argv[i], "-t") == 0) {
                uint32_t t = 0;
                if (i + 1 >= argc || !parse_u32_range(argv[++i], 0, 1024, &t)) {
                    fprintf(stderr, "Invalid -t value (expected 0..1024)\n");
                    return 1;
                }
                eopts.threads = t;
                dopts.threads = t;
            } else if (strcmp(argv[i], "-n") == 0) {
                uint32_t n_it = 0;
                if (i + 1 >= argc || !parse_u32_range(argv[++i], 1, 100000, &n_it)) {
                    fprintf(stderr, "Invalid -n value (expected 1..100000)\n");
                    return 1;
                }
                iters = (int)n_it;
            } else if (strcmp(argv[i], "--tile") == 0) {
                uint32_t ts = 0;
                if (i + 1 >= argc || !parse_u32_range(argv[++i], 64, 512, &ts)) {
                    fprintf(stderr, "Invalid --tile value (expected 64..512)\n");
                    return 1;
                }
                eopts.tile_size = (uint16_t)ts;
            } else if (strcmp(argv[i], "--wavelet") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Missing --wavelet value (expected 53 or 97)\n");
                    return 1;
                }
                const char *wv = argv[++i];
                if (strcmp(wv, "97") == 0) eopts.wavelet_type = RWT_WAVELET_97;
                else if (strcmp(wv, "53") == 0) eopts.wavelet_type = RWT_WAVELET_53;
                else {
                    fprintf(stderr, "Invalid --wavelet value (expected 53 or 97)\n");
                    return 1;
                }
            } else {
                fprintf(stderr, "Unknown option: %s\n", argv[i]);
                usage();
                return 1;
            }
        }

        rwt_image_t img;
        if (read_ppm(in_path, &img) != 0) {
            fprintf(stderr, "Failed to read PPM: %s\n", in_path);
            return 1;
        }

        uint8_t *buf = NULL;
        size_t sz = 0;
        if (rwt_encode(&img, &eopts, &buf, &sz) != RWT_OK) {
            fprintf(stderr, "Warmup encode failed\n");
            rwt_image_free(&img);
            return 1;
        }
        rwt_image_t dec;
        if (rwt_decode(buf, sz, &dopts, &dec) != RWT_OK) {
            fprintf(stderr, "Warmup decode failed\n");
            free(buf);
            rwt_image_free(&img);
            return 1;
        }
        double psnr = compute_psnr(&img, &dec);
        rwt_image_free(&dec);
        free(buf);
        buf = NULL;

        double enc_total = 0.0;
        for (int i = 0; i < iters; i++) {
            uint8_t *tmp = NULL;
            size_t tsz = 0;
            double t0 = now_ms();
            rwt_status_t st = rwt_encode(&img, &eopts, &tmp, &tsz);
            double t1 = now_ms();
            if (st != RWT_OK) {
                fprintf(stderr, "Bench encode failed: %d\n", (int)st);
                free(tmp);
                free(buf);
                rwt_image_free(&img);
                return 1;
            }
            enc_total += (t1 - t0);
            if (i == iters - 1) {
                buf = tmp;
                sz = tsz;
            } else {
                free(tmp);
            }
        }

        double dec_total = 0.0;
        for (int i = 0; i < iters; i++) {
            rwt_image_t tmp_dec;
            memset(&tmp_dec, 0, sizeof(tmp_dec));
            double t0 = now_ms();
            rwt_status_t st = rwt_decode(buf, sz, &dopts, &tmp_dec);
            double t1 = now_ms();
            if (st != RWT_OK) {
                fprintf(stderr, "Bench decode failed: %d\n", (int)st);
                rwt_image_free(&tmp_dec);
                free(buf);
                rwt_image_free(&img);
                return 1;
            }
            dec_total += (t1 - t0);
            rwt_image_free(&tmp_dec);
        }

        printf("METRICS size=%zu enc_ms=%.3f dec_ms=%.3f psnr=%.2f\n",
               sz, enc_total / (double)iters, dec_total / (double)iters, psnr);

        free(buf);
        rwt_image_free(&img);
        return 0;
    }

    if (strcmp(cmd, "seq-pack") == 0) {
        if (argc < 4) { usage(); return 1; }
        const char *out_path = argv[2];
        rwt_encode_opts_t opts = rwt_default_encode_opts();
        uint32_t seq_flags = 0;
        uint32_t fps_num = 24, fps_den = 1;

        const char **in_paths = (const char **)malloc((size_t)argc * sizeof(const char *));
        if (!in_paths) { fprintf(stderr, "OOM\n"); return 1; }
        uint32_t nframes = 0;

        for (int i = 3; i < argc; i++) {
            if (strcmp(argv[i], "-q") == 0) {
                uint32_t q = 0;
                if (i + 1 >= argc || !parse_u32_range(argv[++i], 1, 100, &q)) {
                    fprintf(stderr, "Invalid -q value (expected 1..100)\n");
                    free(in_paths);
                    return 1;
                }
                opts.quality = (uint8_t)q;
            } else if (strcmp(argv[i], "-t") == 0) {
                uint32_t t = 0;
                if (i + 1 >= argc || !parse_u32_range(argv[++i], 0, 1024, &t)) {
                    fprintf(stderr, "Invalid -t value (expected 0..1024)\n");
                    free(in_paths);
                    return 1;
                }
                opts.threads = t;
            } else if (strcmp(argv[i], "--tile") == 0) {
                uint32_t ts = 0;
                if (i + 1 >= argc || !parse_u32_range(argv[++i], 64, 512, &ts)) {
                    fprintf(stderr, "Invalid --tile value (expected 64..512)\n");
                    free(in_paths);
                    return 1;
                }
                opts.tile_size = (uint16_t)ts;
            } else if (strcmp(argv[i], "--wavelet") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Missing --wavelet value (expected 53 or 97)\n");
                    free(in_paths);
                    return 1;
                }
                const char *wv = argv[++i];
                if (strcmp(wv, "97") == 0) opts.wavelet_type = RWT_WAVELET_97;
                else if (strcmp(wv, "53") == 0) opts.wavelet_type = RWT_WAVELET_53;
                else {
                    fprintf(stderr, "Invalid --wavelet value (expected 53 or 97)\n");
                    free(in_paths);
                    return 1;
                }
            } else if (strcmp(argv[i], "--dedup") == 0) {
                seq_flags |= RWT_SEQ_FLAG_DEDUP_TILES;
            } else if (strcmp(argv[i], "--fps") == 0) {
                if (i + 1 >= argc || !parse_fps_arg(argv[++i], &fps_num, &fps_den)) {
                    fprintf(stderr, "Invalid --fps format (expected num or num/den)\n");
                    free(in_paths);
                    return 1;
                }
            } else if (argv[i][0] == '-') {
                fprintf(stderr, "Unknown option: %s\n", argv[i]);
                usage();
                free(in_paths);
                return 1;
            } else {
                in_paths[nframes++] = argv[i];
            }
        }

        if (nframes == 0) {
            fprintf(stderr, "seq-pack requires at least one input PPM file\n");
            free(in_paths);
            return 1;
        }

        rwt_seq_frame_input_t *inputs = (rwt_seq_frame_input_t *)calloc(nframes, sizeof(rwt_seq_frame_input_t));
        if (!inputs) { free(in_paths); fprintf(stderr, "OOM\n"); return 1; }

        bool hetero = false;
        for (uint32_t k = 0; k < nframes; k++) {
            if (read_ppm(in_paths[k], &inputs[k].image) != 0) {
                fprintf(stderr, "Failed to read PPM: %s\n", in_paths[k]);
                for (uint32_t j = 0; j < k; j++) rwt_image_free(&inputs[j].image);
                free(inputs);
                free(in_paths);
                return 1;
            }
            inputs[k].pts_ticks = (fps_num > 0) ? ((uint64_t)k * (uint64_t)fps_den) : (uint64_t)k;
            if (k > 0 && (inputs[k].image.width != inputs[0].image.width ||
                          inputs[k].image.height != inputs[0].image.height)) {
                hetero = true;
            }
        }
        if (hetero) seq_flags |= RWT_SEQ_FLAG_HETEROGENEOUS;

        uint8_t *buf = NULL;
        size_t sz = 0;
        double t0 = now_ms();
        rwt_status_t st = rwt_seq_encode(inputs, nframes, &opts, seq_flags, fps_num, fps_den, &buf, &sz);
        double t1 = now_ms();

        for (uint32_t k = 0; k < nframes; k++) rwt_image_free(&inputs[k].image);
        free(inputs);
        free(in_paths);

        if (st != RWT_OK) {
            fprintf(stderr, "SEQ1 encode failed: %d\n", (int)st);
            return 1;
        }
        if (write_file_all(out_path, buf, sz) != 0) {
            fprintf(stderr, "Failed to write SEQ1 RWT: %s\n", out_path);
            free(buf);
            return 1;
        }
        printf("Packed %u frame(s) -> %zu bytes in %.2f ms%s\n",
               nframes, sz, t1 - t0,
               (seq_flags & RWT_SEQ_FLAG_DEDUP_TILES) ? " (dedup)" : "");
        free(buf);
        return 0;
    }

    if (strcmp(cmd, "seq-info") == 0) {
        size_t sz = 0;
        uint8_t *buf = read_file_all(argv[2], &sz);
        if (!buf) { fprintf(stderr, "Failed to read %s\n", argv[2]); return 1; }
        rwt_seq_view_t view;
        rwt_status_t st = rwt_seq_open(buf, sz, &view);
        if (st != RWT_OK) {
            free(buf);
            fprintf(stderr, "Invalid SEQ1 RWT: %d\n", (int)st);
            return 1;
        }
        printf("Ranset Sequence (SEQ1 .rwt)\n");
        printf("  Frames     : %u\n", view.seq.frame_count);
        printf("  FPS        : %u/%u\n", view.seq.fps_num, view.seq.fps_den);
        printf("  Flags      : 0x%04X%s%s%s%s\n", view.seq.seq_flags,
               (view.seq.seq_flags & RWT_SEQ_FLAG_LOOP) ? " LOOP" : "",
               (view.seq.seq_flags & RWT_SEQ_FLAG_UNORDERED) ? " UNORDERED" : "",
               (view.seq.seq_flags & RWT_SEQ_FLAG_HETEROGENEOUS) ? " HETEROGENEOUS" : "",
               (view.seq.seq_flags & RWT_SEQ_FLAG_DEDUP_TILES) ? " DEDUP_TILES" : "");
        printf("  DAG Graph  : %u chunks, %u edges\n", view.info.chunk_count, view.info.edge_count);
        printf("  File Size  : %zu bytes\n", sz);
        uint32_t show = view.seq.frame_count < 16u ? view.seq.frame_count : 16u;
        for (uint32_t k = 0; k < show; k++) {
            rwt_seq_frame_desc_t d;
            st = rwt_seq_frame_info(&view, k, &d);
            if (st != RWT_OK) {
                fprintf(stderr, "Corrupt SEQ1 frame %u: %d\n", k, (int)st);
                free(buf);
                return 1;
            }
            printf("  Frame[%u]  : %ux%u (%u ch, %u-bit%s, q=%u, tile=%u)\n",
                   k, d.width, d.height, d.channels, d.bit_depth,
                   (d.flags & RWT_FLAG_FLOAT) ? " float16" : "",
                   d.quality, d.tile_size);
        }
        if (view.seq.frame_count > show) {
            printf("  ... (%u more frames)\n", view.seq.frame_count - show);
        }
        free(buf);
        return 0;
    }

    if (strcmp(cmd, "seq-decode") == 0) {
        if (argc < 4) { usage(); return 1; }
        const char *in_path = argv[2];
        const char *out_path = argv[3];
        rwt_decode_opts_t opts = rwt_default_decode_opts();
        uint32_t frame_idx = 0;
        bool use_roi = false;
        rwt_rect_t roi = {0, 0, 0, 0};
        uint8_t downscale_shift = 0;

        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "--frame") == 0) {
                if (i + 1 >= argc || !parse_u32_range(argv[++i], 0, 1000000000u, &frame_idx)) {
                    fprintf(stderr, "Invalid --frame value\n");
                    return 1;
                }
            } else if (strcmp(argv[i], "-t") == 0) {
                uint32_t t = 0;
                if (i + 1 >= argc || !parse_u32_range(argv[++i], 0, 1024, &t)) {
                    fprintf(stderr, "Invalid -t value (expected 0..1024)\n");
                    return 1;
                }
                opts.threads = t;
            } else if (strcmp(argv[i], "--verify-crc") == 0) {
                opts.verify_crc = true;
            } else if (strcmp(argv[i], "--roi") == 0) {
                if (i + 1 < argc && parse_roi_arg(argv[++i], &roi)) {
                    use_roi = true;
                } else {
                    fprintf(stderr, "Invalid --roi format (expected x,y,w,h)\n");
                    return 1;
                }
            } else if (strcmp(argv[i], "--scale") == 0) {
                uint32_t sc = 0;
                if (i + 1 >= argc || !parse_u32_range(argv[++i], 1, 8, &sc)) {
                    fprintf(stderr, "Invalid --scale value (expected 1, 2, 4, or 8)\n");
                    return 1;
                }
                if (sc == 1) downscale_shift = 0;
                else if (sc == 2) downscale_shift = 1;
                else if (sc == 4) downscale_shift = 2;
                else if (sc == 8) downscale_shift = 3;
                else {
                    fprintf(stderr, "Invalid --scale value (expected 1, 2, 4, or 8)\n");
                    return 1;
                }
            } else {
                fprintf(stderr, "Unknown option: %s\n", argv[i]);
                usage();
                return 1;
            }
        }

        size_t sz = 0;
        uint8_t *buf = read_file_all(in_path, &sz);
        if (!buf) {
            fprintf(stderr, "Failed to read SEQ1 RWT: %s\n", in_path);
            return 1;
        }
        rwt_seq_view_t view;
        rwt_status_t st = rwt_seq_open(buf, sz, &view);
        if (st != RWT_OK) {
            free(buf);
            fprintf(stderr, "Invalid SEQ1 RWT: %d\n", (int)st);
            return 1;
        }

        rwt_image_t img;
        memset(&img, 0, sizeof(img));
        double t0 = now_ms();
        if (use_roi) {
            st = rwt_seq_decode_region_scaled(&view, frame_idx, roi, downscale_shift, &opts, &img);
        } else if (downscale_shift > 0) {
            st = rwt_seq_decode_scaled(&view, frame_idx, downscale_shift, &opts, &img);
        } else {
            st = rwt_seq_decode_frame(&view, frame_idx, &opts, &img);
        }
        double t1 = now_ms();
        free(buf);
        if (st != RWT_OK) {
            fprintf(stderr, "SEQ1 decode failed: %d\n", (int)st);
            return 1;
        }
        if (write_ppm(out_path, &img) != 0) {
            fprintf(stderr, "Failed to write PPM: %s\n", out_path);
            rwt_image_free(&img);
            return 1;
        }
        printf("Decoded frame %u (%ux%u) in %.2f ms\n",
               frame_idx, img.width, img.height, t1 - t0);
        rwt_image_free(&img);
        return 0;
    }

    usage();
    return 1;
}
