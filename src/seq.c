/* SPDX-License-Identifier: Apache-2.0 */
#include "ranset.h"
#include "rwt_internal.h"

#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#include <windows.h>
#if _WIN32_WINNT >= 0x0600
#define RWT_SEQ_HAS_WIN32_TP 1
#else
#define RWT_SEQ_HAS_WIN32_TP 0
#endif
typedef HANDLE rwt_seq_thread_t;
#define RWT_SEQ_THREAD_RET     DWORD WINAPI
#define RWT_SEQ_THREAD_RET_VAL 0
static inline int seq_thread_create(rwt_seq_thread_t *t, DWORD (WINAPI *fn)(void *), void *arg) {
    *t = CreateThread(NULL, 0, fn, arg, 0, NULL);
    return (*t != NULL) ? 0 : -1;
}
static inline void seq_thread_join(rwt_seq_thread_t t) {
    if (t) {
        WaitForSingleObject(t, INFINITE);
        CloseHandle(t);
    }
}
static inline uint32_t seq_atomic_fetch_add_u32(volatile uint32_t *p) {
    return (uint32_t)(InterlockedIncrement((volatile LONG *)p) - 1);
}
static inline rwt_status_t seq_atomic_load_err(const volatile rwt_status_t *p) {
    return (rwt_status_t)(*(const volatile LONG *)p);
}
static inline void seq_atomic_set_first_err(volatile rwt_status_t *p, rwt_status_t st) {
    InterlockedCompareExchange((volatile LONG *)p, (LONG)st, (LONG)RWT_OK);
}
#else
#define RWT_SEQ_HAS_WIN32_TP 0
#include <pthread.h>
typedef pthread_t rwt_seq_thread_t;
#define RWT_SEQ_THREAD_RET     void *
#define RWT_SEQ_THREAD_RET_VAL NULL
static inline int seq_thread_create(rwt_seq_thread_t *t, void *(*fn)(void *), void *arg) {
    return pthread_create(t, NULL, fn, arg);
}
static inline void seq_thread_join(rwt_seq_thread_t t) {
    pthread_join(t, NULL);
}
static inline uint32_t seq_atomic_fetch_add_u32(uint32_t *p) {
    return __atomic_fetch_add(p, 1u, __ATOMIC_RELAXED);
}
static inline rwt_status_t seq_atomic_load_err(const rwt_status_t *p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
static inline void seq_atomic_set_first_err(rwt_status_t *p, rwt_status_t st) {
    rwt_status_t expected = RWT_OK;
    __atomic_compare_exchange_n(p, &expected, st, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
}
#endif

#if defined(__APPLE__) && defined(__BLOCKS__)
#include <dispatch/dispatch.h>
#define RWT_SEQ_HAS_GCD 1
#else
#define RWT_SEQ_HAS_GCD 0
#endif

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(rwt_seq_header_t) == RWT_SEQ_HEADER_SIZE, "rwt_seq_header_t must be 64 bytes");
_Static_assert(sizeof(rwt_seq_frame_entry_t) == RWT_SEQ_FRAME_ENTRY_SIZE, "rwt_seq_frame_entry_t must be 24 bytes");
_Static_assert(sizeof(rwt_seq_frame_desc_t) == RWT_SEQ_FRAME_DESC_SIZE, "rwt_seq_frame_desc_t must be 32 bytes");
#endif

/* TLS slab and ROI scratch are shared with src/codec.c via rwt_internal_tls_*(). */

/* === Little-Endian Serialization Helpers === */

static inline void put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void put_u64_le(uint8_t *p, uint64_t v) {
    put_u32_le(p, (uint32_t)(v & 0xFFFFFFFFu));
    put_u32_le(p + 4, (uint32_t)(v >> 32));
}

static inline uint16_t get_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t get_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline uint64_t get_u64_le(const uint8_t *p) {
    return (uint64_t)get_u32_le(p) | ((uint64_t)get_u32_le(p + 4) << 32);
}

/* === 2D Hilbert Ordering for Frame >= 1 Unique Tiles === */

#define SEQ_HILBERT_MAX_DIM (1u << 15)

static uint64_t seq_hilbert_xy2d(uint32_t n, uint32_t x, uint32_t y) {
    uint64_t d = 0;
    for (uint32_t s = n >> 1; s > 0; s >>= 1) {
        uint32_t rx = (x & s) != 0;
        uint32_t ry = (y & s) != 0;
        d += (uint64_t)s * (uint64_t)s * ((3u * rx) ^ ry);
        if (ry == 0) {
            if (rx == 1) {
                x = (n - 1u) - x;
                y = (n - 1u) - y;
            }
            uint32_t t = x; x = y; y = t;
        }
    }
    return d;
}

typedef struct {
    uint32_t idx;
    uint64_t key;
} seq_hilbert_item_t;

static int cmp_seq_hilbert(const void *a, const void *b) {
    uint64_t ka = ((const seq_hilbert_item_t *)a)->key;
    uint64_t kb = ((const seq_hilbert_item_t *)b)->key;
    return (ka > kb) - (ka < kb);
}

/* === Cross-Frame Tile Deduplication Hash Table (FNV-1a 64-bit + exact memcmp) === */

static uint64_t hash_tile_key(
    uint8_t channels, uint8_t bit_depth, uint8_t is_float,
    const uint8_t *data, uint32_t size)
{
    uint64_t h = 14695981039346656037ULL;
    h = (h ^ channels) * 1099511628211ULL;
    h = (h ^ bit_depth) * 1099511628211ULL;
    h = (h ^ is_float) * 1099511628211ULL;
    h = (h ^ (uint64_t)size) * 1099511628211ULL;
    for (uint32_t i = 0; i < size; i++) {
        h = (h ^ data[i]) * 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

typedef struct {
    uint64_t hash;
    uint32_t chunk_id; /* 0 = empty */
    uint32_t size;
    const uint8_t *data;
    uint8_t channels;
    uint8_t bit_depth;
    uint8_t is_float;
} seq_dedup_slot_t;

typedef struct {
    seq_dedup_slot_t *slots;
    size_t cap;
    size_t count;
} seq_dedup_table_t;

static bool dedup_init(seq_dedup_table_t *t, size_t initial_cap) {
    if (initial_cap > SIZE_MAX / 2u) return false;
    size_t cap = 64;
    while (cap < initial_cap) {
        if (cap > SIZE_MAX / 2u) return false;
        cap <<= 1;
    }
    t->slots = (seq_dedup_slot_t *)calloc(cap, sizeof(seq_dedup_slot_t));
    if (!t->slots) return false;
    t->cap = cap;
    t->count = 0;
    return true;
}

static void dedup_free(seq_dedup_table_t *t) {
    free(t->slots);
    t->slots = NULL;
    t->cap = 0;
    t->count = 0;
}

static bool dedup_grow(seq_dedup_table_t *t) {
    if (t->cap > SIZE_MAX / 2u) return false;
    size_t new_cap = t->cap << 1;
    seq_dedup_slot_t *ns = (seq_dedup_slot_t *)calloc(new_cap, sizeof(seq_dedup_slot_t));
    if (!ns) return false;
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < t->cap; i++) {
        if (t->slots[i].chunk_id != 0) {
            size_t pos = (size_t)t->slots[i].hash & mask;
            while (ns[pos].chunk_id != 0) pos = (pos + 1) & mask;
            ns[pos] = t->slots[i];
        }
    }
    free(t->slots);
    t->slots = ns;
    t->cap = new_cap;
    return true;
}

/* Returns existing chunk_id if matched, else 0. */
static uint32_t dedup_find(
    const seq_dedup_table_t *t, uint64_t h,
    uint8_t ch, uint8_t bd, uint8_t is_float,
    const uint8_t *data, uint32_t size)
{
    size_t mask = t->cap - 1;
    size_t pos = (size_t)h & mask;
    while (t->slots[pos].chunk_id != 0) {
        const seq_dedup_slot_t *s = &t->slots[pos];
        if (s->hash == h && s->size == size &&
            s->channels == ch && s->bit_depth == bd && s->is_float == is_float &&
            (size == 0 || memcmp(s->data, data, size) == 0)) {
            return s->chunk_id;
        }
        pos = (pos + 1) & mask;
    }
    return 0;
}

static bool dedup_insert(
    seq_dedup_table_t *t, uint64_t h, uint32_t chunk_id,
    uint8_t ch, uint8_t bd, uint8_t is_float,
    const uint8_t *data, uint32_t size)
{
    if ((t->count + 1) * 10 >= t->cap * 7) {
        if (!dedup_grow(t)) return false;
    }
    size_t mask = t->cap - 1;
    size_t pos = (size_t)h & mask;
    while (t->slots[pos].chunk_id != 0) {
        const seq_dedup_slot_t *s = &t->slots[pos];
        if (s->hash == h && s->size == size &&
            s->channels == ch && s->bit_depth == bd && s->is_float == is_float &&
            (size == 0 || memcmp(s->data, data, size) == 0)) {
            return true; /* already present */
        }
        pos = (pos + 1) & mask;
    }
    t->slots[pos].hash = h;
    t->slots[pos].chunk_id = chunk_id;
    t->slots[pos].size = size;
    t->slots[pos].data = data;
    t->slots[pos].channels = ch;
    t->slots[pos].bit_depth = bd;
    t->slots[pos].is_float = is_float;
    t->count++;
    return true;
}

/* === Parallel Tile Encoding for a Single Frame === */

typedef struct {
    const rwt_image_t *img;
    uint32_t tiles_x;
    uint32_t tile_size;
    uint32_t total_tiles;
    uint16_t qstep_y;
    uint16_t qstep_c;
    uint8_t levels;
    uint8_t wavelet_type;
    uint8_t **tile_bufs;
    uint32_t *tile_sizes;
    uint32_t next_idx;
    char pad_err[64];
    rwt_status_t err;
} seq_encode_ctx_t;

static RWT_SEQ_THREAD_RET seq_encode_worker(void *arg) {
    seq_encode_ctx_t *ctx = (seq_encode_ctx_t *)arg;
    size_t elem_scale = (ctx->img->bit_depth > 8) ? 2u : 1u;
    size_t need_elems = (size_t)ctx->tile_size * (size_t)ctx->tile_size * ((size_t)ctx->img->channels + 1) * elem_scale;
    int16_t *heap_slab = NULL;
    int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
        ? rwt_internal_tls_slab()
        : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
    if (!slab) {
        seq_atomic_set_first_err(&ctx->err, RWT_ERR_OOM);
        return RWT_SEQ_THREAD_RET_VAL;
    }
    for (;;) {
        if (seq_atomic_load_err(&ctx->err) != RWT_OK) break;
        uint32_t idx = seq_atomic_fetch_add_u32(&ctx->next_idx);
        if (idx >= ctx->total_tiles) break;

        uint32_t gy = idx / ctx->tiles_x;
        uint32_t gx = idx % ctx->tiles_x;
        uint32_t tx = gx * ctx->tile_size;
        uint32_t ty = gy * ctx->tile_size;
        uint32_t tw = ctx->img->width - tx;
        uint32_t th = ctx->img->height - ty;
        if (tw > ctx->tile_size) tw = ctx->tile_size;
        if (th > ctx->tile_size) th = ctx->tile_size;

        rwt_status_t st = rwt_internal_encode_tile(
            ctx->img, tx, ty, tw, th,
            ctx->qstep_y, ctx->qstep_c, ctx->levels, ctx->wavelet_type,
            slab, &ctx->tile_bufs[idx], &ctx->tile_sizes[idx]);
        if (st != RWT_OK) {
            seq_atomic_set_first_err(&ctx->err, st);
            break;
        }
    }
    free(heap_slab);
    return RWT_SEQ_THREAD_RET_VAL;
}

#if RWT_SEQ_HAS_WIN32_TP
static VOID CALLBACK seq_encode_tp_work(PTP_CALLBACK_INSTANCE inst, PVOID context, PTP_WORK work) {
    (void)inst;
    (void)work;
    seq_encode_worker(context);
}
#endif

static rwt_status_t encode_frame_tiles(
    const rwt_image_t *img,
    const rwt_encode_opts_t *opts,
    uint32_t tiles_x,
    uint32_t total_tiles,
    uint8_t ***out_bufs,
    uint32_t **out_sizes)
{
    uint16_t qstep_y = 1, qstep_c = 1;
    rwt_internal_quality_to_qsteps(opts->quality, img->bit_depth, &qstep_y, &qstep_c);

    uint8_t **tile_bufs = (uint8_t **)calloc(total_tiles, sizeof(uint8_t *));
    uint32_t *tile_sizes = (uint32_t *)calloc(total_tiles, sizeof(uint32_t));
    if (!tile_bufs || !tile_sizes) {
        free(tile_bufs);
        free(tile_sizes);
        return RWT_ERR_OOM;
    }

    seq_encode_ctx_t ctx;
    ctx.img = img;
    ctx.tiles_x = tiles_x;
    ctx.tile_size = opts->tile_size;
    ctx.total_tiles = total_tiles;
    ctx.qstep_y = qstep_y;
    ctx.qstep_c = qstep_c;
    ctx.levels = opts->wavelet_levels;
    ctx.wavelet_type = opts->wavelet_type;
    ctx.tile_bufs = tile_bufs;
    ctx.tile_sizes = tile_sizes;
    ctx.next_idx = 0;
    ctx.err = RWT_OK;

    uint32_t nthreads = rwt_internal_select_threads(opts->threads, total_tiles);
    if (nthreads <= 1) {
        seq_encode_worker(&ctx);
    }
#if RWT_SEQ_HAS_GCD
    else if (opts->threads == 0) {
        seq_encode_ctx_t *pctx = &ctx;
        size_t elem_scale = (img->bit_depth > 8) ? 2u : 1u;
        size_t need_elems = (size_t)opts->tile_size * (size_t)opts->tile_size * ((size_t)img->channels + 1) * elem_scale;
        dispatch_apply(total_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx_s) {
            uint32_t idx = (uint32_t)idx_s;
            if (seq_atomic_load_err(&pctx->err) != RWT_OK) return;
            int16_t *heap_slab = NULL;
            int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
                ? rwt_internal_tls_slab()
                : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
            if (!slab) {
                seq_atomic_set_first_err(&pctx->err, RWT_ERR_OOM);
                return;
            }
            uint32_t gy = idx / pctx->tiles_x;
            uint32_t gx = idx % pctx->tiles_x;
            uint32_t tx = gx * pctx->tile_size;
            uint32_t ty = gy * pctx->tile_size;
            uint32_t tw = pctx->img->width - tx;
            uint32_t th = pctx->img->height - ty;
            if (tw > pctx->tile_size) tw = pctx->tile_size;
            if (th > pctx->tile_size) th = pctx->tile_size;
            rwt_status_t st = rwt_internal_encode_tile(
                pctx->img, tx, ty, tw, th,
                pctx->qstep_y, pctx->qstep_c, pctx->levels, pctx->wavelet_type,
                slab, &pctx->tile_bufs[idx], &pctx->tile_sizes[idx]);
            free(heap_slab);
            if (st != RWT_OK) seq_atomic_set_first_err(&pctx->err, st);
        });
    }
#elif RWT_SEQ_HAS_WIN32_TP
    else if (opts->threads == 0) {
        PTP_WORK work = CreateThreadpoolWork(seq_encode_tp_work, &ctx, NULL);
        if (!work) {
            seq_encode_worker(&ctx);
        } else {
            for (uint32_t i = 1; i < nthreads; i++) {
                SubmitThreadpoolWork(work);
            }
            seq_encode_worker(&ctx);
            WaitForThreadpoolWorkCallbacks(work, FALSE);
            CloseThreadpoolWork(work);
        }
    }
#endif
    else {
        uint32_t spawn = nthreads - 1u;
        rwt_seq_thread_t *threads = (rwt_seq_thread_t *)malloc(spawn * sizeof(rwt_seq_thread_t));
        if (!threads) {
            ctx.err = RWT_ERR_OOM;
        } else {
            uint32_t created = 0;
            for (uint32_t i = 0; i < spawn; i++) {
                if (seq_thread_create(&threads[created], seq_encode_worker, &ctx) == 0) {
                    created++;
                } else {
                    break;
                }
            }
            seq_encode_worker(&ctx);
            for (uint32_t i = 0; i < created; i++) seq_thread_join(threads[i]);
            free(threads);
        }
    }

    if (ctx.err != RWT_OK) {
        for (uint32_t i = 0; i < total_tiles; i++) free(tile_bufs[i]);
        free(tile_bufs);
        free(tile_sizes);
        return ctx.err;
    }

    *out_bufs = tile_bufs;
    *out_sizes = tile_sizes;
    return RWT_OK;
}

static rwt_encode_opts_t normalize_encode_opts(const rwt_encode_opts_t *in) {
    rwt_encode_opts_t o = in ? *in : rwt_default_encode_opts();
    if (o.tile_size < 64) o.tile_size = 64;
    if (o.tile_size > 512) o.tile_size = 512;
    if (o.wavelet_levels < 1) o.wavelet_levels = 1;
    if (o.wavelet_levels > 5) o.wavelet_levels = 5;
    if (o.quality < 1) o.quality = 1;
    if (o.quality >= 100) {
        o.quality = 100;
        o.wavelet_type = RWT_WAVELET_53;
    }
    return o;
}

/* Build a 36-byte 16-byte-aligned scalar u32 RWT_META_TENSOR ("label") payload. */
static uint8_t *build_label_tensor(uint32_t label_id, uint32_t *out_size) {
    const uint32_t total = 36u; /* header(16) + "label"(5) + pad(11) = 32 (align16) + u32(4) */
    uint8_t *p = (uint8_t *)calloc(1, total);
    if (!p) return NULL;
    p[0] = RWT_TENSOR_MAGIC_0;
    p[1] = RWT_TENSOR_MAGIC_1;
    p[2] = RWT_TENSOR_MAGIC_2;
    p[3] = RWT_TENSOR_MAGIC_3;
    p[4] = RWT_TENSOR_DTYPE_U32;
    p[5] = 0; /* ndim = 0 (scalar) */
    put_u16_le(p + 6, 5u);
    put_u64_le(p + 8, 32ull);
    memcpy(p + 16, "label", 5);
    put_u32_le(p + 32, label_id);
    *out_size = total;
    return p;
}

/* === Public API: rwt_seq_encode === */

rwt_status_t rwt_seq_encode(
    const rwt_seq_frame_input_t *frames,
    uint32_t frame_count,
    const rwt_encode_opts_t *default_opts,
    uint32_t seq_flags,
    uint32_t fps_num,
    uint32_t fps_den,
    uint8_t **out_buf,
    size_t *out_size)
{
    if (!frames || frame_count == 0 || frame_count >= 0x80000000u || !out_buf || !out_size) {
        return RWT_ERR_INVALID_ARG;
    }
    if (fps_den == 0) {
        if (fps_num == 0) fps_den = 1;
        else return RWT_ERR_INVALID_ARG;
    }

    rwt_encode_opts_t *fopts = (rwt_encode_opts_t *)calloc(frame_count, sizeof(rwt_encode_opts_t));
    rwt_seq_frame_desc_t *descs = (rwt_seq_frame_desc_t *)calloc(frame_count, sizeof(rwt_seq_frame_desc_t));
    rwt_seq_frame_entry_t *entries = (rwt_seq_frame_entry_t *)calloc(frame_count, sizeof(rwt_seq_frame_entry_t));
    uint32_t *tiles_x_arr = (uint32_t *)calloc(frame_count, sizeof(uint32_t));
    uint32_t *tiles_y_arr = (uint32_t *)calloc(frame_count, sizeof(uint32_t));
    uint32_t *ntiles_arr = (uint32_t *)calloc(frame_count, sizeof(uint32_t));
    if (!fopts || !descs || !entries || !tiles_x_arr || !tiles_y_arr || !ntiles_arr) {
        free(fopts); free(descs); free(entries);
        free(tiles_x_arr); free(tiles_y_arr); free(ntiles_arr);
        return RWT_ERR_OOM;
    }

    bool heterogeneous = (seq_flags & RWT_SEQ_FLAG_HETEROGENEOUS) != 0;
    bool dedup_enabled = (seq_flags & RWT_SEQ_FLAG_DEDUP_TILES) != 0;
    bool unordered = (seq_flags & RWT_SEQ_FLAG_UNORDERED) != 0;
    uint64_t total_tile_edges = 0;
    uint64_t total_meta_count = 0;

    for (uint32_t k = 0; k < frame_count; k++) {
        const rwt_image_t *img = &frames[k].image;
        if (!img->data || img->width == 0 || img->height == 0 ||
            !rwt_internal_format_supported(img->channels, img->bit_depth, img->is_float)) {
            free(fopts); free(descs); free(entries);
            free(tiles_x_arr); free(tiles_y_arr); free(ntiles_arr);
            return RWT_ERR_INVALID_ARG;
        }
        if (frames[k].aux_count > 0 && !frames[k].aux_chunks) {
            free(fopts); free(descs); free(entries);
            free(tiles_x_arr); free(tiles_y_arr); free(ntiles_arr);
            return RWT_ERR_INVALID_ARG;
        }
        bool has_label = unordered || (frames[k].label_id != 0);
        uint64_t frame_meta = (has_label ? 1ull : 0ull) + (uint64_t)frames[k].aux_count;
        if (frame_meta > 0) {
            if (frame_meta > 0xFFFFFFFFull || total_meta_count > 0x7FFFFFFFull - frame_meta) {
                free(fopts); free(descs); free(entries);
                free(tiles_x_arr); free(tiles_y_arr); free(ntiles_arr);
                return RWT_ERR_INVALID_ARG;
            }
            total_meta_count += frame_meta;
            heterogeneous = true;
        }
        for (uint32_t a = 0; a < frames[k].aux_count; a++) {
            const rwt_aux_chunk_t *ac = &frames[k].aux_chunks[a];
            if ((ac->size > 0 && !ac->data) ||
                ac->chunk_type == RWT_CHUNK_ROOT ||
                ac->chunk_type == RWT_CHUNK_TILE ||
                ac->chunk_type == RWT_CHUNK_SEQ ||
                ac->edge_type == RWT_EDGE_TILE_GRID ||
                ac->edge_type == RWT_EDGE_SEQ) {
                free(fopts); free(descs); free(entries);
                free(tiles_x_arr); free(tiles_y_arr); free(ntiles_arr);
                return RWT_ERR_INVALID_ARG;
            }
        }
        const rwt_encode_opts_t *src_opts = frames[k].opts ? frames[k].opts : default_opts;
        if (src_opts && src_opts->wavelet_type > RWT_WAVELET_97) {
            free(fopts); free(descs); free(entries);
            free(tiles_x_arr); free(tiles_y_arr); free(ntiles_arr);
            return RWT_ERR_INVALID_ARG;
        }
        fopts[k] = normalize_encode_opts(src_opts);

        if (!rwt_internal_calc_tiles_and_bytes(
                img->width, img->height, fopts[k].tile_size,
                img->channels, img->bit_depth,
                &tiles_x_arr[k], &tiles_y_arr[k], &ntiles_arr[k], NULL)) {
            free(fopts); free(descs); free(entries);
            free(tiles_x_arr); free(tiles_y_arr); free(ntiles_arr);
            return RWT_ERR_INVALID_ARG;
        }
        total_tile_edges += ntiles_arr[k];
        if (total_tile_edges > 0x7FFFFFFFull) {
            free(fopts); free(descs); free(entries);
            free(tiles_x_arr); free(tiles_y_arr); free(ntiles_arr);
            return RWT_ERR_INVALID_ARG;
        }

        uint16_t fflags = (uint16_t)(((fopts[k].quality >= 100) ? RWT_FLAG_LOSSLESS : 0u) |
                                     (img->is_float ? RWT_FLAG_FLOAT : 0u));
        descs[k].width = img->width;
        descs[k].height = img->height;
        descs[k].tile_size = fopts[k].tile_size;
        descs[k].flags = fflags;
        descs[k].channels = img->channels;
        descs[k].bit_depth = img->bit_depth;
        descs[k].wavelet_type = fopts[k].wavelet_type;
        descs[k].wavelet_levels = fopts[k].wavelet_levels;
        descs[k].quality = fopts[k].quality;
        descs[k].meta_first_edge = 0xFFFFFFFFu;
        descs[k].meta_edge_count = 0;

        if (k > 0) {
            if (descs[k].width != descs[0].width ||
                descs[k].height != descs[0].height ||
                descs[k].tile_size != descs[0].tile_size ||
                descs[k].flags != descs[0].flags ||
                descs[k].channels != descs[0].channels ||
                descs[k].bit_depth != descs[0].bit_depth ||
                descs[k].wavelet_type != descs[0].wavelet_type ||
                descs[k].wavelet_levels != descs[0].wavelet_levels ||
                descs[k].quality != descs[0].quality) {
                heterogeneous = true;
            }
        }
    }

    if (heterogeneous) seq_flags |= RWT_SEQ_FLAG_HETEROGENEOUS;

    uint64_t max_chunks64 = total_tile_edges + total_meta_count + 1ull;
    uint64_t total_edges64 = total_tile_edges + total_meta_count + 1ull;
    if (max_chunks64 > 0xFFFFFFFFull || total_edges64 > 0xFFFFFFFFull) {
        free(fopts); free(descs); free(entries);
        free(tiles_x_arr); free(tiles_y_arr); free(ntiles_arr);
        return RWT_ERR_INVALID_ARG;
    }
    uint32_t max_chunks = (uint32_t)max_chunks64;
    uint32_t total_edges = (uint32_t)total_edges64;

    rwt_chunk_input_t *chunks = (rwt_chunk_input_t *)calloc(max_chunks, sizeof(rwt_chunk_input_t));
    rwt_dag_edge_t *edges = (rwt_dag_edge_t *)calloc(total_edges, sizeof(rwt_dag_edge_t));
    uint8_t **owned_bufs = (uint8_t **)calloc(max_chunks, sizeof(uint8_t *));
    seq_dedup_table_t dedup = {NULL, 0, 0};

    rwt_status_t st = RWT_OK;
    uint32_t chunk_count = 0;
    uint32_t owned_count = 0;
    uint32_t edge_cursor = 0;
    uint8_t *seq_payload = NULL;
    uint32_t desc_count = 0;
    uint64_t entries_off = 0;
    uint64_t descs_off = 0;
    uint64_t seq_bytes = 0;
    uint64_t total_dur = 0;
    uint32_t seq_cid = 0;

    if (!chunks || !edges || !owned_bufs) {
        st = RWT_ERR_OOM;
        goto cleanup;
    }
    if (dedup_enabled) {
        if (!dedup_init(&dedup, (size_t)total_tile_edges + 16u)) {
            st = RWT_ERR_OOM;
            goto cleanup;
        }
    }

    /* Encode each frame's tiles and populate chunks + tile-grid edges. */
    for (uint32_t k = 0; k < frame_count; k++) {
        const rwt_image_t *img = &frames[k].image;
        uint32_t tx = tiles_x_arr[k];
        uint32_t ty = tiles_y_arr[k];
        uint32_t ntiles = ntiles_arr[k];

        uint8_t **tile_bufs = NULL;
        uint32_t *tile_sizes = NULL;
        st = encode_frame_tiles(img, &fopts[k], tx, ntiles, &tile_bufs, &tile_sizes);
        if (st != RWT_OK) goto cleanup;

        uint32_t root_id = (k == 0) ? RWT_CHUNK_ROOT : (0x80000000u + k);
        uint32_t first_edge = edge_cursor;
        uint32_t f_flags = RWT_FRAME_FLAG_INTRA;

        entries[k].root_chunk_id = root_id;
        entries[k].first_edge_idx = first_edge;
        entries[k].pts_ticks = frames[k].pts_ticks;
        entries[k].edge_count = ntiles;

        if (k == 0) {
            /* Frame 0 MUST occupy chunks[0..ntiles_0-1] in row-major order for v1 backward compat. */
            for (uint32_t i = 0; i < ntiles; i++) {
                uint32_t cid = chunk_count + 1u;
                chunks[chunk_count].chunk_id = cid;
                chunks[chunk_count].chunk_type = RWT_CHUNK_TILE;
                chunks[chunk_count].flags = 0;
                chunks[chunk_count].data = tile_bufs[i];
                chunks[chunk_count].size = tile_sizes[i];
                chunk_count++;
                owned_bufs[owned_count++] = tile_bufs[i];

                if (dedup_enabled) {
                    uint64_t h = hash_tile_key(img->channels, img->bit_depth, img->is_float, tile_bufs[i], tile_sizes[i]);
                    if (!dedup_insert(&dedup, h, cid, img->channels, img->bit_depth, img->is_float, tile_bufs[i], tile_sizes[i])) {
                        for (uint32_t j = i + 1; j < ntiles; j++) free(tile_bufs[j]);
                        free(tile_bufs);
                        free(tile_sizes);
                        st = RWT_ERR_OOM;
                        goto cleanup;
                    }
                }

                edges[first_edge + i].src_chunk_id = RWT_CHUNK_ROOT;
                edges[first_edge + i].dst_chunk_id = cid;
                edges[first_edge + i].edge_type = RWT_EDGE_TILE_GRID;
                edges[first_edge + i].param = (uint16_t)(i & 0xFFFFu);
            }
        } else {
            /* Frame k >= 1: emit unique tile chunks in 2D Hilbert order while keeping edges row-major. */
            uint32_t *order = NULL;
            if (ntiles > 1) {
                seq_hilbert_item_t *items = (seq_hilbert_item_t *)malloc((size_t)ntiles * sizeof(seq_hilbert_item_t));
                order = (uint32_t *)malloc((size_t)ntiles * sizeof(uint32_t));
                if (items && order) {
                    uint32_t m = (tx > ty) ? tx : ty;
                    uint32_t hdim = 1;
                    while (hdim < m && hdim < SEQ_HILBERT_MAX_DIM) hdim <<= 1;
                    for (uint32_t i = 0; i < ntiles; i++) {
                        items[i].idx = i;
                        items[i].key = seq_hilbert_xy2d(hdim, i % tx, i / tx);
                    }
                    qsort(items, (size_t)ntiles, sizeof(seq_hilbert_item_t), cmp_seq_hilbert);
                    for (uint32_t i = 0; i < ntiles; i++) order[i] = items[i].idx;
                } else {
                    free(order);
                    order = NULL;
                }
                free(items);
            }

            for (uint32_t oi = 0; oi < ntiles; oi++) {
                uint32_t i = order ? order[oi] : oi;
                uint32_t cid = 0;
                if (dedup_enabled) {
                    uint64_t h = hash_tile_key(img->channels, img->bit_depth, img->is_float, tile_bufs[i], tile_sizes[i]);
                    cid = dedup_find(&dedup, h, img->channels, img->bit_depth, img->is_float, tile_bufs[i], tile_sizes[i]);
                    if (cid != 0) {
                        free(tile_bufs[i]);
                        tile_bufs[i] = NULL;
                        f_flags |= RWT_FRAME_FLAG_SHARED_TILES;
                    } else {
                        cid = chunk_count + 1u;
                        chunks[chunk_count].chunk_id = cid;
                        chunks[chunk_count].chunk_type = RWT_CHUNK_TILE;
                        chunks[chunk_count].flags = 0;
                        chunks[chunk_count].data = tile_bufs[i];
                        chunks[chunk_count].size = tile_sizes[i];
                        chunk_count++;
                        owned_bufs[owned_count++] = tile_bufs[i];
                        tile_bufs[i] = NULL;
                        if (!dedup_insert(&dedup, h, cid, img->channels, img->bit_depth, img->is_float, chunks[chunk_count - 1].data, chunks[chunk_count - 1].size)) {
                            for (uint32_t j = 0; j < ntiles; j++) free(tile_bufs[j]);
                            free(order);
                            free(tile_bufs);
                            free(tile_sizes);
                            st = RWT_ERR_OOM;
                            goto cleanup;
                        }
                    }
                } else {
                    cid = chunk_count + 1u;
                    chunks[chunk_count].chunk_id = cid;
                    chunks[chunk_count].chunk_type = RWT_CHUNK_TILE;
                    chunks[chunk_count].flags = 0;
                    chunks[chunk_count].data = tile_bufs[i];
                    chunks[chunk_count].size = tile_sizes[i];
                    chunk_count++;
                    owned_bufs[owned_count++] = tile_bufs[i];
                    tile_bufs[i] = NULL;
                }

                edges[first_edge + i].src_chunk_id = root_id;
                edges[first_edge + i].dst_chunk_id = cid;
                edges[first_edge + i].edge_type = RWT_EDGE_TILE_GRID;
                edges[first_edge + i].param = (uint16_t)(i & 0xFFFFu);
            }
            free(order);
        }

        entries[k].frame_flags = f_flags;
        edge_cursor += ntiles;
        free(tile_bufs);
        free(tile_sizes);
    }

    /* Attach per-frame scalar RWT_META_TENSOR ("label") and user-supplied aux chunks. */
    for (uint32_t k = 0; k < frame_count; k++) {
        bool has_label = unordered || (frames[k].label_id != 0);
        if (!has_label && frames[k].aux_count == 0) continue;

        descs[k].meta_first_edge = edge_cursor;
        uint32_t added = 0;

        if (has_label) {
            uint32_t tsz = 0;
            uint8_t *tbuf = build_label_tensor(frames[k].label_id, &tsz);
            if (!tbuf) {
                st = RWT_ERR_OOM;
                goto cleanup;
            }
            uint32_t cid = chunk_count + 1u;
            chunks[chunk_count].chunk_id = cid;
            chunks[chunk_count].chunk_type = RWT_CHUNK_META;
            chunks[chunk_count].flags = 0;
            chunks[chunk_count].data = tbuf;
            chunks[chunk_count].size = tsz;
            chunk_count++;
            owned_bufs[owned_count++] = tbuf;

            edges[edge_cursor].src_chunk_id = entries[k].root_chunk_id;
            edges[edge_cursor].dst_chunk_id = cid;
            edges[edge_cursor].edge_type = RWT_EDGE_META;
            edges[edge_cursor].param = RWT_META_TENSOR;
            edge_cursor++;
            added++;
        }

        for (uint32_t a = 0; a < frames[k].aux_count; a++) {
            const rwt_aux_chunk_t *ac = &frames[k].aux_chunks[a];
            uint32_t cid = chunk_count + 1u;
            chunks[chunk_count].chunk_id = cid;
            chunks[chunk_count].chunk_type = ac->chunk_type;
            chunks[chunk_count].flags = 0;
            chunks[chunk_count].data = ac->data;
            chunks[chunk_count].size = ac->size;
            chunk_count++;

            edges[edge_cursor].src_chunk_id = entries[k].root_chunk_id;
            edges[edge_cursor].dst_chunk_id = cid;
            edges[edge_cursor].edge_type = ac->edge_type;
            edges[edge_cursor].param = ac->param;
            edge_cursor++;
            added++;
        }

        descs[k].meta_edge_count = added;
        entries[k].frame_flags |= RWT_FRAME_FLAG_HAS_META;
    }

    /* Serialize SEQ1 chunk payload (header 64B + entries 24B*N + optional descs 32B*N). */
    desc_count = heterogeneous ? frame_count : 0u;
    entries_off = RWT_SEQ_HEADER_SIZE;
    descs_off = (desc_count > 0) ? (entries_off + (uint64_t)frame_count * RWT_SEQ_FRAME_ENTRY_SIZE) : 0ull;
    seq_bytes = entries_off + (uint64_t)frame_count * RWT_SEQ_FRAME_ENTRY_SIZE +
                (uint64_t)desc_count * RWT_SEQ_FRAME_DESC_SIZE;
    if (seq_bytes > 0xFFFFFFFFull) {
        st = RWT_ERR_INVALID_ARG;
        goto cleanup;
    }

    seq_payload = (uint8_t *)calloc(1, (size_t)seq_bytes);
    if (!seq_payload) {
        st = RWT_ERR_OOM;
        goto cleanup;
    }

    seq_payload[0] = RWT_SEQ_MAGIC_0;
    seq_payload[1] = RWT_SEQ_MAGIC_1;
    seq_payload[2] = RWT_SEQ_MAGIC_2;
    seq_payload[3] = RWT_SEQ_MAGIC_3;
    put_u16_le(seq_payload + 4, RWT_SEQ_VERSION);
    put_u16_le(seq_payload + 6, (uint16_t)(seq_flags & 0xFFFFu));
    put_u32_le(seq_payload + 8, frame_count);
    put_u32_le(seq_payload + 12, fps_num);
    put_u32_le(seq_payload + 16, fps_den);
    put_u32_le(seq_payload + 20, (fps_num > 0) ? fps_num : 0u);
    put_u32_le(seq_payload + 24, desc_count);
    put_u32_le(seq_payload + 28, 0u);
    put_u64_le(seq_payload + 32, entries_off);
    put_u64_le(seq_payload + 40, descs_off);
    total_dur = (!unordered && fps_num > 0 && frame_count > 0)
        ? (entries[frame_count - 1].pts_ticks + (uint64_t)fps_den)
        : 0ull;
    put_u64_le(seq_payload + 48, total_dur);
    put_u32_le(seq_payload + 56, rwt_crc32(seq_payload, 56));
    put_u32_le(seq_payload + 60, 0u);

    for (uint32_t k = 0; k < frame_count; k++) {
        uint8_t *ep = seq_payload + (size_t)entries_off + (size_t)k * RWT_SEQ_FRAME_ENTRY_SIZE;
        put_u32_le(ep + 0, entries[k].root_chunk_id);
        put_u32_le(ep + 4, entries[k].first_edge_idx);
        put_u64_le(ep + 8, entries[k].pts_ticks);
        put_u32_le(ep + 16, entries[k].edge_count);
        put_u32_le(ep + 20, entries[k].frame_flags);
    }

    if (desc_count > 0) {
        for (uint32_t k = 0; k < frame_count; k++) {
            uint8_t *dp = seq_payload + (size_t)descs_off + (size_t)k * RWT_SEQ_FRAME_DESC_SIZE;
            put_u32_le(dp + 0, descs[k].width);
            put_u32_le(dp + 4, descs[k].height);
            put_u16_le(dp + 8, descs[k].tile_size);
            put_u16_le(dp + 10, descs[k].flags);
            dp[12] = descs[k].channels;
            dp[13] = descs[k].bit_depth;
            dp[14] = descs[k].wavelet_type;
            dp[15] = descs[k].wavelet_levels;
            dp[16] = descs[k].quality;
            dp[17] = 0; dp[18] = 0; dp[19] = 0;
            put_u32_le(dp + 20, descs[k].meta_first_edge);
            put_u32_le(dp + 24, descs[k].meta_edge_count);
            put_u32_le(dp + 28, 0u);
        }
    }

    seq_cid = chunk_count + 1u;
    chunks[chunk_count].chunk_id = seq_cid;
    chunks[chunk_count].chunk_type = RWT_CHUNK_SEQ;
    chunks[chunk_count].flags = 0;
    chunks[chunk_count].data = seq_payload;
    chunks[chunk_count].size = (uint32_t)seq_bytes;
    chunk_count++;

    edges[edge_cursor].src_chunk_id = RWT_CHUNK_ROOT;
    edges[edge_cursor].dst_chunk_id = seq_cid;
    edges[edge_cursor].edge_type = RWT_EDGE_SEQ;
    edges[edge_cursor].param = 0;
    edge_cursor++;

    rwt_info_t info;
    memset(&info, 0, sizeof(info));
    info.width = descs[0].width;
    info.height = descs[0].height;
    info.tile_size = descs[0].tile_size;
    info.channels = descs[0].channels;
    info.bit_depth = descs[0].bit_depth;
    info.wavelet_type = descs[0].wavelet_type;
    info.wavelet_levels = descs[0].wavelet_levels;
    info.quality = descs[0].quality;
    info.flags = (uint16_t)(descs[0].flags | RWT_FLAG_HAS_SEQ);
    info.chunk_count = chunk_count;
    info.edge_count = edge_cursor;

    st = rwt_container_pack(&info, chunks, chunk_count, edges, edge_cursor, out_buf, out_size);

cleanup:
    dedup_free(&dedup);
    free(seq_payload);
    if (owned_bufs) {
        for (uint32_t i = 0; i < owned_count; i++) free(owned_bufs[i]);
        free(owned_bufs);
    }
    free(chunks);
    free(edges);
    free(fopts);
    free(descs);
    free(entries);
    free(tiles_x_arr);
    free(tiles_y_arr);
    free(ntiles_arr);
    return st;
}

/* === Zero-Copy O(1) View & Frame Access === */

static bool find_chunk_index_by_id(
    const rwt_seq_view_t *view,
    uint32_t chunk_id,
    uint32_t *out_idx)
{
    if (chunk_id >= 1u && chunk_id <= view->info.chunk_count) {
        uint32_t idx = chunk_id - 1u;
        const uint8_t *ce = view->base + view->chunk_table_off + (size_t)idx * RWT_CHUNK_ENTRY_SIZE;
        if (get_u32_le(ce + 0) == chunk_id) {
            *out_idx = idx;
            return true;
        }
    }
    for (uint32_t c = 0; c < view->info.chunk_count; c++) {
        const uint8_t *ce = view->base + view->chunk_table_off + (size_t)c * RWT_CHUNK_ENTRY_SIZE;
        if (get_u32_le(ce + 0) == chunk_id) {
            *out_idx = c;
            return true;
        }
    }
    return false;
}

typedef struct {
    uint32_t chunk_id;
    uint32_t idx;
} seq_chunk_id_map_t;

static int cmp_seq_chunk_id_map(const void *a, const void *b) {
    const seq_chunk_id_map_t *ma = (const seq_chunk_id_map_t *)a;
    const seq_chunk_id_map_t *mb = (const seq_chunk_id_map_t *)b;
    if (ma->chunk_id != mb->chunk_id) {
        return (ma->chunk_id > mb->chunk_id) ? 1 : -1;
    }
    return (ma->idx > mb->idx) - (ma->idx < mb->idx);
}

static bool seq_bsearch_chunk_id(
    const seq_chunk_id_map_t *map,
    uint32_t count,
    uint32_t chunk_id,
    uint32_t *out_idx)
{
    uint32_t lo = 0, hi = count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        if (map[mid].chunk_id < chunk_id) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo < count && map[lo].chunk_id == chunk_id) {
        *out_idx = map[lo].idx;
        return true;
    }
    return false;
}

static const uint8_t *find_chunk_entry_by_id(
    const rwt_seq_view_t *view,
    uint32_t chunk_id)
{
    uint32_t idx = 0;
    if (!find_chunk_index_by_id(view, chunk_id, &idx)) return NULL;
    return view->base + view->chunk_table_off + (size_t)idx * RWT_CHUNK_ENTRY_SIZE;
}

rwt_status_t rwt_seq_open(
    const uint8_t *buf,
    size_t size,
    rwt_seq_view_t *out_view)
{
    if (!buf || !out_view) return RWT_ERR_INVALID_ARG;
    memset(out_view, 0, sizeof(*out_view));

    if (size < RWT_HEADER_SIZE) return RWT_ERR_CORRUPT;
    if (buf[0] != RWT_MAGIC_0 || buf[1] != RWT_MAGIC_1 ||
        buf[2] != RWT_MAGIC_2 || buf[3] != RWT_MAGIC_3) {
        return RWT_ERR_BAD_MAGIC;
    }
    if (get_u16_le(buf + 4) != RWT_VERSION) return RWT_ERR_UNSUPPORTED;
    if (rwt_crc32(buf, 56) != get_u32_le(buf + 56)) return RWT_ERR_CRC_MISMATCH;

    rwt_info_t info;
    memset(&info, 0, sizeof(info));
    info.flags = get_u16_le(buf + 6);
    info.width = get_u32_le(buf + 8);
    info.height = get_u32_le(buf + 12);
    info.tile_size = get_u16_le(buf + 16);
    info.channels = buf[18];
    info.bit_depth = buf[19];
    info.wavelet_type = buf[20];
    info.wavelet_levels = buf[21];
    info.quality = buf[22];
    info.chunk_count = get_u32_le(buf + 24);
    info.edge_count = get_u32_le(buf + 28);

    if ((info.flags & RWT_FLAG_HAS_SEQ) == 0) return RWT_ERR_UNSUPPORTED;

    uint64_t chunk_off = get_u64_le(buf + 32);
    uint64_t edge_off = get_u64_le(buf + 40);
    uint64_t chunk_bytes = (uint64_t)info.chunk_count * RWT_CHUNK_ENTRY_SIZE;
    uint64_t edge_bytes = (uint64_t)info.edge_count * RWT_EDGE_ENTRY_SIZE;
    if (chunk_off > size || chunk_bytes > size - chunk_off) return RWT_ERR_CORRUPT;
    if (edge_off > size || edge_bytes > size - edge_off) return RWT_ERR_CORRUPT;

    rwt_seq_view_t v;
    memset(&v, 0, sizeof(v));
    v.base = buf;
    v.total_size = size;
    v.info = info;
    v.chunk_table_off = chunk_off;
    v.edge_table_off = edge_off;

    /* Find exactly one RWT_EDGE_SEQ (src=0, edge_type=6, param=0) per SEQ_SPEC §2.1. */
    uint32_t seq_dst_id = 0;
    uint32_t seq_edge_matches = 0;
    for (uint32_t e = info.edge_count; e > 0; e--) {
        const uint8_t *ee = buf + edge_off + (size_t)(e - 1u) * RWT_EDGE_ENTRY_SIZE;
        if (get_u16_le(ee + 8) == RWT_EDGE_SEQ) {
            if (get_u32_le(ee + 0) != RWT_CHUNK_ROOT || get_u16_le(ee + 10) != 0) {
                return RWT_ERR_CORRUPT;
            }
            seq_dst_id = get_u32_le(ee + 4);
            seq_edge_matches++;
        }
    }
    if (seq_edge_matches != 1u) return RWT_ERR_CORRUPT;

    const uint8_t *seq_ce = find_chunk_entry_by_id(&v, seq_dst_id);
    if (!seq_ce || get_u16_le(seq_ce + 4) != RWT_CHUNK_SEQ) return RWT_ERR_CORRUPT;

    uint64_t poff = get_u64_le(seq_ce + 8);
    uint32_t psz = get_u32_le(seq_ce + 16);
    uint32_t pcrc = get_u32_le(seq_ce + 20);
    if (poff > size || psz > size - poff) return RWT_ERR_CORRUPT;
    if (psz < RWT_SEQ_HEADER_SIZE) return RWT_ERR_CORRUPT;

    const uint8_t *sp = buf + poff;
    if (rwt_crc32(sp, psz) != pcrc) return RWT_ERR_CRC_MISMATCH;

    if (sp[0] != RWT_SEQ_MAGIC_0 || sp[1] != RWT_SEQ_MAGIC_1 ||
        sp[2] != RWT_SEQ_MAGIC_2 || sp[3] != RWT_SEQ_MAGIC_3) {
        return RWT_ERR_BAD_MAGIC;
    }
    uint16_t ver = get_u16_le(sp + 4);
    if (ver != RWT_SEQ_VERSION) return RWT_ERR_UNSUPPORTED;
    uint32_t scrc = get_u32_le(sp + 56);
    if (rwt_crc32(sp, 56) != scrc) return RWT_ERR_CRC_MISMATCH;

    rwt_seq_header_t sh;
    memcpy(sh.magic, sp, 4);
    sh.version = ver;
    sh.seq_flags = get_u16_le(sp + 6);
    sh.frame_count = get_u32_le(sp + 8);
    sh.fps_num = get_u32_le(sp + 12);
    sh.fps_den = get_u32_le(sp + 16);
    sh.timescale = get_u32_le(sp + 20);
    sh.desc_count = get_u32_le(sp + 24);
    sh.reserved0 = get_u32_le(sp + 28);
    sh.entries_off = get_u64_le(sp + 32);
    sh.descs_off = get_u64_le(sp + 40);
    sh.total_duration = get_u64_le(sp + 48);
    sh.seq_crc32 = scrc;
    sh.reserved1 = get_u32_le(sp + 60);

    if (sh.frame_count == 0 || sh.fps_den == 0) return RWT_ERR_CORRUPT;
    if (sh.reserved0 != 0 || sh.reserved1 != 0) return RWT_ERR_CORRUPT;
    if (sh.desc_count != 0 && sh.desc_count != sh.frame_count) return RWT_ERR_CORRUPT;
    if ((sh.seq_flags & RWT_SEQ_FLAG_HETEROGENEOUS) && sh.desc_count != sh.frame_count) {
        return RWT_ERR_CORRUPT;
    }

    uint64_t entries_bytes = (uint64_t)sh.frame_count * RWT_SEQ_FRAME_ENTRY_SIZE;
    if (sh.entries_off < RWT_SEQ_HEADER_SIZE ||
        sh.entries_off > psz || entries_bytes > (uint64_t)psz - sh.entries_off) {
        return RWT_ERR_CORRUPT;
    }
    if (sh.desc_count > 0) {
        uint64_t descs_bytes = (uint64_t)sh.desc_count * RWT_SEQ_FRAME_DESC_SIZE;
        if (sh.descs_off < RWT_SEQ_HEADER_SIZE ||
            sh.descs_off > psz || descs_bytes > (uint64_t)psz - sh.descs_off) {
            return RWT_ERR_CORRUPT;
        }
        uint64_t entries_end = sh.entries_off + entries_bytes;
        uint64_t descs_end = sh.descs_off + descs_bytes;
        if (!(entries_end <= sh.descs_off || descs_end <= sh.entries_off)) {
            return RWT_ERR_CORRUPT;
        }
    }

    v.seq = sh;
    v.seq_payload = sp;
    v.seq_payload_size = psz;

    /* SEQ_SPEC §6.1: Verify no shared TILE chunk is referenced by frames with differing (channels, bit_depth, is_float). */
    if (sh.desc_count > 0 && info.chunk_count > 0) {
        const uint8_t *dp0 = sp + sh.descs_off;
        uint16_t fmt0 = (uint16_t)((1u << 15) |
                                   (((get_u16_le(dp0 + 10) & RWT_FLAG_FLOAT) ? 1u : 0u) << 14) |
                                   ((uint16_t)dp0[13] << 8) |
                                   (uint16_t)dp0[12]);
        bool mixed_fmt = false;
        for (uint32_t k = 1; k < sh.frame_count; k++) {
            const uint8_t *dpk = sp + sh.descs_off + (size_t)k * RWT_SEQ_FRAME_DESC_SIZE;
            uint16_t fmtk = (uint16_t)((1u << 15) |
                                       (((get_u16_le(dpk + 10) & RWT_FLAG_FLOAT) ? 1u : 0u) << 14) |
                                       ((uint16_t)dpk[13] << 8) |
                                       (uint16_t)dpk[12]);
            if (fmtk != fmt0) {
                mixed_fmt = true;
                break;
            }
        }
        if (mixed_fmt) {
            uint16_t *chunk_fmt = (uint16_t *)calloc(info.chunk_count, sizeof(uint16_t));
            if (!chunk_fmt) return RWT_ERR_OOM;

            bool seq_ids = true;
            for (uint32_t c = 0; c < info.chunk_count; c++) {
                const uint8_t *ce = buf + chunk_off + (size_t)c * RWT_CHUNK_ENTRY_SIZE;
                if (get_u32_le(ce + 0) != c + 1u) {
                    seq_ids = false;
                    break;
                }
            }

            seq_chunk_id_map_t *id_map = NULL;
            if (!seq_ids) {
                id_map = (seq_chunk_id_map_t *)malloc((size_t)info.chunk_count * sizeof(seq_chunk_id_map_t));
                if (!id_map) {
                    free(chunk_fmt);
                    return RWT_ERR_OOM;
                }
                for (uint32_t c = 0; c < info.chunk_count; c++) {
                    const uint8_t *ce = buf + chunk_off + (size_t)c * RWT_CHUNK_ENTRY_SIZE;
                    id_map[c].chunk_id = get_u32_le(ce + 0);
                    id_map[c].idx = c;
                }
                qsort(id_map, (size_t)info.chunk_count, sizeof(seq_chunk_id_map_t), cmp_seq_chunk_id_map);
            }

            uint64_t total_scanned_edges = 0;
            for (uint32_t k = 0; k < sh.frame_count; k++) {
                const uint8_t *epk = sp + sh.entries_off + (size_t)k * RWT_SEQ_FRAME_ENTRY_SIZE;
                const uint8_t *dpk = sp + sh.descs_off + (size_t)k * RWT_SEQ_FRAME_DESC_SIZE;
                uint32_t first_e = get_u32_le(epk + 4);
                uint32_t e_cnt = get_u32_le(epk + 16);
                if (first_e > info.edge_count || e_cnt > info.edge_count - first_e ||
                    e_cnt > (uint64_t)info.edge_count - total_scanned_edges) {
                    free(id_map);
                    free(chunk_fmt);
                    return RWT_ERR_CORRUPT;
                }
                total_scanned_edges += e_cnt;
                uint16_t fmtk = (uint16_t)((1u << 15) |
                                           (((get_u16_le(dpk + 10) & RWT_FLAG_FLOAT) ? 1u : 0u) << 14) |
                                           ((uint16_t)dpk[13] << 8) |
                                           (uint16_t)dpk[12]);
                for (uint32_t i = 0; i < e_cnt; i++) {
                    const uint8_t *ee = buf + edge_off + (size_t)(first_e + i) * RWT_EDGE_ENTRY_SIZE;
                    if (get_u16_le(ee + 8) == RWT_EDGE_TILE_GRID) {
                        uint32_t dst_id = get_u32_le(ee + 4);
                        uint32_t c_idx = 0;
                        bool found = false;
                        if (seq_ids) {
                            if (dst_id >= 1u && dst_id <= info.chunk_count) {
                                c_idx = dst_id - 1u;
                                found = true;
                            }
                        } else {
                            found = seq_bsearch_chunk_id(id_map, info.chunk_count, dst_id, &c_idx);
                        }
                        if (!found) {
                            free(id_map);
                            free(chunk_fmt);
                            return RWT_ERR_CORRUPT;
                        }
                        const uint8_t *ce = buf + chunk_off + (size_t)c_idx * RWT_CHUNK_ENTRY_SIZE;
                        if (get_u16_le(ce + 4) != RWT_CHUNK_TILE) {
                            free(id_map);
                            free(chunk_fmt);
                            return RWT_ERR_CORRUPT;
                        }
                        if (chunk_fmt[c_idx] == 0) {
                            chunk_fmt[c_idx] = fmtk;
                        } else if (chunk_fmt[c_idx] != fmtk) {
                            free(id_map);
                            free(chunk_fmt);
                            return RWT_ERR_CORRUPT;
                        }
                    }
                }
            }
            free(id_map);
            free(chunk_fmt);
        }
    }

    *out_view = v;
    return RWT_OK;
}

static rwt_status_t seq_read_frame_meta(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    rwt_seq_frame_entry_t *out_entry,
    rwt_seq_frame_desc_t *out_desc,
    uint32_t *out_tiles_x,
    uint32_t *out_tiles_y,
    uint32_t *out_total_tiles)
{
    if (!view || !view->base || !view->seq_payload) return RWT_ERR_INVALID_ARG;
    if (frame_idx >= view->seq.frame_count) return RWT_ERR_INVALID_ARG;

    const uint8_t *ep = view->seq_payload + view->seq.entries_off +
                        (size_t)frame_idx * RWT_SEQ_FRAME_ENTRY_SIZE;
    rwt_seq_frame_entry_t entry;
    entry.root_chunk_id = get_u32_le(ep + 0);
    entry.first_edge_idx = get_u32_le(ep + 4);
    entry.pts_ticks = get_u64_le(ep + 8);
    entry.edge_count = get_u32_le(ep + 16);
    entry.frame_flags = get_u32_le(ep + 20);

    rwt_seq_frame_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    if (view->seq.desc_count > 0) {
        const uint8_t *dp = view->seq_payload + view->seq.descs_off +
                            (size_t)frame_idx * RWT_SEQ_FRAME_DESC_SIZE;
        desc.width = get_u32_le(dp + 0);
        desc.height = get_u32_le(dp + 4);
        desc.tile_size = get_u16_le(dp + 8);
        desc.flags = get_u16_le(dp + 10);
        desc.channels = dp[12];
        desc.bit_depth = dp[13];
        desc.wavelet_type = dp[14];
        desc.wavelet_levels = dp[15];
        desc.quality = dp[16];
        desc.reserved0[0] = dp[17];
        desc.reserved0[1] = dp[18];
        desc.reserved0[2] = dp[19];
        desc.meta_first_edge = get_u32_le(dp + 20);
        desc.meta_edge_count = get_u32_le(dp + 24);
        desc.reserved1 = get_u32_le(dp + 28);
    } else {
        desc.width = view->info.width;
        desc.height = view->info.height;
        desc.tile_size = view->info.tile_size;
        desc.flags = (uint16_t)(view->info.flags & (RWT_FLAG_LOSSLESS | RWT_FLAG_FLOAT));
        desc.channels = view->info.channels;
        desc.bit_depth = view->info.bit_depth;
        desc.wavelet_type = view->info.wavelet_type;
        desc.wavelet_levels = view->info.wavelet_levels;
        desc.quality = view->info.quality;
        desc.meta_first_edge = 0xFFFFFFFFu;
        desc.meta_edge_count = 0;
    }

    uint8_t is_float = (desc.flags & RWT_FLAG_FLOAT) ? 1u : 0u;
    if (!rwt_internal_format_supported(desc.channels, desc.bit_depth, is_float)) {
        return RWT_ERR_UNSUPPORTED;
    }
    if (desc.wavelet_type > RWT_WAVELET_97 ||
        desc.wavelet_levels < 1 || desc.wavelet_levels > 5 ||
        desc.quality < 1 || desc.quality > 100 ||
        desc.reserved0[0] != 0 || desc.reserved0[1] != 0 || desc.reserved0[2] != 0 ||
        desc.reserved1 != 0) {
        return RWT_ERR_CORRUPT;
    }

    uint32_t tx = 0, ty = 0, total_tiles = 0;
    if (!rwt_internal_calc_tiles_and_bytes(
            desc.width, desc.height, desc.tile_size,
            desc.channels, desc.bit_depth,
            &tx, &ty, &total_tiles, NULL)) {
        return RWT_ERR_CORRUPT;
    }

    if (entry.first_edge_idx > view->info.edge_count ||
        entry.edge_count > view->info.edge_count - entry.first_edge_idx ||
        entry.edge_count != total_tiles) {
        return RWT_ERR_CORRUPT;
    }

    if (desc.meta_edge_count > 0) {
        if (desc.meta_first_edge > view->info.edge_count ||
            desc.meta_edge_count > view->info.edge_count - desc.meta_first_edge) {
            return RWT_ERR_CORRUPT;
        }
    }

    if (out_entry) *out_entry = entry;
    if (out_desc) *out_desc = desc;
    if (out_tiles_x) *out_tiles_x = tx;
    if (out_tiles_y) *out_tiles_y = ty;
    if (out_total_tiles) *out_total_tiles = total_tiles;
    return RWT_OK;
}

rwt_status_t rwt_seq_frame_info(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    rwt_seq_frame_desc_t *out_desc)
{
    if (!view || !out_desc) return RWT_ERR_INVALID_ARG;
    return seq_read_frame_meta(view, frame_idx, NULL, out_desc, NULL, NULL, NULL);
}

rwt_status_t rwt_seq_find_frame_meta(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    uint16_t edge_type,
    uint16_t param,
    const uint8_t **out_ptr,
    uint32_t *out_size)
{
    if (!view || !out_ptr || !out_size) return RWT_ERR_INVALID_ARG;

    rwt_seq_frame_entry_t entry;
    rwt_seq_frame_desc_t desc;
    rwt_status_t st = seq_read_frame_meta(view, frame_idx, &entry, &desc, NULL, NULL, NULL);
    if (st != RWT_OK) return st;

    if (desc.meta_edge_count == 0) return RWT_ERR_UNSUPPORTED;

    for (uint32_t i = desc.meta_edge_count; i > 0; i--) {
        uint32_t e_idx = desc.meta_first_edge + (i - 1u);
        const uint8_t *ee = view->base + view->edge_table_off + (size_t)e_idx * RWT_EDGE_ENTRY_SIZE;
        if (get_u32_le(ee + 0) == entry.root_chunk_id &&
            get_u16_le(ee + 8) == edge_type &&
            get_u16_le(ee + 10) == param) {
            uint32_t dst_id = get_u32_le(ee + 4);
            const uint8_t *ce = find_chunk_entry_by_id(view, dst_id);
            if (!ce) return RWT_ERR_CORRUPT;
            uint64_t poff = get_u64_le(ce + 8);
            uint32_t psz = get_u32_le(ce + 16);
            uint32_t pcrc = get_u32_le(ce + 20);
            if (poff > view->total_size || psz > view->total_size - poff) return RWT_ERR_CORRUPT;
            if (rwt_crc32(view->base + poff, psz) != pcrc) return RWT_ERR_CRC_MISMATCH;
            *out_ptr = view->base + poff;
            *out_size = psz;
            return RWT_OK;
        }
    }
    return RWT_ERR_UNSUPPORTED;
}

static inline rwt_status_t seq_get_tile_chunk(
    const rwt_seq_view_t *view,
    const rwt_seq_frame_entry_t *entry,
    uint32_t tile_idx,
    bool verify_crc,
    const uint8_t **out_ptr,
    uint32_t *out_size)
{
    if (tile_idx >= entry->edge_count) return RWT_ERR_CORRUPT;
    uint32_t edge_idx = entry->first_edge_idx + tile_idx;
    const uint8_t *ee = view->base + view->edge_table_off + (size_t)edge_idx * RWT_EDGE_ENTRY_SIZE;
    if (get_u16_le(ee + 8) != RWT_EDGE_TILE_GRID ||
        get_u32_le(ee + 0) != entry->root_chunk_id) {
        return RWT_ERR_CORRUPT;
    }
    uint32_t dst_id = get_u32_le(ee + 4);
    const uint8_t *ce = find_chunk_entry_by_id(view, dst_id);
    if (!ce || get_u16_le(ce + 4) != RWT_CHUNK_TILE) return RWT_ERR_CORRUPT;

    uint64_t poff = get_u64_le(ce + 8);
    uint32_t psz = get_u32_le(ce + 16);
    if (poff > view->total_size || psz > view->total_size - poff) return RWT_ERR_CORRUPT;
    if (verify_crc) {
        uint32_t expected_crc = get_u32_le(ce + 20);
        if (rwt_crc32(view->base + poff, psz) != expected_crc) {
            return RWT_ERR_CRC_MISMATCH;
        }
    }
    *out_ptr = view->base + poff;
    *out_size = psz;
    return RWT_OK;
}

static bool seq_any_wavelet_tile_in_roi(
    const rwt_seq_view_t *view,
    const rwt_seq_frame_entry_t *entry,
    uint32_t tiles_x,
    uint32_t gx0, uint32_t gy0,
    uint32_t roi_tiles_x, uint32_t roi_tiles_y)
{
    for (uint32_t dy = 0; dy < roi_tiles_y; dy++) {
        for (uint32_t dx = 0; dx < roi_tiles_x; dx++) {
            uint32_t gidx = (gy0 + dy) * tiles_x + (gx0 + dx);
            const uint8_t *ptr = NULL;
            uint32_t sz = 0;
            if (seq_get_tile_chunk(view, entry, gidx, false, &ptr, &sz) == RWT_OK &&
                sz >= RWT_TILE_HEADER_SIZE) {
                if ((get_u16_le(ptr + 10) & RWT_TILE_FLAG_PALETTE) == 0) return true;
            }
        }
    }
    return false;
}

/* === Public API: rwt_seq_decode_region_into & rwt_seq_decode_frame === */

typedef struct {
    const rwt_seq_view_t *view;
    rwt_seq_frame_entry_t entry;
    rwt_seq_frame_desc_t desc;
    rwt_rect_t roi;
    uint8_t *dst_buf;
    size_t dst_row_bytes;
    bool tight_stride;
    bool verify_crc;
    uint32_t tiles_x;
    uint32_t gx0, gy0;
    uint32_t roi_tiles_x;
    uint32_t roi_total_tiles;
    uint32_t next_idx;
    char pad_err[64];
    rwt_status_t err;
} seq_roi_ctx_t;

static rwt_status_t seq_decode_roi_one_tile(
    const seq_roi_ctx_t *ctx,
    uint32_t local_idx,
    int16_t *slab,
    uint8_t *tile_pixels)
{
    uint32_t gy = ctx->gy0 + (local_idx / ctx->roi_tiles_x);
    uint32_t gx = ctx->gx0 + (local_idx % ctx->roi_tiles_x);
    uint32_t global_idx = gy * ctx->tiles_x + gx;

    uint32_t tile_size = ctx->desc.tile_size;
    uint32_t tx = gx * tile_size;
    uint32_t ty = gy * tile_size;
    uint32_t tw = ctx->desc.width - tx;
    uint32_t th = ctx->desc.height - ty;
    if (tw > tile_size) tw = tile_size;
    if (th > tile_size) th = tile_size;

    uint32_t rx0 = ctx->roi.x;
    uint32_t ry0 = ctx->roi.y;
    uint32_t rx1 = rx0 + ctx->roi.width;
    uint32_t ry1 = ry0 + ctx->roi.height;

    const uint8_t *ptr = NULL;
    uint32_t sz = 0;
    rwt_status_t st = seq_get_tile_chunk(ctx->view, &ctx->entry, global_idx, ctx->verify_crc, &ptr, &sz);
    if (st != RWT_OK) return st;

    uint8_t ch = ctx->desc.channels;
    uint8_t bd = ctx->desc.bit_depth;
    uint8_t is_float = (ctx->desc.flags & RWT_FLAG_FLOAT) ? 1u : 0u;
    size_t sample_bytes = (bd > 8) ? 2u : 1u;

    /* Fast zero-copy path: full tile strictly inside tightly-packed ROI buffer. */
    if (ctx->tight_stride && tx >= rx0 && ty >= ry0 && tx + tw <= rx1 && ty + th <= ry1) {
        rwt_image_t dst_img;
        dst_img.width = ctx->roi.width;
        dst_img.height = ctx->roi.height;
        dst_img.channels = ch;
        dst_img.bit_depth = bd;
        dst_img.data = ctx->dst_buf;
        dst_img.is_float = is_float;
        return rwt_internal_decode_tile(ptr, sz, &dst_img, tx - rx0, ty - ry0, tw, th, slab);
    }

    rwt_image_t tile_img;
    tile_img.width = tw;
    tile_img.height = th;
    tile_img.channels = ch;
    tile_img.bit_depth = bd;
    tile_img.data = tile_pixels;
    tile_img.is_float = is_float;
    st = rwt_internal_decode_tile(ptr, sz, &tile_img, 0, 0, tw, th, slab);
    if (st != RWT_OK) return st;

    uint32_t ix0 = (tx > rx0) ? tx : rx0;
    uint32_t iy0 = (ty > ry0) ? ty : ry0;
    uint32_t ix1 = (tx + tw < rx1) ? (tx + tw) : rx1;
    uint32_t iy1 = (ty + th < ry1) ? (ty + th) : ry1;
    if (ix0 < ix1 && iy0 < iy1) {
        size_t px_bytes = (size_t)ch * sample_bytes;
        size_t copy_bytes = (size_t)(ix1 - ix0) * px_bytes;
        size_t src_stride = (size_t)tw * px_bytes;
        size_t dst_stride = ctx->dst_row_bytes;
        for (uint32_t y = iy0; y < iy1; y++) {
            const uint8_t *src_row = tile_pixels + (size_t)(y - ty) * src_stride + (size_t)(ix0 - tx) * px_bytes;
            uint8_t *dst_row = ctx->dst_buf + (size_t)(y - ry0) * dst_stride + (size_t)(ix0 - rx0) * px_bytes;
            memcpy(dst_row, src_row, copy_bytes);
        }
    }
    return RWT_OK;
}

static RWT_SEQ_THREAD_RET seq_roi_worker(void *arg) {
    seq_roi_ctx_t *ctx = (seq_roi_ctx_t *)arg;
    uint8_t ch = ctx->desc.channels;
    size_t sample_bytes = (ctx->desc.bit_depth > 8) ? 2u : 1u;
    size_t max_npix = (size_t)ctx->desc.tile_size * (size_t)ctx->desc.tile_size;
    size_t need_elems = max_npix * ((size_t)ch + 1) * sample_bytes;
    size_t need_px = max_npix * (size_t)ch * sample_bytes;

    int16_t *heap_slab = NULL;
    uint8_t *heap_px = NULL;
    int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
        ? rwt_internal_tls_slab()
        : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
    uint8_t *tile_pixels = (need_px <= RWT_TLS_ROI_BYTES)
        ? rwt_internal_tls_roi_pixels()
        : (heap_px = (uint8_t *)malloc(need_px));
    if (!slab || !tile_pixels) {
        free(heap_slab);
        free(heap_px);
        seq_atomic_set_first_err(&ctx->err, RWT_ERR_OOM);
        return RWT_SEQ_THREAD_RET_VAL;
    }

    for (;;) {
        if (seq_atomic_load_err(&ctx->err) != RWT_OK) break;
        uint32_t local_idx = seq_atomic_fetch_add_u32(&ctx->next_idx);
        if (local_idx >= ctx->roi_total_tiles) break;

        rwt_status_t st = seq_decode_roi_one_tile(ctx, local_idx, slab, tile_pixels);
        if (st != RWT_OK) {
            seq_atomic_set_first_err(&ctx->err, st);
            break;
        }
    }

    free(heap_slab);
    free(heap_px);
    return RWT_SEQ_THREAD_RET_VAL;
}

#if RWT_SEQ_HAS_WIN32_TP
static VOID CALLBACK seq_roi_tp_work(PTP_CALLBACK_INSTANCE inst, PVOID context, PTP_WORK work) {
    (void)inst;
    (void)work;
    seq_roi_worker(context);
}
#endif

rwt_status_t rwt_seq_decode_region_into(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    rwt_rect_t roi,
    const rwt_decode_opts_t *opts_in,
    uint8_t *dst_buf,
    size_t dst_row_bytes)
{
    if (!view || !dst_buf) return RWT_ERR_INVALID_ARG;
    if (roi.width == 0 || roi.height == 0) return RWT_ERR_INVALID_ARG;

    rwt_seq_frame_entry_t entry;
    rwt_seq_frame_desc_t desc;
    uint32_t tiles_x = 0, tiles_y = 0, total_tiles = 0;
    rwt_status_t st = seq_read_frame_meta(view, frame_idx, &entry, &desc, &tiles_x, &tiles_y, &total_tiles);
    if (st != RWT_OK) return st;

    if (roi.x >= desc.width || roi.y >= desc.height ||
        roi.width > desc.width - roi.x || roi.height > desc.height - roi.y) {
        return RWT_ERR_INVALID_ARG;
    }

    size_t sample_bytes = (desc.bit_depth > 8) ? 2u : 1u;
    size_t min_row_bytes = (size_t)roi.width * (size_t)desc.channels * sample_bytes;
    if (dst_row_bytes == 0) {
        dst_row_bytes = min_row_bytes;
    } else if (dst_row_bytes < min_row_bytes) {
        return RWT_ERR_INVALID_ARG;
    }
    if (roi.height > 1u && dst_row_bytes > (SIZE_MAX - min_row_bytes) / (size_t)(roi.height - 1u)) {
        return RWT_ERR_INVALID_ARG;
    }

    uint32_t gx0 = roi.x / desc.tile_size;
    uint32_t gy0 = roi.y / desc.tile_size;
    uint32_t gx1 = (roi.x + roi.width - 1u) / desc.tile_size;
    uint32_t gy1 = (roi.y + roi.height - 1u) / desc.tile_size;
    uint32_t roi_tiles_x = gx1 - gx0 + 1u;
    uint32_t roi_tiles_y = gy1 - gy0 + 1u;
    uint32_t roi_total_tiles = roi_tiles_x * roi_tiles_y;

    rwt_decode_opts_t opts = opts_in ? *opts_in : rwt_default_decode_opts();
    uint32_t nthreads = rwt_internal_select_threads(opts.threads, roi_total_tiles);

    seq_roi_ctx_t ctx;
    ctx.view = view;
    ctx.entry = entry;
    ctx.desc = desc;
    ctx.roi = roi;
    ctx.dst_buf = dst_buf;
    ctx.dst_row_bytes = dst_row_bytes;
    ctx.tight_stride = (dst_row_bytes == min_row_bytes) &&
                       (sample_bytes == 1u || (((uintptr_t)dst_buf & 1u) == 0u));
    ctx.verify_crc = opts.verify_crc;
    ctx.tiles_x = tiles_x;
    ctx.gx0 = gx0;
    ctx.gy0 = gy0;
    ctx.roi_tiles_x = roi_tiles_x;
    ctx.roi_total_tiles = roi_total_tiles;
    ctx.next_idx = 0;
    ctx.err = RWT_OK;

    if (nthreads <= 1) {
        seq_roi_worker(&ctx);
    }
#if RWT_SEQ_HAS_GCD
    else if (opts.threads == 0) {
        seq_roi_ctx_t *pctx = &ctx;
        uint8_t ch = desc.channels;
        size_t max_npix = (size_t)desc.tile_size * (size_t)desc.tile_size;
        size_t need_elems = max_npix * ((size_t)ch + 1) * sample_bytes;
        size_t need_px = max_npix * (size_t)ch * sample_bytes;
        dispatch_apply(roi_total_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t local_s) {
            uint32_t local_idx = (uint32_t)local_s;
            if (seq_atomic_load_err(&pctx->err) != RWT_OK) return;
            int16_t *heap_slab = NULL;
            uint8_t *heap_px = NULL;
            int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
                ? rwt_internal_tls_slab()
                : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
            uint8_t *tile_pixels = (need_px <= RWT_TLS_ROI_BYTES)
                ? rwt_internal_tls_roi_pixels()
                : (heap_px = (uint8_t *)malloc(need_px));
            if (!slab || !tile_pixels) {
                free(heap_slab);
                free(heap_px);
                seq_atomic_set_first_err(&pctx->err, RWT_ERR_OOM);
                return;
            }
            rwt_status_t tst = seq_decode_roi_one_tile(pctx, local_idx, slab, tile_pixels);
            free(heap_slab);
            free(heap_px);
            if (tst != RWT_OK) seq_atomic_set_first_err(&pctx->err, tst);
        });
    }
#elif RWT_SEQ_HAS_WIN32_TP
    else if (opts.threads == 0) {
        PTP_WORK work = CreateThreadpoolWork(seq_roi_tp_work, &ctx, NULL);
        if (!work) {
            seq_roi_worker(&ctx);
        } else {
            for (uint32_t i = 1; i < nthreads; i++) {
                SubmitThreadpoolWork(work);
            }
            seq_roi_worker(&ctx);
            WaitForThreadpoolWorkCallbacks(work, FALSE);
            CloseThreadpoolWork(work);
        }
    }
#endif
    else {
        uint32_t spawn = nthreads - 1u;
        rwt_seq_thread_t *threads = (rwt_seq_thread_t *)malloc(spawn * sizeof(rwt_seq_thread_t));
        if (!threads) {
            ctx.err = RWT_ERR_OOM;
        } else {
            uint32_t created = 0;
            for (uint32_t i = 0; i < spawn; i++) {
                if (seq_thread_create(&threads[created], seq_roi_worker, &ctx) == 0) {
                    created++;
                } else {
                    break;
                }
            }
            seq_roi_worker(&ctx);
            for (uint32_t i = 0; i < created; i++) seq_thread_join(threads[i]);
            free(threads);
        }
    }

    if (ctx.err != RWT_OK) return ctx.err;

    bool should_deblock = opts.deblock && desc.bit_depth == 8 && desc.channels >= 3 &&
                          !(desc.flags & (RWT_FLAG_LOSSLESS | RWT_FLAG_FLOAT)) &&
                          seq_any_wavelet_tile_in_roi(view, &entry, tiles_x, gx0, gy0, roi_tiles_x, roi_tiles_y);
    if (should_deblock) {
        rwt_internal_deblock_strided(
            dst_buf, roi.width, roi.height, dst_row_bytes,
            desc.channels, roi.x, roi.y, desc.tile_size, desc.quality);
    }
    return RWT_OK;
}

rwt_status_t rwt_seq_decode_frame(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    const rwt_decode_opts_t *opts,
    rwt_image_t *out_img)
{
    if (!view || !out_img) return RWT_ERR_INVALID_ARG;
    memset(out_img, 0, sizeof(*out_img));

    rwt_seq_frame_desc_t desc;
    rwt_status_t st = rwt_seq_frame_info(view, frame_idx, &desc);
    if (st != RWT_OK) return st;

    size_t img_bytes = 0;
    if (!rwt_internal_calc_tiles_and_bytes(
            desc.width, desc.height, desc.tile_size,
            desc.channels, desc.bit_depth,
            NULL, NULL, NULL, &img_bytes)) {
        return RWT_ERR_CORRUPT;
    }

    uint8_t *pixels = (uint8_t *)malloc(img_bytes);
    if (!pixels) return RWT_ERR_OOM;

    rwt_rect_t full = {0, 0, desc.width, desc.height};
    size_t row_bytes = (size_t)desc.width * (size_t)desc.channels * (desc.bit_depth > 8 ? 2u : 1u);
    st = rwt_seq_decode_region_into(view, frame_idx, full, opts, pixels, row_bytes);
    if (st != RWT_OK) {
        free(pixels);
        return st;
    }

    out_img->width = desc.width;
    out_img->height = desc.height;
    out_img->channels = desc.channels;
    out_img->bit_depth = desc.bit_depth;
    out_img->data = pixels;
    out_img->is_float = (desc.flags & RWT_FLAG_FLOAT) ? 1u : 0u;
    return RWT_OK;
}

/* === Public API: rwt_seq_decode_scaled === */

typedef struct {
    const rwt_seq_view_t *view;
    rwt_seq_frame_entry_t entry;
    rwt_seq_frame_desc_t desc;
    rwt_image_t *out_img;
    uint32_t tiles_x;
    uint32_t scaled_tile_step;
    uint32_t total_tiles;
    uint8_t shift;
    bool verify_crc;
    uint32_t next_idx;
    char pad_err[64];
    rwt_status_t err;
} seq_scaled_ctx_t;

static RWT_SEQ_THREAD_RET seq_scaled_worker(void *arg) {
    seq_scaled_ctx_t *ctx = (seq_scaled_ctx_t *)arg;
    size_t elem_scale = (ctx->out_img->bit_depth > 8) ? 2u : 1u;
    size_t need_elems = (size_t)ctx->desc.tile_size * (size_t)ctx->desc.tile_size *
                        ((size_t)ctx->out_img->channels + 1) * elem_scale;
    int16_t *heap_slab = NULL;
    int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
        ? rwt_internal_tls_slab()
        : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
    if (!slab) {
        seq_atomic_set_first_err(&ctx->err, RWT_ERR_OOM);
        return RWT_SEQ_THREAD_RET_VAL;
    }

    for (;;) {
        if (seq_atomic_load_err(&ctx->err) != RWT_OK) break;
        uint32_t idx = seq_atomic_fetch_add_u32(&ctx->next_idx);
        if (idx >= ctx->total_tiles) break;

        uint32_t gy = idx / ctx->tiles_x;
        uint32_t gx = idx % ctx->tiles_x;
        uint32_t tx = gx * ctx->desc.tile_size;
        uint32_t ty = gy * ctx->desc.tile_size;
        uint32_t tw = ctx->desc.width - tx;
        uint32_t th = ctx->desc.height - ty;
        if (tw > ctx->desc.tile_size) tw = ctx->desc.tile_size;
        if (th > ctx->desc.tile_size) th = ctx->desc.tile_size;

        const uint8_t *ptr = NULL;
        uint32_t sz = 0;
        rwt_status_t st = seq_get_tile_chunk(ctx->view, &ctx->entry, idx, ctx->verify_crc, &ptr, &sz);
        if (st == RWT_OK) {
            st = rwt_internal_decode_tile_scaled(
                ptr, sz, ctx->out_img,
                gx * ctx->scaled_tile_step, gy * ctx->scaled_tile_step,
                tw, th, ctx->shift, slab);
        }
        if (st != RWT_OK) {
            seq_atomic_set_first_err(&ctx->err, st);
            break;
        }
    }

    free(heap_slab);
    return RWT_SEQ_THREAD_RET_VAL;
}

#if RWT_SEQ_HAS_WIN32_TP
static VOID CALLBACK seq_scaled_tp_work(PTP_CALLBACK_INSTANCE inst, PVOID context, PTP_WORK work) {
    (void)inst;
    (void)work;
    seq_scaled_worker(context);
}
#endif

rwt_status_t rwt_seq_decode_scaled(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    uint8_t downscale_shift,
    const rwt_decode_opts_t *opts_in,
    rwt_image_t *out_img)
{
    if (!view || !out_img) return RWT_ERR_INVALID_ARG;
    if (downscale_shift == 0) {
        return rwt_seq_decode_frame(view, frame_idx, opts_in, out_img);
    }
    if (downscale_shift > 5) return RWT_ERR_INVALID_ARG;
    memset(out_img, 0, sizeof(*out_img));

    rwt_seq_frame_entry_t entry;
    rwt_seq_frame_desc_t desc;
    uint32_t tiles_x = 0, tiles_y = 0, total_tiles = 0;
    rwt_status_t st = seq_read_frame_meta(view, frame_idx, &entry, &desc, &tiles_x, &tiles_y, &total_tiles);
    if (st != RWT_OK) return st;

    uint32_t scaled_tile_step = desc.tile_size;
    for (uint8_t s = 0; s < downscale_shift; s++) scaled_tile_step = (scaled_tile_step + 1u) / 2u;

    uint32_t last_tw = desc.width - (tiles_x - 1u) * desc.tile_size;
    uint32_t last_th = desc.height - (tiles_y - 1u) * desc.tile_size;
    for (uint8_t s = 0; s < downscale_shift; s++) {
        last_tw = (last_tw + 1u) / 2u;
        last_th = (last_th + 1u) / 2u;
    }
    uint32_t out_w = (tiles_x - 1u) * scaled_tile_step + last_tw;
    uint32_t out_h = (tiles_y - 1u) * scaled_tile_step + last_th;

    size_t img_bytes = 0;
    if (!rwt_internal_calc_tiles_and_bytes(
            out_w, out_h, desc.tile_size,
            desc.channels, desc.bit_depth,
            NULL, NULL, NULL, &img_bytes)) {
        return RWT_ERR_CORRUPT;
    }
    uint8_t *pixels = (uint8_t *)malloc(img_bytes);
    if (!pixels) return RWT_ERR_OOM;

    out_img->width = out_w;
    out_img->height = out_h;
    out_img->channels = desc.channels;
    out_img->bit_depth = desc.bit_depth;
    out_img->data = pixels;
    out_img->is_float = (desc.flags & RWT_FLAG_FLOAT) ? 1u : 0u;

    rwt_decode_opts_t opts = opts_in ? *opts_in : rwt_default_decode_opts();
    uint32_t nthreads = rwt_internal_select_threads(opts.threads, total_tiles);

    seq_scaled_ctx_t ctx;
    ctx.view = view;
    ctx.entry = entry;
    ctx.desc = desc;
    ctx.out_img = out_img;
    ctx.tiles_x = tiles_x;
    ctx.scaled_tile_step = scaled_tile_step;
    ctx.total_tiles = total_tiles;
    ctx.shift = downscale_shift;
    ctx.verify_crc = opts.verify_crc;
    ctx.next_idx = 0;
    ctx.err = RWT_OK;

    if (nthreads <= 1) {
        seq_scaled_worker(&ctx);
    }
#if RWT_SEQ_HAS_GCD
    else if (opts.threads == 0) {
        seq_scaled_ctx_t *pctx = &ctx;
        size_t elem_scale = (desc.bit_depth > 8) ? 2u : 1u;
        size_t need_elems = (size_t)desc.tile_size * (size_t)desc.tile_size * ((size_t)desc.channels + 1) * elem_scale;
        dispatch_apply(total_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx_s) {
            uint32_t idx = (uint32_t)idx_s;
            if (seq_atomic_load_err(&pctx->err) != RWT_OK) return;
            int16_t *heap_slab = NULL;
            int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
                ? rwt_internal_tls_slab()
                : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
            if (!slab) {
                seq_atomic_set_first_err(&pctx->err, RWT_ERR_OOM);
                return;
            }
            uint32_t gy = idx / pctx->tiles_x;
            uint32_t gx = idx % pctx->tiles_x;
            uint32_t tx = gx * pctx->desc.tile_size;
            uint32_t ty = gy * pctx->desc.tile_size;
            uint32_t tw = pctx->desc.width - tx;
            uint32_t th = pctx->desc.height - ty;
            if (tw > pctx->desc.tile_size) tw = pctx->desc.tile_size;
            if (th > pctx->desc.tile_size) th = pctx->desc.tile_size;

            const uint8_t *ptr = NULL;
            uint32_t sz = 0;
            rwt_status_t tst = seq_get_tile_chunk(pctx->view, &pctx->entry, idx, pctx->verify_crc, &ptr, &sz);
            if (tst == RWT_OK) {
                tst = rwt_internal_decode_tile_scaled(
                    ptr, sz, pctx->out_img,
                    gx * pctx->scaled_tile_step, gy * pctx->scaled_tile_step,
                    tw, th, pctx->shift, slab);
            }
            free(heap_slab);
            if (tst != RWT_OK) seq_atomic_set_first_err(&pctx->err, tst);
        });
    }
#elif RWT_SEQ_HAS_WIN32_TP
    else if (opts.threads == 0) {
        PTP_WORK work = CreateThreadpoolWork(seq_scaled_tp_work, &ctx, NULL);
        if (!work) {
            seq_scaled_worker(&ctx);
        } else {
            for (uint32_t i = 1; i < nthreads; i++) {
                SubmitThreadpoolWork(work);
            }
            seq_scaled_worker(&ctx);
            WaitForThreadpoolWorkCallbacks(work, FALSE);
            CloseThreadpoolWork(work);
        }
    }
#endif
    else {
        uint32_t spawn = nthreads - 1u;
        rwt_seq_thread_t *threads = (rwt_seq_thread_t *)malloc(spawn * sizeof(rwt_seq_thread_t));
        if (!threads) {
            ctx.err = RWT_ERR_OOM;
        } else {
            uint32_t created = 0;
            for (uint32_t i = 0; i < spawn; i++) {
                if (seq_thread_create(&threads[created], seq_scaled_worker, &ctx) == 0) {
                    created++;
                } else {
                    break;
                }
            }
            seq_scaled_worker(&ctx);
            for (uint32_t i = 0; i < created; i++) seq_thread_join(threads[i]);
            free(threads);
        }
    }

    if (ctx.err != RWT_OK) {
        rwt_image_free(out_img);
        return ctx.err;
    }
    return RWT_OK;
}

/* === Public API: rwt_seq_decode_region_scaled_into / rwt_seq_decode_region_scaled === */

static inline uint32_t seq_downscale_dim(uint32_t d, uint8_t shift) {
    for (uint8_t s = 0; s < shift; s++) d = (d + 1u) / 2u;
    return d;
}

typedef struct {
    const rwt_seq_view_t *view;
    rwt_seq_frame_entry_t entry;
    rwt_seq_frame_desc_t desc;
    uint8_t *dst_buf;
    size_t dst_row_bytes;
    bool tight_stride;
    uint32_t out_w;
    uint32_t out_h;
    uint32_t tiles_x;
    uint32_t gx0;
    uint32_t gy0;
    uint32_t roi_tiles_x;
    uint32_t roi_total_tiles;
    uint32_t scaled_tile_step;
    uint32_t sx0;
    uint32_t sy0;
    uint32_t sx1;
    uint32_t sy1;
    uint8_t shift;
    bool verify_crc;
    uint32_t next_idx;
    char pad_err[64];
    rwt_status_t err;
} seq_region_scaled_ctx_t;

static rwt_status_t seq_decode_region_scaled_one_tile(
    const seq_region_scaled_ctx_t *ctx,
    uint32_t local_idx,
    int16_t *slab,
    uint8_t *tile_pixels)
{
    uint32_t lgy = local_idx / ctx->roi_tiles_x;
    uint32_t lgx = local_idx % ctx->roi_tiles_x;
    uint32_t gx = ctx->gx0 + lgx;
    uint32_t gy = ctx->gy0 + lgy;
    uint32_t idx = gy * ctx->tiles_x + gx;

    uint32_t tx = gx * ctx->desc.tile_size;
    uint32_t ty = gy * ctx->desc.tile_size;
    uint32_t tw = ctx->desc.width - tx;
    uint32_t th = ctx->desc.height - ty;
    if (tw > ctx->desc.tile_size) tw = ctx->desc.tile_size;
    if (th > ctx->desc.tile_size) th = ctx->desc.tile_size;

    uint32_t tile_sx = gx * ctx->scaled_tile_step;
    uint32_t tile_sy = gy * ctx->scaled_tile_step;
    uint32_t tile_sw = seq_downscale_dim(tw, ctx->shift);
    uint32_t tile_sh = seq_downscale_dim(th, ctx->shift);

    const uint8_t *ptr = NULL;
    uint32_t sz = 0;
    rwt_status_t st = seq_get_tile_chunk(ctx->view, &ctx->entry, idx, ctx->verify_crc, &ptr, &sz);
    if (st != RWT_OK) return st;

    if (ctx->tight_stride &&
        tile_sx >= ctx->sx0 && tile_sy >= ctx->sy0 &&
        tile_sx + tile_sw <= ctx->sx1 && tile_sy + tile_sh <= ctx->sy1) {
        rwt_image_t dst_img;
        dst_img.width = ctx->out_w;
        dst_img.height = ctx->out_h;
        dst_img.channels = ctx->desc.channels;
        dst_img.bit_depth = ctx->desc.bit_depth;
        dst_img.data = ctx->dst_buf;
        dst_img.is_float = (ctx->desc.flags & RWT_FLAG_FLOAT) ? 1u : 0u;
        return rwt_internal_decode_tile_scaled(
            ptr, sz, &dst_img,
            tile_sx - ctx->sx0, tile_sy - ctx->sy0,
            tw, th, ctx->shift, slab);
    }

    rwt_image_t tile_img;
    tile_img.width = tile_sw;
    tile_img.height = tile_sh;
    tile_img.channels = ctx->desc.channels;
    tile_img.bit_depth = ctx->desc.bit_depth;
    tile_img.data = tile_pixels;
    tile_img.is_float = (ctx->desc.flags & RWT_FLAG_FLOAT) ? 1u : 0u;

    st = rwt_internal_decode_tile_scaled(ptr, sz, &tile_img, 0, 0, tw, th, ctx->shift, slab);
    if (st != RWT_OK) return st;

    uint32_t ix0 = (tile_sx > ctx->sx0) ? tile_sx : ctx->sx0;
    uint32_t iy0 = (tile_sy > ctx->sy0) ? tile_sy : ctx->sy0;
    uint32_t ix1 = (tile_sx + tile_sw < ctx->sx1) ? (tile_sx + tile_sw) : ctx->sx1;
    uint32_t iy1 = (tile_sy + tile_sh < ctx->sy1) ? (tile_sy + tile_sh) : ctx->sy1;
    if (ix0 < ix1 && iy0 < iy1) {
        size_t sample_bytes = (ctx->desc.bit_depth > 8) ? 2u : 1u;
        size_t px_bytes = (size_t)ctx->desc.channels * sample_bytes;
        size_t copy_bytes = (size_t)(ix1 - ix0) * px_bytes;
        size_t src_stride = (size_t)tile_sw * px_bytes;
        size_t dst_stride = ctx->dst_row_bytes;
        for (uint32_t y = iy0; y < iy1; y++) {
            const uint8_t *src_row = tile_pixels + (size_t)(y - tile_sy) * src_stride + (size_t)(ix0 - tile_sx) * px_bytes;
            uint8_t *dst_row = ctx->dst_buf + (size_t)(y - ctx->sy0) * dst_stride + (size_t)(ix0 - ctx->sx0) * px_bytes;
            memcpy(dst_row, src_row, copy_bytes);
        }
    }
    return RWT_OK;
}

static RWT_SEQ_THREAD_RET seq_region_scaled_worker(void *arg) {
    seq_region_scaled_ctx_t *ctx = (seq_region_scaled_ctx_t *)arg;
    size_t sample_bytes = (ctx->desc.bit_depth > 8) ? 2u : 1u;
    size_t need_elems = (size_t)ctx->desc.tile_size * (size_t)ctx->desc.tile_size *
                        ((size_t)ctx->desc.channels + 1) * sample_bytes;
    size_t need_px = (size_t)ctx->scaled_tile_step * (size_t)ctx->scaled_tile_step *
                     (size_t)ctx->desc.channels * sample_bytes;

    int16_t *heap_slab = NULL;
    uint8_t *heap_px = NULL;
    int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
        ? rwt_internal_tls_slab()
        : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
    uint8_t *tile_pixels = (need_px <= RWT_TLS_ROI_BYTES)
        ? rwt_internal_tls_roi_pixels()
        : (heap_px = (uint8_t *)malloc(need_px));
    if (!slab || !tile_pixels) {
        free(heap_slab);
        free(heap_px);
        seq_atomic_set_first_err(&ctx->err, RWT_ERR_OOM);
        return RWT_SEQ_THREAD_RET_VAL;
    }

    for (;;) {
        if (seq_atomic_load_err(&ctx->err) != RWT_OK) break;
        uint32_t local_idx = seq_atomic_fetch_add_u32(&ctx->next_idx);
        if (local_idx >= ctx->roi_total_tiles) break;

        rwt_status_t st = seq_decode_region_scaled_one_tile(ctx, local_idx, slab, tile_pixels);
        if (st != RWT_OK) {
            seq_atomic_set_first_err(&ctx->err, st);
            break;
        }
    }

    free(heap_slab);
    free(heap_px);
    return RWT_SEQ_THREAD_RET_VAL;
}

#if RWT_SEQ_HAS_WIN32_TP
static VOID CALLBACK seq_region_scaled_tp_work(PTP_CALLBACK_INSTANCE inst, PVOID context, PTP_WORK work) {
    (void)inst;
    (void)work;
    seq_region_scaled_worker(context);
}
#endif

rwt_status_t rwt_seq_decode_region_scaled_into(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    rwt_rect_t roi,
    uint8_t downscale_shift,
    const rwt_decode_opts_t *opts_in,
    uint8_t *dst_buf,
    size_t dst_row_bytes)
{
    if (!view || !dst_buf) return RWT_ERR_INVALID_ARG;
    if (roi.width == 0 || roi.height == 0) return RWT_ERR_INVALID_ARG;
    if (downscale_shift > 5) return RWT_ERR_INVALID_ARG;
    if (downscale_shift == 0) {
        return rwt_seq_decode_region_into(view, frame_idx, roi, opts_in, dst_buf, dst_row_bytes);
    }

    rwt_seq_frame_entry_t entry;
    rwt_seq_frame_desc_t desc;
    uint32_t tiles_x = 0, tiles_y = 0, total_tiles = 0;
    rwt_status_t st = seq_read_frame_meta(view, frame_idx, &entry, &desc, &tiles_x, &tiles_y, &total_tiles);
    if (st != RWT_OK) return st;

    if (roi.x >= desc.width || roi.y >= desc.height ||
        roi.width > desc.width - roi.x || roi.height > desc.height - roi.y) {
        return RWT_ERR_INVALID_ARG;
    }

    uint32_t T = desc.tile_size;
    uint32_t scaled_tile_step = seq_downscale_dim(T, downscale_shift);
    uint32_t rx_last = roi.x + roi.width - 1u;
    uint32_t ry_last = roi.y + roi.height - 1u;

    uint32_t gx0 = roi.x / T;
    uint32_t gy0 = roi.y / T;
    uint32_t gx1 = rx_last / T;
    uint32_t gy1 = ry_last / T;

    uint32_t sx0 = gx0 * scaled_tile_step + ((roi.x % T) >> downscale_shift);
    uint32_t sy0 = gy0 * scaled_tile_step + ((roi.y % T) >> downscale_shift);
    uint32_t sx1 = gx1 * scaled_tile_step + ((rx_last % T) >> downscale_shift) + 1u;
    uint32_t sy1 = gy1 * scaled_tile_step + ((ry_last % T) >> downscale_shift) + 1u;
    uint32_t out_w = sx1 - sx0;
    uint32_t out_h = sy1 - sy0;

    size_t sample_bytes = (desc.bit_depth > 8) ? 2u : 1u;
    size_t min_row_bytes = (size_t)out_w * (size_t)desc.channels * sample_bytes;
    if (dst_row_bytes == 0) {
        dst_row_bytes = min_row_bytes;
    } else if (dst_row_bytes < min_row_bytes) {
        return RWT_ERR_INVALID_ARG;
    }
    if (out_h > 1u && dst_row_bytes > (SIZE_MAX - min_row_bytes) / (size_t)(out_h - 1u)) {
        return RWT_ERR_INVALID_ARG;
    }

    uint32_t roi_tiles_x = gx1 - gx0 + 1u;
    uint32_t roi_tiles_y = gy1 - gy0 + 1u;
    uint32_t roi_total_tiles = roi_tiles_x * roi_tiles_y;

    rwt_decode_opts_t opts = opts_in ? *opts_in : rwt_default_decode_opts();
    uint32_t nthreads = rwt_internal_select_threads(opts.threads, roi_total_tiles);

    seq_region_scaled_ctx_t ctx;
    ctx.view = view;
    ctx.entry = entry;
    ctx.desc = desc;
    ctx.dst_buf = dst_buf;
    ctx.dst_row_bytes = dst_row_bytes;
    ctx.tight_stride = (dst_row_bytes == min_row_bytes) &&
                       (sample_bytes == 1u || (((uintptr_t)dst_buf & 1u) == 0u));
    ctx.out_w = out_w;
    ctx.out_h = out_h;
    ctx.tiles_x = tiles_x;
    ctx.gx0 = gx0;
    ctx.gy0 = gy0;
    ctx.roi_tiles_x = roi_tiles_x;
    ctx.roi_total_tiles = roi_total_tiles;
    ctx.scaled_tile_step = scaled_tile_step;
    ctx.sx0 = sx0;
    ctx.sy0 = sy0;
    ctx.sx1 = sx1;
    ctx.sy1 = sy1;
    ctx.shift = downscale_shift;
    ctx.verify_crc = opts.verify_crc;
    ctx.next_idx = 0;
    ctx.err = RWT_OK;

    if (nthreads <= 1) {
        seq_region_scaled_worker(&ctx);
    }
#if RWT_SEQ_HAS_GCD
    else if (opts.threads == 0) {
        seq_region_scaled_ctx_t *pctx = &ctx;
        size_t need_elems = (size_t)desc.tile_size * (size_t)desc.tile_size * ((size_t)desc.channels + 1) * sample_bytes;
        size_t need_px = (size_t)scaled_tile_step * (size_t)scaled_tile_step * (size_t)desc.channels * sample_bytes;
        dispatch_apply(roi_total_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t local_s) {
            uint32_t local_idx = (uint32_t)local_s;
            if (seq_atomic_load_err(&pctx->err) != RWT_OK) return;
            int16_t *heap_slab = NULL;
            uint8_t *heap_px = NULL;
            int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
                ? rwt_internal_tls_slab()
                : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
            uint8_t *tile_pixels = (need_px <= RWT_TLS_ROI_BYTES)
                ? rwt_internal_tls_roi_pixels()
                : (heap_px = (uint8_t *)malloc(need_px));
            if (!slab || !tile_pixels) {
                free(heap_slab);
                free(heap_px);
                seq_atomic_set_first_err(&pctx->err, RWT_ERR_OOM);
                return;
            }
            rwt_status_t tst = seq_decode_region_scaled_one_tile(pctx, local_idx, slab, tile_pixels);
            free(heap_slab);
            free(heap_px);
            if (tst != RWT_OK) seq_atomic_set_first_err(&pctx->err, tst);
        });
    }
#elif RWT_SEQ_HAS_WIN32_TP
    else if (opts.threads == 0) {
        PTP_WORK work = CreateThreadpoolWork(seq_region_scaled_tp_work, &ctx, NULL);
        if (!work) {
            seq_region_scaled_worker(&ctx);
        } else {
            for (uint32_t i = 1; i < nthreads; i++) {
                SubmitThreadpoolWork(work);
            }
            seq_region_scaled_worker(&ctx);
            WaitForThreadpoolWorkCallbacks(work, FALSE);
            CloseThreadpoolWork(work);
        }
    }
#endif
    else {
        uint32_t spawn = nthreads - 1u;
        rwt_seq_thread_t *threads = (rwt_seq_thread_t *)malloc(spawn * sizeof(rwt_seq_thread_t));
        if (!threads) {
            ctx.err = RWT_ERR_OOM;
        } else {
            uint32_t created = 0;
            for (uint32_t i = 0; i < spawn; i++) {
                if (seq_thread_create(&threads[created], seq_region_scaled_worker, &ctx) == 0) {
                    created++;
                } else {
                    break;
                }
            }
            seq_region_scaled_worker(&ctx);
            for (uint32_t i = 0; i < created; i++) seq_thread_join(threads[i]);
            free(threads);
        }
    }

    return ctx.err;
}

rwt_status_t rwt_seq_decode_region_scaled(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    rwt_rect_t roi,
    uint8_t downscale_shift,
    const rwt_decode_opts_t *opts_in,
    rwt_image_t *out_img)
{
    if (!view || !out_img) return RWT_ERR_INVALID_ARG;
    if (roi.width == 0 || roi.height == 0) return RWT_ERR_INVALID_ARG;
    if (downscale_shift > 5) return RWT_ERR_INVALID_ARG;
    memset(out_img, 0, sizeof(*out_img));

    rwt_seq_frame_desc_t desc;
    rwt_status_t st = rwt_seq_frame_info(view, frame_idx, &desc);
    if (st != RWT_OK) return st;

    if (roi.x >= desc.width || roi.y >= desc.height ||
        roi.width > desc.width - roi.x || roi.height > desc.height - roi.y) {
        return RWT_ERR_INVALID_ARG;
    }

    uint32_t out_w, out_h;
    if (downscale_shift == 0) {
        out_w = roi.width;
        out_h = roi.height;
    } else {
        uint32_t T = desc.tile_size;
        uint32_t scaled_tile_step = seq_downscale_dim(T, downscale_shift);
        uint32_t rx_last = roi.x + roi.width - 1u;
        uint32_t ry_last = roi.y + roi.height - 1u;
        uint32_t sx0 = (roi.x / T) * scaled_tile_step + ((roi.x % T) >> downscale_shift);
        uint32_t sy0 = (roi.y / T) * scaled_tile_step + ((roi.y % T) >> downscale_shift);
        uint32_t sx1 = (rx_last / T) * scaled_tile_step + ((rx_last % T) >> downscale_shift) + 1u;
        uint32_t sy1 = (ry_last / T) * scaled_tile_step + ((ry_last % T) >> downscale_shift) + 1u;
        out_w = sx1 - sx0;
        out_h = sy1 - sy0;
    }

    size_t img_bytes = 0;
    if (!rwt_internal_calc_tiles_and_bytes(
            out_w, out_h, desc.tile_size,
            desc.channels, desc.bit_depth,
            NULL, NULL, NULL, &img_bytes)) {
        return RWT_ERR_CORRUPT;
    }
    uint8_t *pixels = (uint8_t *)malloc(img_bytes);
    if (!pixels) return RWT_ERR_OOM;

    size_t row_bytes = (size_t)out_w * (size_t)desc.channels * (desc.bit_depth > 8 ? 2u : 1u);
    st = rwt_seq_decode_region_scaled_into(view, frame_idx, roi, downscale_shift, opts_in, pixels, row_bytes);
    if (st != RWT_OK) {
        free(pixels);
        return st;
    }

    out_img->width = out_w;
    out_img->height = out_h;
    out_img->channels = desc.channels;
    out_img->bit_depth = desc.bit_depth;
    out_img->data = pixels;
    out_img->is_float = (desc.flags & RWT_FLAG_FLOAT) ? 1u : 0u;
    return RWT_OK;
}

/* === Public API: rwt_seq_roi_ranges (HTTP Range 206 helper) === */

static int seq_cmp_byte_range_offset(const void *a, const void *b) {
    const rwt_byte_range_t *ra = (const rwt_byte_range_t *)a;
    const rwt_byte_range_t *rb = (const rwt_byte_range_t *)b;
    if (ra->offset < rb->offset) return -1;
    if (ra->offset > rb->offset) return 1;
    if (ra->size < rb->size) return -1;
    if (ra->size > rb->size) return 1;
    return 0;
}

rwt_status_t rwt_seq_roi_ranges(
    const rwt_seq_view_t *view,
    uint32_t frame_idx,
    rwt_rect_t roi,
    rwt_byte_range_t *out_ranges,
    uint32_t max_ranges,
    uint32_t *out_count)
{
    if (!view || !out_count) return RWT_ERR_INVALID_ARG;
    *out_count = 0;
    if (roi.width == 0 || roi.height == 0) return RWT_ERR_INVALID_ARG;

    rwt_seq_frame_entry_t entry;
    rwt_seq_frame_desc_t desc;
    uint32_t tiles_x = 0, tiles_y = 0, total_tiles = 0;
    rwt_status_t st = seq_read_frame_meta(view, frame_idx, &entry, &desc, &tiles_x, &tiles_y, &total_tiles);
    if (st != RWT_OK) return st;

    if (roi.x >= desc.width || roi.y >= desc.height ||
        roi.width > desc.width - roi.x || roi.height > desc.height - roi.y) {
        return RWT_ERR_INVALID_ARG;
    }

    uint32_t gx0 = roi.x / desc.tile_size;
    uint32_t gy0 = roi.y / desc.tile_size;
    uint32_t gx1 = (roi.x + roi.width - 1u) / desc.tile_size;
    uint32_t gy1 = (roi.y + roi.height - 1u) / desc.tile_size;
    uint32_t roi_total = (gx1 - gx0 + 1u) * (gy1 - gy0 + 1u);

    *out_count = roi_total;
    if (!out_ranges) return RWT_OK;
    if (max_ranges < roi_total) return RWT_ERR_BUFFER_TOO_SMALL;

    uint32_t pos = 0;
    for (uint32_t gy = gy0; gy <= gy1; gy++) {
        for (uint32_t gx = gx0; gx <= gx1; gx++) {
            uint32_t idx = gy * tiles_x + gx;
            if (idx >= entry.edge_count) {
                *out_count = 0;
                return RWT_ERR_CORRUPT;
            }
            uint32_t edge_idx = entry.first_edge_idx + idx;
            const uint8_t *ee = view->base + (size_t)view->edge_table_off +
                                (size_t)edge_idx * RWT_EDGE_ENTRY_SIZE;
            if (get_u16_le(ee + 8) != RWT_EDGE_TILE_GRID ||
                get_u32_le(ee + 0) != entry.root_chunk_id) {
                *out_count = 0;
                return RWT_ERR_CORRUPT;
            }
            uint32_t dst_id = get_u32_le(ee + 4);
            const uint8_t *ce = find_chunk_entry_by_id(view, dst_id);
            if (!ce || get_u16_le(ce + 4) != RWT_CHUNK_TILE) {
                *out_count = 0;
                return RWT_ERR_CORRUPT;
            }
            uint64_t poff = get_u64_le(ce + 8);
            uint32_t psz = get_u32_le(ce + 16);
            if (poff > UINT64_MAX - (uint64_t)psz) {
                *out_count = 0;
                return RWT_ERR_CORRUPT;
            }
            out_ranges[pos].offset = poff;
            out_ranges[pos].size = psz;
            out_ranges[pos].chunk_index = idx;
            pos++;
        }
    }

    if (roi_total > 1u) {
        qsort(out_ranges, roi_total, sizeof(rwt_byte_range_t), seq_cmp_byte_range_offset);
    }
    return RWT_OK;
}

/* === Public API: RWT_META_TENSOR validate / parse / pack (SEQ_SPEC §4 & §7) === */

static const uint8_t rwt_tensor_dtype_bytes[11] = {
    1u, 1u, 2u, 2u, 4u, 4u, 8u, 2u, 2u, 4u, 8u
};

rwt_status_t rwt_seq_parse_tensor(
    const uint8_t *buf,
    size_t size,
    rwt_tensor_view_t *out_view)
{
    if (!buf) return RWT_ERR_INVALID_ARG;
    if (out_view) memset(out_view, 0, sizeof(*out_view));
    if (size < 16u) return RWT_ERR_CORRUPT;
    if (buf[0] != RWT_TENSOR_MAGIC_0 || buf[1] != RWT_TENSOR_MAGIC_1 ||
        buf[2] != RWT_TENSOR_MAGIC_2 || buf[3] != RWT_TENSOR_MAGIC_3) {
        return RWT_ERR_BAD_MAGIC;
    }

    uint8_t dtype = buf[4];
    uint8_t ndim = buf[5];
    uint16_t name_len = get_u16_le(buf + 6);
    uint64_t data_off = get_u64_le(buf + 8);

    if (dtype > RWT_TENSOR_DTYPE_F64) return RWT_ERR_CORRUPT;
    if (ndim > 8u) return RWT_ERR_CORRUPT;

    uint64_t min_off = 16ull + (uint64_t)ndim * 4ull + (uint64_t)name_len;
    if ((data_off & 15ull) != 0ull || data_off < min_off || data_off > (uint64_t)size) {
        return RWT_ERR_CORRUPT;
    }

    uint32_t shape[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t elem_bytes = (uint64_t)rwt_tensor_dtype_bytes[dtype];
    uint64_t total_elems = 1ull;
    for (uint8_t d = 0; d < ndim; d++) {
        uint32_t dim = get_u32_le(buf + 16u + (size_t)d * 4u);
        shape[d] = dim;
        if (dim > 0 && total_elems > UINT64_MAX / (uint64_t)dim) {
            return RWT_ERR_CORRUPT;
        }
        total_elems *= (uint64_t)dim;
    }

    if (total_elems > UINT64_MAX / elem_bytes) return RWT_ERR_CORRUPT;
    uint64_t data_bytes = total_elems * elem_bytes;
    if (data_bytes > (uint64_t)size - data_off) return RWT_ERR_CORRUPT;

    if (out_view) {
        out_view->dtype = dtype;
        out_view->ndim = ndim;
        out_view->name_len = name_len;
        memcpy(out_view->shape, shape, sizeof(shape));
        out_view->name = (name_len > 0) ? (const char *)(buf + 16u + (size_t)ndim * 4u) : NULL;
        out_view->data = buf + (size_t)data_off;
        out_view->data_size = (size_t)data_bytes;
    }
    return RWT_OK;
}

rwt_status_t rwt_seq_validate_tensor(
    const uint8_t *buf,
    size_t size)
{
    return rwt_seq_parse_tensor(buf, size, NULL);
}

rwt_status_t rwt_seq_pack_tensor(
    uint8_t dtype,
    const uint32_t *shape,
    uint8_t ndim,
    const char *name,
    const void *data,
    size_t data_size,
    uint8_t **out_buf,
    size_t *out_size)
{
    if (!out_buf || !out_size) return RWT_ERR_INVALID_ARG;
    *out_buf = NULL;
    *out_size = 0;

    if (dtype > RWT_TENSOR_DTYPE_F64 || ndim > 8u) return RWT_ERR_INVALID_ARG;
    if (ndim > 0 && !shape) return RWT_ERR_INVALID_ARG;

    size_t name_len = name ? strlen(name) : 0u;
    if (name_len > 65535u) return RWT_ERR_INVALID_ARG;

    uint64_t elem_bytes = (uint64_t)rwt_tensor_dtype_bytes[dtype];
    uint64_t total_elems = 1ull;
    for (uint8_t d = 0; d < ndim; d++) {
        uint32_t dim = shape[d];
        if (dim > 0 && total_elems > UINT64_MAX / (uint64_t)dim) {
            return RWT_ERR_INVALID_ARG;
        }
        total_elems *= (uint64_t)dim;
    }
    if (total_elems > UINT64_MAX / elem_bytes) return RWT_ERR_INVALID_ARG;
    uint64_t expected_bytes = total_elems * elem_bytes;
    if (expected_bytes != (uint64_t)data_size) return RWT_ERR_INVALID_ARG;
    if (data_size > 0 && !data) return RWT_ERR_INVALID_ARG;

    uint64_t hdr_raw = 16ull + (uint64_t)ndim * 4ull + (uint64_t)name_len;
    uint64_t data_off = (hdr_raw + 15ull) & ~15ull;
    if (data_off > (uint64_t)SIZE_MAX || (uint64_t)data_size > (uint64_t)SIZE_MAX - data_off) {
        return RWT_ERR_OOM;
    }
    size_t total_sz = (size_t)(data_off + (uint64_t)data_size);
    uint8_t *buf = (uint8_t *)calloc(1, total_sz);
    if (!buf) return RWT_ERR_OOM;

    buf[0] = RWT_TENSOR_MAGIC_0;
    buf[1] = RWT_TENSOR_MAGIC_1;
    buf[2] = RWT_TENSOR_MAGIC_2;
    buf[3] = RWT_TENSOR_MAGIC_3;
    buf[4] = dtype;
    buf[5] = ndim;
    put_u16_le(buf + 6, (uint16_t)name_len);
    put_u64_le(buf + 8, data_off);
    for (uint8_t d = 0; d < ndim; d++) {
        put_u32_le(buf + 16u + (size_t)d * 4u, shape[d]);
    }
    if (name_len > 0) {
        memcpy(buf + 16u + (size_t)ndim * 4u, name, name_len);
    }
    if (data_size > 0) {
        memcpy(buf + (size_t)data_off, data, data_size);
    }

    *out_buf = buf;
    *out_size = total_sz;
    return RWT_OK;
}
