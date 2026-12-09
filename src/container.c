/* SPDX-License-Identifier: Apache-2.0 */
#include "ranset.h"

#include <stdlib.h>
#include <string.h>
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

/* === Container Constants & Little-Endian Helpers (SPEC §2) === */

#define RWT_HEADER_CRC_OFFSET (56u)
#define RWT_PAYLOAD_ALIGN (64u)
#define RWT_HILBERT_MAX_DIM (1u << 15)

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

static inline uint64_t align64(uint64_t v) {
    return (v + (uint64_t)(RWT_PAYLOAD_ALIGN - 1u)) & ~(uint64_t)(RWT_PAYLOAD_ALIGN - 1u);
}

/* === CRC-32 (IEEE 802.3, ARMv8 Hardware-Accelerated) (SPEC §2) === */

#if !defined(__ARM_FEATURE_CRC32)
static const uint32_t RWT_CRC32_TABLE[256] = {
    0x00000000u, 0x77073096u, 0xEE0E612Cu, 0x990951BAu, 0x076DC419u, 0x706AF48Fu, 0xE963A535u, 0x9E6495A3u,
    0x0EDB8832u, 0x79DCB8A4u, 0xE0D5E91Eu, 0x97D2D988u, 0x09B64C2Bu, 0x7EB17CBDu, 0xE7B82D07u, 0x90BF1D91u,
    0x1DB71064u, 0x6AB020F2u, 0xF3B97148u, 0x84BE41DEu, 0x1ADAD47Du, 0x6DDDE4EBu, 0xF4D4B551u, 0x83D385C7u,
    0x136C9856u, 0x646BA8C0u, 0xFD62F97Au, 0x8A65C9ECu, 0x14015C4Fu, 0x63066CD9u, 0xFA0F3D63u, 0x8D080DF5u,
    0x3B6E20C8u, 0x4C69105Eu, 0xD56041E4u, 0xA2677172u, 0x3C03E4D1u, 0x4B04D447u, 0xD20D85FDu, 0xA50AB56Bu,
    0x35B5A8FAu, 0x42B2986Cu, 0xDBBBC9D6u, 0xACBCF940u, 0x32D86CE3u, 0x45DF5C75u, 0xDCD60DCFu, 0xABD13D59u,
    0x26D930ACu, 0x51DE003Au, 0xC8D75180u, 0xBFD06116u, 0x21B4F4B5u, 0x56B3C423u, 0xCFBA9599u, 0xB8BDA50Fu,
    0x2802B89Eu, 0x5F058808u, 0xC60CD9B2u, 0xB10BE924u, 0x2F6F7C87u, 0x58684C11u, 0xC1611DABu, 0xB6662D3Du,
    0x76DC4190u, 0x01DB7106u, 0x98D220BCu, 0xEFD5102Au, 0x71B18589u, 0x06B6B51Fu, 0x9FBFE4A5u, 0xE8B8D433u,
    0x7807C9A2u, 0x0F00F934u, 0x9609A88Eu, 0xE10E9818u, 0x7F6A0DBBu, 0x086D3D2Du, 0x91646C97u, 0xE6635C01u,
    0x6B6B51F4u, 0x1C6C6162u, 0x856530D8u, 0xF262004Eu, 0x6C0695EDu, 0x1B01A57Bu, 0x8208F4C1u, 0xF50FC457u,
    0x65B0D9C6u, 0x12B7E950u, 0x8BBEB8EAu, 0xFCB9887Cu, 0x62DD1DDFu, 0x15DA2D49u, 0x8CD37CF3u, 0xFBD44C65u,
    0x4DB26158u, 0x3AB551CEu, 0xA3BC0074u, 0xD4BB30E2u, 0x4ADFA541u, 0x3DD895D7u, 0xA4D1C46Du, 0xD3D6F4FBu,
    0x4369E96Au, 0x346ED9FCu, 0xAD678846u, 0xDA60B8D0u, 0x44042D73u, 0x33031DE5u, 0xAA0A4C5Fu, 0xDD0D7CC9u,
    0x5005713Cu, 0x270241AAu, 0xBE0B1010u, 0xC90C2086u, 0x5768B525u, 0x206F85B3u, 0xB966D409u, 0xCE61E49Fu,
    0x5EDEF90Eu, 0x29D9C998u, 0xB0D09822u, 0xC7D7A8B4u, 0x59B33D17u, 0x2EB40D81u, 0xB7BD5C3Bu, 0xC0BA6CADu,
    0xEDB88320u, 0x9ABFB3B6u, 0x03B6E20Cu, 0x74B1D29Au, 0xEAD54739u, 0x9DD277AFu, 0x04DB2615u, 0x73DC1683u,
    0xE3630B12u, 0x94643B84u, 0x0D6D6A3Eu, 0x7A6A5AA8u, 0xE40ECF0Bu, 0x9309FF9Du, 0x0A00AE27u, 0x7D079EB1u,
    0xF00F9344u, 0x8708A3D2u, 0x1E01F268u, 0x6906C2FEu, 0xF762575Du, 0x806567CBu, 0x196C3671u, 0x6E6B06E7u,
    0xFED41B76u, 0x89D32BE0u, 0x10DA7A5Au, 0x67DD4ACCu, 0xF9B9DF6Fu, 0x8EBEEFF9u, 0x17B7BE43u, 0x60B08ED5u,
    0xD6D6A3E8u, 0xA1D1937Eu, 0x38D8C2C4u, 0x4FDFF252u, 0xD1BB67F1u, 0xA6BC5767u, 0x3FB506DDu, 0x48B2364Bu,
    0xD80D2BDAu, 0xAF0A1B4Cu, 0x36034AF6u, 0x41047A60u, 0xDF60EFC3u, 0xA867DF55u, 0x316E8EEFu, 0x4669BE79u,
    0xCB61B38Cu, 0xBC66831Au, 0x256FD2A0u, 0x5268E236u, 0xCC0C7795u, 0xBB0B4703u, 0x220216B9u, 0x5505262Fu,
    0xC5BA3BBEu, 0xB2BD0B28u, 0x2BB45A92u, 0x5CB36A04u, 0xC2D7FFA7u, 0xB5D0CF31u, 0x2CD99E8Bu, 0x5BDEAE1Du,
    0x9B64C2B0u, 0xEC63F226u, 0x756AA39Cu, 0x026D930Au, 0x9C0906A9u, 0xEB0E363Fu, 0x72076785u, 0x05005713u,
    0x95BF4A82u, 0xE2B87A14u, 0x7BB12BAEu, 0x0CB61B38u, 0x92D28E9Bu, 0xE5D5BE0Du, 0x7CDCEFB7u, 0x0BDBDF21u,
    0x86D3D2D4u, 0xF1D4E242u, 0x68DDB3F8u, 0x1FDA836Eu, 0x81BE16CDu, 0xF6B9265Bu, 0x6FB077E1u, 0x18B74777u,
    0x88085AE6u, 0xFF0F6A70u, 0x66063BCAu, 0x11010B5Cu, 0x8F659EFFu, 0xF862AE69u, 0x616BFFD3u, 0x166CCF45u,
    0xA00AE278u, 0xD70DD2EEu, 0x4E048354u, 0x3903B3C2u, 0xA7672661u, 0xD06016F7u, 0x4969474Du, 0x3E6E77DBu,
    0xAED16A4Au, 0xD9D65ADCu, 0x40DF0B66u, 0x37D83BF0u, 0xA9BCAE53u, 0xDEBB9EC5u, 0x47B2CF7Fu, 0x30B5FFE9u,
    0xBDBDF21Cu, 0xCABAC28Au, 0x53B39330u, 0x24B4A3A6u, 0xBAD03605u, 0xCDD70693u, 0x54DE5729u, 0x23D967BFu,
    0xB3667A2Eu, 0xC4614AB8u, 0x5D681B02u, 0x2A6F2B94u, 0xB40BBE37u, 0xC30C8EA1u, 0x5A05DF1Bu, 0x2D02EF8Du,
};
#endif

uint32_t rwt_crc32(const uint8_t *data, size_t len) {
    if (!data || len == 0) return 0u;
    uint32_t crc = 0xFFFFFFFFu;
    size_t i = 0;
#if defined(__ARM_FEATURE_CRC32)
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        memcpy(&w, data + i, 8);
        crc = __crc32d(crc, w);
    }
    for (; i + 4 <= len; i += 4) {
        uint32_t w;
        memcpy(&w, data + i, 4);
        crc = __crc32w(crc, w);
    }
    for (; i < len; i++) {
        crc = __crc32b(crc, data[i]);
    }
#else
    for (; i < len; i++) {
        crc = (crc >> 8) ^ RWT_CRC32_TABLE[(crc ^ data[i]) & 0xFFu];
    }
#endif
    return ~crc;
}

/* === 2D Hilbert Curve Spatial Ordering (SPEC §2) === */

/* 2D Hilbert curve index (x, y) -> d for spatial-locality physical tile layout */
static uint64_t hilbert_xy2d(uint32_t n, uint32_t x, uint32_t y) {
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
} rwt_hilbert_item_t;

static int cmp_hilbert_item(const void *a, const void *b) {
    uint64_t ka = ((const rwt_hilbert_item_t *)a)->key;
    uint64_t kb = ((const rwt_hilbert_item_t *)b)->key;
    return (ka > kb) - (ka < kb);
}

/* === Container Pack, Open & Chunk Access (SPEC §2) === */

rwt_status_t rwt_container_pack(
    const rwt_info_t *info,
    const rwt_chunk_input_t *chunks,
    uint32_t chunk_count,
    const rwt_dag_edge_t *edges,
    uint32_t edge_count,
    uint8_t **out_buf,
    size_t *out_size)
{
    if (!info || !out_buf || !out_size) return RWT_ERR_INVALID_ARG;
    if (chunk_count > 0 && !chunks) return RWT_ERR_INVALID_ARG;
    if (edge_count > 0 && !edges) return RWT_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < chunk_count; i++) {
        if (chunks[i].size > 0 && !chunks[i].data) return RWT_ERR_INVALID_ARG;
    }

    uint64_t chunk_table_off = RWT_HEADER_SIZE;
    uint64_t edge_table_off = chunk_table_off + (uint64_t)chunk_count * RWT_CHUNK_ENTRY_SIZE;
    uint64_t payload_off = align64(edge_table_off + (uint64_t)edge_count * RWT_EDGE_ENTRY_SIZE);

    uint32_t *write_order = NULL;
    if (chunk_count > 1) {
        write_order = (uint32_t *)malloc(chunk_count * sizeof(uint32_t));
        if (write_order) {
            /* Prefix placement: place RWT_CHUNK_SEQ first in payload region (SEQ_SPEC §5). */
            uint32_t seq_idx = UINT32_MAX;
            for (uint32_t i = 0; i < chunk_count; i++) {
                if (chunks[i].chunk_type == RWT_CHUNK_SEQ) {
                    seq_idx = i;
                    break;
                }
            }

            uint32_t wpos = 0;
            if (seq_idx != UINT32_MAX) {
                write_order[wpos++] = seq_idx;
            }

            uint32_t tile_start = wpos;
            uint32_t ntiles_written = 0;
            if (info->tile_size > 0 && info->width > 0 && info->height > 0) {
                uint32_t tx = (uint32_t)(((uint64_t)info->width + info->tile_size - 1u) / info->tile_size);
                uint32_t ty = (uint32_t)(((uint64_t)info->height + info->tile_size - 1u) / info->tile_size);
                uint64_t ntiles = (uint64_t)tx * (uint64_t)ty;
                bool all_tiles = (ntiles > 1 && ntiles <= chunk_count);
                for (uint32_t idx = 0; all_tiles && idx < (uint32_t)ntiles; idx++) {
                    if (chunks[idx].chunk_type != RWT_CHUNK_TILE) all_tiles = false;
                }
                if (all_tiles) {
                    uint32_t m = (tx > ty) ? tx : ty;
                    uint32_t hdim = 1;
                    while (hdim < m && hdim < RWT_HILBERT_MAX_DIM) hdim <<= 1;
                    rwt_hilbert_item_t *items = (rwt_hilbert_item_t *)malloc((size_t)ntiles * sizeof(rwt_hilbert_item_t));
                    if (items) {
                        for (uint32_t idx = 0; idx < (uint32_t)ntiles; idx++) {
                            items[idx].idx = idx;
                            items[idx].key = hilbert_xy2d(hdim, idx % tx, idx / tx);
                        }
                        qsort(items, (size_t)ntiles, sizeof(rwt_hilbert_item_t), cmp_hilbert_item);
                        for (uint32_t k = 0; k < (uint32_t)ntiles; k++) {
                            write_order[tile_start + k] = items[k].idx;
                        }
                        ntiles_written = (uint32_t)ntiles;
                        wpos += ntiles_written;
                        free(items);
                    }
                }
            }
            for (uint32_t i = ntiles_written; i < chunk_count; i++) {
                if (i == seq_idx) continue;
                write_order[wpos++] = i;
            }
        }
    }

    uint64_t cursor = payload_off;
    for (uint32_t k = 0; k < chunk_count; k++) {
        uint32_t i = write_order ? write_order[k] : k;
        cursor = align64(cursor);
        cursor += chunks[i].size;
    }

    if (cursor > (uint64_t)SIZE_MAX) {
        free(write_order);
        return RWT_ERR_OOM;
    }

    uint8_t *buf = (uint8_t *)malloc((size_t)cursor);
    if (!buf) {
        free(write_order);
        return RWT_ERR_OOM;
    }

    buf[0] = RWT_MAGIC_0;
    buf[1] = RWT_MAGIC_1;
    buf[2] = RWT_MAGIC_2;
    buf[3] = RWT_MAGIC_3;
    put_u16_le(buf + 4, RWT_VERSION);
    put_u16_le(buf + 6, info->flags);
    put_u32_le(buf + 8, info->width);
    put_u32_le(buf + 12, info->height);
    put_u16_le(buf + 16, info->tile_size);
    buf[18] = info->channels;
    buf[19] = info->bit_depth;
    buf[20] = info->wavelet_type;
    buf[21] = info->wavelet_levels;
    buf[22] = info->quality;
    buf[23] = 0;
    put_u32_le(buf + 24, chunk_count);
    put_u32_le(buf + 28, edge_count);
    put_u64_le(buf + 32, chunk_table_off);
    put_u64_le(buf + 40, edge_table_off);
    put_u64_le(buf + 48, payload_off);
    uint32_t hcrc = rwt_crc32(buf, RWT_HEADER_CRC_OFFSET);
    put_u32_le(buf + RWT_HEADER_CRC_OFFSET, hcrc);
    put_u32_le(buf + 60, 0);

    uint64_t edge_end = edge_table_off + (uint64_t)edge_count * RWT_EDGE_ENTRY_SIZE;
    if (payload_off > edge_end) {
        memset(buf + edge_end, 0, (size_t)(payload_off - edge_end));
    }

    uint64_t pcur = payload_off;
    for (uint32_t k = 0; k < chunk_count; k++) {
        uint32_t i = write_order ? write_order[k] : k;
        uint64_t aligned = align64(pcur);
        if (aligned > pcur) {
            memset(buf + pcur, 0, (size_t)(aligned - pcur));
        }
        pcur = aligned;
        uint32_t ccrc = (chunks[i].size > 0 && chunks[i].data)
            ? rwt_crc32(chunks[i].data, chunks[i].size)
            : rwt_crc32(NULL, 0);
        if (chunks[i].size > 0 && chunks[i].data) {
            memcpy(buf + pcur, chunks[i].data, chunks[i].size);
        }

        uint8_t *ce = buf + chunk_table_off + (size_t)i * RWT_CHUNK_ENTRY_SIZE;
        put_u32_le(ce + 0, chunks[i].chunk_id);
        put_u16_le(ce + 4, chunks[i].chunk_type);
        put_u16_le(ce + 6, chunks[i].flags);
        put_u64_le(ce + 8, pcur);
        put_u32_le(ce + 16, chunks[i].size);
        put_u32_le(ce + 20, ccrc);

        pcur += chunks[i].size;
    }
    free(write_order);

    for (uint32_t i = 0; i < edge_count; i++) {
        uint8_t *ee = buf + edge_table_off + (size_t)i * RWT_EDGE_ENTRY_SIZE;
        put_u32_le(ee + 0, edges[i].src_chunk_id);
        put_u32_le(ee + 4, edges[i].dst_chunk_id);
        put_u16_le(ee + 8, edges[i].edge_type);
        put_u16_le(ee + 10, edges[i].param);
    }

    *out_buf = buf;
    *out_size = (size_t)cursor;
    return RWT_OK;
}

rwt_status_t rwt_container_open(
    const uint8_t *buf,
    size_t size,
    rwt_container_view_t *out_view)
{
    if (!buf || !out_view) return RWT_ERR_INVALID_ARG;
    memset(out_view, 0, sizeof(*out_view));

    if (size < RWT_HEADER_SIZE) return RWT_ERR_CORRUPT;
    if (buf[0] != RWT_MAGIC_0 || buf[1] != RWT_MAGIC_1 ||
        buf[2] != RWT_MAGIC_2 || buf[3] != RWT_MAGIC_3) {
        return RWT_ERR_BAD_MAGIC;
    }

    uint16_t version = get_u16_le(buf + 4);
    if (version != RWT_VERSION) return RWT_ERR_UNSUPPORTED;

    uint32_t stored_hcrc = get_u32_le(buf + RWT_HEADER_CRC_OFFSET);
    if (rwt_crc32(buf, RWT_HEADER_CRC_OFFSET) != stored_hcrc) return RWT_ERR_CRC_MISMATCH;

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

    uint64_t chunk_table_off = get_u64_le(buf + 32);
    uint64_t edge_table_off = get_u64_le(buf + 40);

    uint64_t chunk_table_bytes = (uint64_t)info.chunk_count * RWT_CHUNK_ENTRY_SIZE;
    uint64_t edge_table_bytes = (uint64_t)info.edge_count * RWT_EDGE_ENTRY_SIZE;
    if (chunk_table_off > size || chunk_table_bytes > size - chunk_table_off) {
        return RWT_ERR_CORRUPT;
    }
    if (edge_table_off > size || edge_table_bytes > size - edge_table_off) {
        return RWT_ERR_CORRUPT;
    }

    rwt_chunk_entry_t *chunks = NULL;
    if (info.chunk_count > 0) {
        chunks = (rwt_chunk_entry_t *)malloc((size_t)info.chunk_count * sizeof(rwt_chunk_entry_t));
        if (!chunks) return RWT_ERR_OOM;
        for (uint32_t i = 0; i < info.chunk_count; i++) {
            const uint8_t *ce = buf + chunk_table_off + (size_t)i * RWT_CHUNK_ENTRY_SIZE;
            chunks[i].chunk_id = get_u32_le(ce + 0);
            chunks[i].chunk_type = get_u16_le(ce + 4);
            chunks[i].flags = get_u16_le(ce + 6);
            chunks[i].payload_offset = get_u64_le(ce + 8);
            chunks[i].payload_size = get_u32_le(ce + 16);
            chunks[i].crc32 = get_u32_le(ce + 20);
            if (chunks[i].payload_offset > size ||
                chunks[i].payload_size > size - chunks[i].payload_offset) {
                free(chunks);
                return RWT_ERR_CORRUPT;
            }
        }
    }

    rwt_dag_edge_t *edges = NULL;
    if (info.edge_count > 0) {
        edges = (rwt_dag_edge_t *)malloc((size_t)info.edge_count * sizeof(rwt_dag_edge_t));
        if (!edges) {
            free(chunks);
            return RWT_ERR_OOM;
        }
        for (uint32_t i = 0; i < info.edge_count; i++) {
            const uint8_t *ee = buf + edge_table_off + (size_t)i * RWT_EDGE_ENTRY_SIZE;
            edges[i].src_chunk_id = get_u32_le(ee + 0);
            edges[i].dst_chunk_id = get_u32_le(ee + 4);
            edges[i].edge_type = get_u16_le(ee + 8);
            edges[i].param = get_u16_le(ee + 10);
        }
    }

    out_view->info = info;
    out_view->base = buf;
    out_view->total_size = size;
    out_view->chunks = chunks;
    out_view->edges = edges;
    return RWT_OK;
}

void rwt_container_close(rwt_container_view_t *view) {
    if (!view) return;
    free(view->chunks);
    free(view->edges);
    memset(view, 0, sizeof(*view));
}

rwt_status_t rwt_container_get_chunk(
    const rwt_container_view_t *view,
    uint32_t index,
    bool verify_crc,
    const uint8_t **out_ptr,
    uint32_t *out_size)
{
    if (!view || !out_ptr || !out_size) return RWT_ERR_INVALID_ARG;
    if (index >= view->info.chunk_count) return RWT_ERR_INVALID_ARG;

    const rwt_chunk_entry_t *ce = &view->chunks[index];
    const uint8_t *ptr = view->base + ce->payload_offset;
    if (verify_crc) {
        if (rwt_crc32(ptr, ce->payload_size) != ce->crc32) {
            return RWT_ERR_CRC_MISMATCH;
        }
    }
    *out_ptr = ptr;
    *out_size = ce->payload_size;
    return RWT_OK;
}

static int cmp_byte_range_offset(const void *a, const void *b) {
    const rwt_byte_range_t *ra = (const rwt_byte_range_t *)a;
    const rwt_byte_range_t *rb = (const rwt_byte_range_t *)b;
    if (ra->offset < rb->offset) return -1;
    if (ra->offset > rb->offset) return 1;
    if (ra->size < rb->size) return -1;
    if (ra->size > rb->size) return 1;
    return 0;
}

rwt_status_t rwt_container_roi_ranges(
    const uint8_t *header_and_tables_buf,
    size_t buf_size,
    rwt_rect_t roi,
    rwt_byte_range_t *out_ranges,
    uint32_t max_ranges,
    uint32_t *out_count)
{
    if (!header_and_tables_buf || !out_count) return RWT_ERR_INVALID_ARG;
    *out_count = 0;
    if (roi.width == 0 || roi.height == 0) return RWT_ERR_INVALID_ARG;

    if (buf_size < RWT_HEADER_SIZE) return RWT_ERR_CORRUPT;
    if (header_and_tables_buf[0] != RWT_MAGIC_0 ||
        header_and_tables_buf[1] != RWT_MAGIC_1 ||
        header_and_tables_buf[2] != RWT_MAGIC_2 ||
        header_and_tables_buf[3] != RWT_MAGIC_3) {
        return RWT_ERR_BAD_MAGIC;
    }

    uint16_t version = get_u16_le(header_and_tables_buf + 4);
    if (version != RWT_VERSION) return RWT_ERR_UNSUPPORTED;

    uint32_t stored_hcrc = get_u32_le(header_and_tables_buf + RWT_HEADER_CRC_OFFSET);
    if (rwt_crc32(header_and_tables_buf, RWT_HEADER_CRC_OFFSET) != stored_hcrc) {
        return RWT_ERR_CRC_MISMATCH;
    }

    uint32_t width = get_u32_le(header_and_tables_buf + 8);
    uint32_t height = get_u32_le(header_and_tables_buf + 12);
    uint16_t tile_size = get_u16_le(header_and_tables_buf + 16);
    uint32_t chunk_count = get_u32_le(header_and_tables_buf + 24);
    uint64_t chunk_table_off = get_u64_le(header_and_tables_buf + 32);

    if (width == 0 || height == 0 || tile_size == 0 || tile_size > 512u) {
        return RWT_ERR_CORRUPT;
    }
    if (roi.x >= width || roi.y >= height ||
        roi.width > width - roi.x || roi.height > height - roi.y) {
        return RWT_ERR_INVALID_ARG;
    }

    uint64_t tx64 = ((uint64_t)width + (uint64_t)tile_size - 1ull) / (uint64_t)tile_size;
    uint64_t ty64 = ((uint64_t)height + (uint64_t)tile_size - 1ull) / (uint64_t)tile_size;
    if (tx64 > UINT32_MAX || ty64 > UINT32_MAX || tx64 > UINT32_MAX / ty64) {
        return RWT_ERR_CORRUPT;
    }
    uint32_t tiles_x = (uint32_t)tx64;
    uint32_t total_tiles = (uint32_t)(tx64 * ty64);
    if (chunk_count < total_tiles) return RWT_ERR_CORRUPT;

    uint64_t need_table_bytes = (uint64_t)total_tiles * RWT_CHUNK_ENTRY_SIZE;
    if (chunk_table_off > (uint64_t)buf_size ||
        need_table_bytes > (uint64_t)buf_size - chunk_table_off) {
        return RWT_ERR_BUFFER_TOO_SMALL;
    }

    uint32_t gx0 = roi.x / tile_size;
    uint32_t gy0 = roi.y / tile_size;
    uint32_t gx1 = (roi.x + roi.width - 1u) / tile_size;
    uint32_t gy1 = (roi.y + roi.height - 1u) / tile_size;
    uint32_t roi_tiles_x = gx1 - gx0 + 1u;
    uint32_t roi_tiles_y = gy1 - gy0 + 1u;
    uint32_t roi_total = roi_tiles_x * roi_tiles_y;

    *out_count = roi_total;
    if (!out_ranges) return RWT_OK;
    if (max_ranges < roi_total) return RWT_ERR_BUFFER_TOO_SMALL;

    uint32_t pos = 0;
    for (uint32_t gy = gy0; gy <= gy1; gy++) {
        for (uint32_t gx = gx0; gx <= gx1; gx++) {
            uint32_t idx = gy * tiles_x + gx;
            const uint8_t *ce = header_and_tables_buf + (size_t)chunk_table_off +
                                (size_t)idx * RWT_CHUNK_ENTRY_SIZE;
            uint64_t off = get_u64_le(ce + 8);
            uint32_t sz = get_u32_le(ce + 16);
            if (off > UINT64_MAX - (uint64_t)sz) {
                *out_count = 0;
                return RWT_ERR_CORRUPT;
            }
            out_ranges[pos].offset = off;
            out_ranges[pos].size = sz;
            out_ranges[pos].chunk_index = idx;
            pos++;
        }
    }

    if (roi_total > 1u) {
        qsort(out_ranges, roi_total, sizeof(rwt_byte_range_t), cmp_byte_range_offset);
    }
    return RWT_OK;
}

rwt_status_t rwt_merge_byte_ranges(
    rwt_byte_range_t *ranges,
    uint32_t count,
    uint64_t max_gap_bytes,
    uint32_t *out_merged_count)
{
    if (!out_merged_count) return RWT_ERR_INVALID_ARG;
    *out_merged_count = 0;
    if (count == 0) return RWT_OK;
    if (!ranges) return RWT_ERR_INVALID_ARG;

    if (count > 1u) {
        qsort(ranges, count, sizeof(rwt_byte_range_t), cmp_byte_range_offset);
    }

    if (ranges[0].offset > UINT64_MAX - (uint64_t)ranges[0].size) {
        return RWT_ERR_CORRUPT;
    }

    uint32_t dst = 0;
    for (uint32_t i = 1u; i < count; i++) {
        if (ranges[i].offset > UINT64_MAX - (uint64_t)ranges[i].size) {
            return RWT_ERR_CORRUPT;
        }
        uint64_t cur_end = ranges[dst].offset + (uint64_t)ranges[dst].size;
        uint64_t next_off = ranges[i].offset;
        uint64_t next_end = next_off + (uint64_t)ranges[i].size;
        bool within_gap = (next_off <= cur_end) || ((next_off - cur_end) <= max_gap_bytes);
        uint64_t merged_end = (next_end > cur_end) ? next_end : cur_end;
        uint64_t merged_sz = merged_end - ranges[dst].offset;
        if (within_gap && merged_sz <= (uint64_t)UINT32_MAX) {
            ranges[dst].size = (uint32_t)merged_sz;
        } else {
            dst++;
            ranges[dst] = ranges[i];
        }
    }
    *out_merged_count = dst + 1u;
    return RWT_OK;
}
