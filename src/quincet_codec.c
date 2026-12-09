/* SPDX-License-Identifier: Apache-2.0 OR MIT */
#ifdef QUINCET_NO_SIMD
#define QNC_VARIANT(fn) qnc_baseline_##fn
#else
#define QNC_VARIANT(fn) qnc_avx2_##fn
#endif

#define quincet_init                QNC_VARIANT(init)
#define quincet_max_compressed_size QNC_VARIANT(max_compressed_size)
#define quincet_get_info            QNC_VARIANT(get_info)
#define quincet_encode              QNC_VARIANT(encode)
#define quincet_decode              QNC_VARIANT(decode)
#define quincet_decode_tile         QNC_VARIANT(decode_tile)
#define quincet_decode_crop         QNC_VARIANT(decode_crop)
#define QUINCET_IMPLEMENTATION
#include "quincet_dispatch.h"

#ifdef QUINCET_NO_SIMD
const QncCodec qnc_baseline = QNC_CODEC_INITIALIZER;
#elif QUINCET_USE_AVX2 && QUINCET_USE_BMI2
const QncCodec qnc_avx2 = QNC_CODEC_INITIALIZER;
#else
#error "The fast Quincet codec requires an x86-64 target with AVX2 and BMI2"
#endif
