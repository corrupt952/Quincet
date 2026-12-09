CC ?= cc
CFLAGS ?= -std=c11 -O3 -Wall -Wextra -Wpedantic -Iinclude -pthread
LDFLAGS ?= -lm -pthread

ASAN_FLAGS = -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -Wall -Wextra -Iinclude -pthread
ASAN_LDFLAGS = -fsanitize=address,undefined -lm -pthread
TSAN_FLAGS = -std=c11 -O1 -g -fsanitize=thread -fno-omit-frame-pointer -Wall -Wextra -Iinclude -pthread
TSAN_LDFLAGS = -fsanitize=thread -lm -pthread

CORE_SRCS = src/entropy.c src/transform.c src/container.c src/codec.c src/seq.c
BIN = build/ranset

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  SHLIB = build/libranset.dylib
  SHLIB_FLAGS = -dynamiclib -fPIC
else
  SHLIB = build/libranset.so
  SHLIB_FLAGS = -shared -fPIC
endif

.PHONY: all lib test test-asan test-tsan test-cli single-header format clean

all: $(BIN) $(SHLIB)

build:
	mkdir -p build

$(BIN): build $(CORE_SRCS) src/rwt_internal.h src/cli.c include/ranset.h
	$(CC) $(CFLAGS) $(CORE_SRCS) src/cli.c -o $(BIN) $(LDFLAGS)

lib: $(SHLIB)

$(SHLIB): build $(CORE_SRCS) src/rwt_internal.h include/ranset.h
	$(CC) $(CFLAGS) $(SHLIB_FLAGS) $(CORE_SRCS) -o $(SHLIB) $(LDFLAGS)

test: build
	$(CC) $(CFLAGS) src/entropy.c tests/test_entropy.c -o build/test_entropy $(LDFLAGS)
	./build/test_entropy
	$(CC) $(CFLAGS) src/transform.c tests/test_transform.c -o build/test_transform $(LDFLAGS)
	./build/test_transform
	$(CC) $(CFLAGS) src/container.c tests/test_container.c -o build/test_container $(LDFLAGS)
	./build/test_container
	$(CC) $(CFLAGS) $(CORE_SRCS) tests/test_codec.c -o build/test_codec $(LDFLAGS)
	./build/test_codec
	$(CC) $(CFLAGS) $(CORE_SRCS) tests/test_seq.c -o build/test_seq $(LDFLAGS)
	./build/test_seq

test-asan: build
	$(CC) $(ASAN_FLAGS) src/entropy.c tests/test_entropy.c -o build/test_entropy_asan $(ASAN_LDFLAGS)
	./build/test_entropy_asan
	$(CC) $(ASAN_FLAGS) src/transform.c tests/test_transform.c -o build/test_transform_asan $(ASAN_LDFLAGS)
	./build/test_transform_asan
	$(CC) $(ASAN_FLAGS) src/container.c tests/test_container.c -o build/test_container_asan $(ASAN_LDFLAGS)
	./build/test_container_asan
	$(CC) $(ASAN_FLAGS) $(CORE_SRCS) tests/test_codec.c -o build/test_codec_asan $(ASAN_LDFLAGS)
	./build/test_codec_asan
	$(CC) $(ASAN_FLAGS) $(CORE_SRCS) tests/test_seq.c -o build/test_seq_asan $(ASAN_LDFLAGS)
	./build/test_seq_asan

test-tsan: build
	$(CC) $(TSAN_FLAGS) $(CORE_SRCS) tests/test_codec.c -o build/test_codec_tsan $(TSAN_LDFLAGS)
	./build/test_codec_tsan
	$(CC) $(TSAN_FLAGS) $(CORE_SRCS) tests/test_seq.c -o build/test_seq_tsan $(TSAN_LDFLAGS)
	./build/test_seq_tsan

test-cli: build $(SHLIB)
	$(CC) $(ASAN_FLAGS) $(CORE_SRCS) src/cli.c -o build/ranset_asan $(ASAN_LDFLAGS)
	printf '%s\n' \
		'import ctypes, pathlib, shutil, subprocess, sys, tempfile' \
		'class Img(ctypes.Structure):' \
		'    _fields_ = [("w", ctypes.c_uint32), ("h", ctypes.c_uint32), ("ch", ctypes.c_uint8), ("bd", ctypes.c_uint8), ("data", ctypes.POINTER(ctypes.c_uint8)), ("fp", ctypes.c_uint8)]' \
		'd = pathlib.Path(tempfile.mkdtemp(prefix="rwt_cli_"))' \
		'try:' \
		'    ppm, rwt, dec, roi, sc = d/"in.ppm", d/"out.rwt", d/"dec.ppm", d/"roi.ppm", d/"sc.ppm"' \
		'    ppm.write_bytes(b"P6\n64 64\n255\n" + bytes((i * 7) & 255 for i in range(64 * 64 * 3)))' \
		'    subprocess.run(["./build/ranset_asan", "encode", str(ppm), str(rwt), "-q", "100"], check=True)' \
		'    subprocess.run(["./build/ranset_asan", "info", str(rwt)], check=True)' \
		'    subprocess.run(["./build/ranset_asan", "decode", str(rwt), str(dec)], check=True)' \
		'    assert ppm.read_bytes() == dec.read_bytes()' \
		'    subprocess.run(["./build/ranset_asan", "decode", str(rwt), str(roi), "--roi", "8,8,32,32"], check=True)' \
		'    subprocess.run(["./build/ranset_asan", "decode", str(rwt), str(sc), "--scale", "2"], check=True)' \
		'    subprocess.run(["./build/ranset_asan", "decode", str(rwt), str(roi), "--roi", "0,0,16,16", "--scale", "2"], check=True)' \
		'    roi_sc_bytes = roi.read_bytes()' \
		'    assert roi_sc_bytes.startswith(b"P6\n8 8\n255\n") and len(roi_sc_bytes) == len(b"P6\n8 8\n255\n") + 8 * 8 * 3' \
		'    assert subprocess.run(["./build/ranset_asan", "encode", str(ppm), str(rwt), "-q", "256"]).returncode != 0' \
		'    lib = ctypes.CDLL(sys.argv[1]); libc = ctypes.CDLL(None); libc.free.argtypes = [ctypes.c_void_p]' \
		'    lib.rwt_encode.argtypes = [ctypes.POINTER(Img), ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t)]' \
		'    g = (ctypes.c_uint8 * (32 * 32))(*[(i * 5) & 255 for i in range(32 * 32)])' \
		'    out_p, out_s = ctypes.POINTER(ctypes.c_uint8)(), ctypes.c_size_t(0)' \
		'    assert lib.rwt_encode(ctypes.byref(Img(32, 32, 1, 8, g, 0)), None, ctypes.byref(out_p), ctypes.byref(out_s)) == 0' \
		'    g_rwt, g_ppm = d/"gray.rwt", d/"gray.ppm"; g_rwt.write_bytes(ctypes.string_at(out_p, out_s.value)); libc.free(out_p)' \
		'    subprocess.run(["./build/ranset_asan", "decode", str(g_rwt), str(g_ppm)], check=True)' \
		'    f16 = (ctypes.c_uint8 * (16 * 16 * 2))(*([0x00, 0x3C] * (16 * 16)))' \
		'    out_p, out_s = ctypes.POINTER(ctypes.c_uint8)(), ctypes.c_size_t(0)' \
		'    assert lib.rwt_encode(ctypes.byref(Img(16, 16, 1, 16, f16, 1)), None, ctypes.byref(out_p), ctypes.byref(out_s)) == 0' \
		'    f_rwt = d/"fp16.rwt"; f_rwt.write_bytes(ctypes.string_at(out_p, out_s.value)); libc.free(out_p)' \
		'    assert "float16" in subprocess.check_output(["./build/ranset_asan", "info", str(f_rwt)], text=True)' \
		'    assert subprocess.run(["./build/ranset_asan", "decode", str(f_rwt), str(dec)]).returncode != 0' \
		'    ppm2, seq_rwt, sdec, sroi = d/"in2.ppm", d/"seq.rwt", d/"sdec.ppm", d/"sroi.ppm"' \
		'    ppm2.write_bytes(b"P6\n64 64\n255\n" + bytes((i * 11 + 3) & 255 for i in range(64 * 64 * 3)))' \
		'    subprocess.run(["./build/ranset_asan", "seq-pack", str(seq_rwt), str(ppm), str(ppm2), "-q", "100", "--dedup", "--fps", "24/1"], check=True)' \
		'    sinfo = subprocess.check_output(["./build/ranset_asan", "seq-info", str(seq_rwt)], text=True)' \
		'    assert "Frames     : 2" in sinfo and "DEDUP_TILES" in sinfo' \
		'    subprocess.run(["./build/ranset_asan", "seq-decode", str(seq_rwt), str(sdec), "--frame", "1", "--verify-crc"], check=True)' \
		'    assert ppm2.read_bytes() == sdec.read_bytes()' \
		'    subprocess.run(["./build/ranset_asan", "seq-decode", str(seq_rwt), str(sroi), "--frame", "1", "--roi", "8,8,32,32", "--scale", "2"], check=True)' \
		'    sroi_b = sroi.read_bytes()' \
		'    assert sroi_b.startswith(b"P6\n16 16\n255\n") and len(sroi_b) == len(b"P6\n16 16\n255\n") + 16 * 16 * 3' \
		'    print("[PASS] CLI integration tests (ASan)")' \
		'finally:' \
		'    shutil.rmtree(d, ignore_errors=True)' | python3 - "./$(SHLIB)"

single-header: build
	python3 scripts/make_single_header.py
	printf '%s\n' \
		'#define RANSET_IMPLEMENTATION' \
		'#include "ranset.h"' \
		'#include <assert.h>' \
		'#include <stdio.h>' \
		'int main(void) {' \
		'  uint8_t px[64*64*3];' \
		'  for (int i = 0; i < 64*64*3; i++) px[i] = (uint8_t)(i * 7);' \
		'  rwt_image_t img = {64, 64, 3, 8, px, 0};' \
		'  uint8_t *buf = NULL; size_t sz = 0;' \
		'  assert(rwt_encode(&img, NULL, &buf, &sz) == RWT_OK);' \
		'  rwt_image_t dec;' \
		'  assert(rwt_decode(buf, sz, NULL, &dec) == RWT_OK);' \
		'  assert(dec.width == 64 && dec.height == 64);' \
		'  rwt_image_free(&dec); free(buf);' \
		'  printf("[PASS] single-header dist/ranset.h standalone build & roundtrip\n");' \
		'  return 0;' \
		'}' | $(CC) -std=c11 -O3 -Wall -Wextra -Wpedantic -Idist -pthread -x c - -o build/test_single_header $(LDFLAGS)
	./build/test_single_header

format:
	clang-format -i include/*.h src/*.c tests/*.h tests/*.c

clean:
	rm -rf build
