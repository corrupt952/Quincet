CC      ?= cc
CFLAGS  ?= -O3 -std=c11 -Wall -Wextra -Werror
INC     := -Iinclude
LDFLAGS := -lm
SIMD_DISPATCH ?= 0

BUILD_DIR := build
CLI_BIN   := $(BUILD_DIR)/quincet
TEST_BIN  := $(BUILD_DIR)/test_quincet
TEST_SCAL := $(BUILD_DIR)/test_quincet_scalar
TEST_SAN  := $(BUILD_DIR)/test_quincet_san
CLI_HEADERS := include/quincet.h src/quincet_dispatch.h

.PHONY: all cli test test-scalar test-san test-dispatch clean

all: cli

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

cli: $(CLI_BIN)

# Mode switches can share a timestamp.
ifneq ($(shell cat $(BUILD_DIR)/cli.mode 2>/dev/null),$(SIMD_DISPATCH))
.PHONY: $(CLI_BIN)
endif

ifeq ($(SIMD_DISPATCH),1)
# Host tuning or LTO can introduce AVX2 before the CPU check.
DISPATCH_FLAGS := $(filter-out -m% -flto% -Ofast -ffast-math,$(CFLAGS)) -march=x86-64 -mtune=generic -ffp-contract=off $(INC)
DISPATCH_OBJS := $(BUILD_DIR)/quincet_dispatch.o $(BUILD_DIR)/quincet_baseline.o $(BUILD_DIR)/quincet_avx2.o

$(BUILD_DIR)/quincet_baseline.o: src/quincet_codec.c $(CLI_HEADERS) | $(BUILD_DIR)
	$(CC) $(DISPATCH_FLAGS) -DQUINCET_NO_SIMD -c $< -o $@

$(BUILD_DIR)/quincet_avx2.o: src/quincet_codec.c $(CLI_HEADERS) | $(BUILD_DIR)
	$(CC) $(DISPATCH_FLAGS) -mavx2 -mbmi2 -c $< -o $@

$(BUILD_DIR)/quincet_dispatch.o: src/quincet_dispatch.c $(CLI_HEADERS) | $(BUILD_DIR)
	$(CC) $(DISPATCH_FLAGS) -c $< -o $@

$(CLI_BIN): src/quincet_cli.c $(CLI_HEADERS) $(DISPATCH_OBJS) | $(BUILD_DIR)
	$(CC) $(DISPATCH_FLAGS) -DQUINCET_CLI_DISPATCH $< $(DISPATCH_OBJS) -o $@ $(LDFLAGS)
	@echo 1 > $(BUILD_DIR)/cli.mode

$(BUILD_DIR)/test_quincet_dispatch: tests/test_quincet.c $(CLI_HEADERS) $(DISPATCH_OBJS)
	$(CC) $(DISPATCH_FLAGS) -DQUINCET_CLI_DISPATCH $< $(DISPATCH_OBJS) -o $@ $(LDFLAGS)

test-dispatch: $(CLI_BIN) $(BUILD_DIR)/test_quincet_dispatch
	$(CLI_BIN) --backend
	$(BUILD_DIR)/test_quincet_dispatch
else
$(CLI_BIN): src/quincet_cli.c $(CLI_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(INC) src/quincet_cli.c -o $@ $(LDFLAGS)
	@echo 0 > $(BUILD_DIR)/cli.mode

test-dispatch:
	$(MAKE) SIMD_DISPATCH=1 test-dispatch
endif

$(TEST_BIN): tests/test_quincet.c include/quincet.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(INC) tests/test_quincet.c -o $@ $(LDFLAGS)

$(TEST_SCAL): tests/test_quincet.c include/quincet.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -DQUINCET_NO_SIMD $(INC) tests/test_quincet.c -o $@ $(LDFLAGS)

$(TEST_SAN): tests/test_quincet.c include/quincet.h | $(BUILD_DIR)
	$(CC) -O1 -g -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer $(INC) tests/test_quincet.c -o $@ $(LDFLAGS)

test: $(TEST_BIN) $(TEST_SCAL)
	./$(TEST_BIN)
	./$(TEST_SCAL)

test-san: $(TEST_SAN)
	./$(TEST_SAN)

clean:
	rm -rf $(BUILD_DIR)
