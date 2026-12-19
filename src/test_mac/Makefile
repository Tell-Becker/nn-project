TARGET = test_mac
RISCV_CC ?= $(if $(wildcard $(HOME)/riscv/bin/riscv64-unknown-elf-gcc),$(HOME)/riscv/bin/riscv64-unknown-elf-gcc,riscv64-unknown-elf-gcc)
OBJDUMP ?= $(if $(wildcard $(HOME)/riscv/bin/riscv64-unknown-elf-objdump),$(HOME)/riscv/bin/riscv64-unknown-elf-objdump,riscv64-unknown-elf-objdump)
SPIKE ?= $(if $(wildcard $(HOME)/riscv/riscv-isa-sim/build/spike),$(HOME)/riscv/riscv-isa-sim/build/spike,spike)
SPIKE_LIBDIR ?= $(HOME)/riscv/riscv-isa-sim/build
NM ?= $(if $(wildcard $(HOME)/riscv/bin/riscv64-unknown-elf-nm),$(HOME)/riscv/bin/riscv64-unknown-elf-nm,riscv64-unknown-elf-nm)
WALLY_BENCH_DIR ?= ../../build/wally-projection

COMMON_CFLAGS = -gdwarf-2 -march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany \
	-nostdlib -static -lm -fno-tree-loop-distribute-patterns \
	-ffunction-sections -fdata-sections -Wl,--gc-sections
CFLAGS_B0 ?= $(COMMON_CFLAGS) -O0
CFLAGS_B1 ?= $(COMMON_CFLAGS) -O2
SOURCES = $(TARGET).c ../common/crt.S ../common/syscalls.c

.PHONY: all xqmac8-host-test xqmac8-spike-test \
	xrequant8-host-test xrequant8-spike-test xqmac8-matrix-test \
	projection-benchmark projection-test profile-projection \
	wally-projection-bench wally-projection-cpi-bench wally-cache-study-bench \
	wally-cache-attention-study-bench \
	attention-qk-benchmark attention-qk-test \
	profile-attention-qk wally-attention-qk-bench quantized-projection-test \
	profile-quantized-projection wally-quantized-projection-bench \
	checkpoint-query-test profile-checkpoint-query wally-checkpoint-query-bench \
	checkpoint-attention-test profile-checkpoint-attention \
	profile-checkpoint-softmax profile-checkpoint-output clean

ATTENTION_QK_DEFINES = -DTOKENS=197 -DINPUT_FEATURES=64 \
	-DOUTPUT_FEATURES=197 -DBATCHES=3 -DATTENTION_QK_BENCH
ATTENTION_QK_MACS = 7451328
QUANTIZED_DIR = ../../build/quantized-projection
QUERY_DIR = ../../build/query-projection
QUERY_FIXTURE ?= ../../build/deit_tiny_layer0_query_w8a8.npz
PYTHON ?= $(if $(wildcard ../../.venv/bin/python),$(abspath ../../.venv/bin/python),python3)
QUERY_FLAGS = -DCHECKPOINT_FIXTURE -I$(QUERY_DIR)
ATTENTION_DIR = ../../build/checkpoint-attention
ATTENTION_QUERY_FIXTURE ?= ../../build/deit_tiny_layer0_query_w8a8.npz
ATTENTION_KEY_FIXTURE ?= ../../build/deit_tiny_layer0_key_w8a8.npz
ATTENTION_VALUE_FIXTURE ?= ../../build/deit_tiny_layer0_value_w8a8.npz
ATTENTION_OUTPUT_FIXTURE ?= ../../build/deit_tiny_layer0_attention_output_w8a8.npz
BLOCK_DIR = ../../build/checkpoint-block
BLOCK_FIXTURE ?= ../../build/deit_tiny_layer0_block.npz
BLOCK_PREVIOUS_OUTPUT ?=
ENCODER_DIR ?= ../../build/checkpoint-encoder
ENCODER_BUILD_DIR ?= $(ENCODER_DIR)
ENCODER_LAYERS ?= 0 1 2 3 4 5 6 7 8 9 10 11
ENCODER_DEFINES ?= -DUSE_XREQUANT8
ENCODER_OBJECTS = $(foreach layer,$(ENCODER_LAYERS),$(ENCODER_BUILD_DIR)/layer$(layer)/block.o)

all: $(TARGET) $(TARGET)_B1 $(TARGET).objdump $(TARGET)_B1.objdump

xqmac8-host-test xrequant8-host-test: custom_isa_ref_test
	./custom_isa_ref_test

xqmac8-spike-test xrequant8-spike-test: custom_isa_spike_test
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac $<

xqmac8-matrix-test: matrix_xqmac8_B0 matrix_xqmac8_B1 matrix_xqmac8_X1
	$(SPIKE) --isa=rv64imc_zicsr matrix_xqmac8_B0
	$(SPIKE) --isa=rv64imc_zicsr matrix_xqmac8_B1
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac matrix_xqmac8_X1

projection-benchmark: projection_B0 projection_B1 projection_X1

projection-test: projection-benchmark
	$(SPIKE) --isa=rv64imc_zicsr projection_B0
	$(SPIKE) --isa=rv64imc_zicsr projection_B1
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac projection_X1

profile-projection: projection-benchmark
	python3 ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf projection_B0 \
		--function matrix_multiply_scalar_transposed --configuration B0 \
		--compiler-flags "$(CFLAGS_B0)" --work-units 7262208 \
		--output ../../results/projection_B0.json
	python3 ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf projection_B1 \
		--function matrix_multiply_scalar_transposed --configuration B1 \
		--compiler-flags "$(CFLAGS_B1)" --work-units 7262208 \
		--output ../../results/projection_B1.json
	python3 ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf projection_X1 \
		--function matrix_multiply_xqmac8_transposed --configuration X1 \
		--compiler-flags "$(CFLAGS_B1) -DUSE_XQMAC8" --work-units 7262208 \
		--extension xqmac --libdir "$(SPIKE_LIBDIR)" \
		--output ../../results/projection_X1.json

attention-qk-benchmark: attention_qk_B0 attention_qk_B1 attention_qk_X1

attention-qk-test: attention-qk-benchmark
	$(SPIKE) --isa=rv64imc_zicsr attention_qk_B0
	$(SPIKE) --isa=rv64imc_zicsr attention_qk_B1
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac attention_qk_X1

profile-attention-qk: attention-qk-benchmark
	python3 ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf attention_qk_B0 \
		--function matrix_multiply_scalar_transposed \
		--configuration attention_qk_B0 \
		--compiler-flags "$(CFLAGS_B0) $(ATTENTION_QK_DEFINES)" \
		--work-units $(ATTENTION_QK_MACS) \
		--output ../../results/attention_qk_B0.json
	python3 ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf attention_qk_B1 \
		--function matrix_multiply_scalar_transposed \
		--configuration attention_qk_B1 \
		--compiler-flags "$(CFLAGS_B1) $(ATTENTION_QK_DEFINES) -DMATRIX_B1" \
		--work-units $(ATTENTION_QK_MACS) \
		--output ../../results/attention_qk_B1.json
	python3 ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf attention_qk_X1 \
		--function matrix_multiply_xqmac8_transposed \
		--configuration attention_qk_X1 \
		--compiler-flags "$(CFLAGS_B1) $(ATTENTION_QK_DEFINES) -DUSE_XQMAC8" \
		--work-units $(ATTENTION_QK_MACS) \
		--extension xqmac --libdir "$(SPIKE_LIBDIR)" \
		--output ../../results/attention_qk_X1.json

$(QUANTIZED_DIR)/quantized_X1: quantized_projection.c quantized_projection_kernel.h custom_isa.h \
		custom_isa_ref.h ../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) -T../common/test.ld -I../common -o $@ $< \
		../common/crt.S ../common/syscalls.c

$(QUANTIZED_DIR)/quantized_X2: quantized_projection.c quantized_projection_kernel.h custom_isa.h \
		custom_isa_ref.h ../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) -DUSE_XREQUANT8 -T../common/test.ld \
		-I../common -o $@ $< ../common/crt.S ../common/syscalls.c

quantized-projection-test: $(QUANTIZED_DIR)/quantized_X1 $(QUANTIZED_DIR)/quantized_X2
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac $(QUANTIZED_DIR)/quantized_X1
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac $(QUANTIZED_DIR)/quantized_X2

profile-quantized-projection: $(QUANTIZED_DIR)/quantized_X1 $(QUANTIZED_DIR)/quantized_X2
	python3 ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf $(QUANTIZED_DIR)/quantized_X1 \
		--function quantized_projection --configuration quantized_X1 \
		--compiler-flags "$(CFLAGS_B1)" --work-units 37824 \
		--extension xqmac --libdir "$(SPIKE_LIBDIR)" \
		--output ../../results/quantized_X1.json
	python3 ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf $(QUANTIZED_DIR)/quantized_X2 \
		--function quantized_projection --configuration quantized_X2 \
		--compiler-flags "$(CFLAGS_B1) -DUSE_XREQUANT8" --work-units 37824 \
		--extension xqmac --libdir "$(SPIKE_LIBDIR)" \
		--output ../../results/quantized_X2.json

$(QUERY_DIR)/query_fixture.h: $(QUERY_FIXTURE) \
		../../scripts/prepare_query_projection_baremetal.py \
		../../scripts/deit_tiny_quantization.py
	$(PYTHON) ../../scripts/prepare_query_projection_baremetal.py \
		--fixture "$(QUERY_FIXTURE)" --output-dir "$(QUERY_DIR)"

$(QUERY_DIR)/query_B1: quantized_projection.c quantized_projection_kernel.h custom_isa.h custom_isa_ref.h \
		$(QUERY_DIR)/query_fixture.h ../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	$(RISCV_CC) $(CFLAGS_B1) $(QUERY_FLAGS) -DUSE_SCALAR_MAC \
		-T../common/test.ld -I../common -o $@ $< ../common/crt.S ../common/syscalls.c

$(QUERY_DIR)/query_X1: quantized_projection.c quantized_projection_kernel.h custom_isa.h custom_isa_ref.h \
		$(QUERY_DIR)/query_fixture.h ../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	$(RISCV_CC) $(CFLAGS_B1) $(QUERY_FLAGS) \
		-T../common/test.ld -I../common -o $@ $< ../common/crt.S ../common/syscalls.c

$(QUERY_DIR)/query_X2: quantized_projection.c quantized_projection_kernel.h custom_isa.h custom_isa_ref.h \
		$(QUERY_DIR)/query_fixture.h ../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	$(RISCV_CC) $(CFLAGS_B1) $(QUERY_FLAGS) -DUSE_XREQUANT8 \
		-T../common/test.ld -I../common -o $@ $< ../common/crt.S ../common/syscalls.c

checkpoint-query-test: $(QUERY_DIR)/query_B1 $(QUERY_DIR)/query_X1 $(QUERY_DIR)/query_X2
	$(SPIKE) --isa=rv64imc_zicsr $(QUERY_DIR)/query_B1
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac $(QUERY_DIR)/query_X1
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac $(QUERY_DIR)/query_X2

profile-checkpoint-query: $(QUERY_DIR)/query_B1 $(QUERY_DIR)/query_X1 $(QUERY_DIR)/query_X2
	$(PYTHON) ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf $(QUERY_DIR)/query_B1 \
		--function quantized_projection --configuration query_B1 \
		--compiler-flags "$(CFLAGS_B1) $(QUERY_FLAGS) -DUSE_SCALAR_MAC" \
		--work-units 37824 --output $(QUERY_DIR)/query_B1.json
	$(PYTHON) ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf $(QUERY_DIR)/query_X1 \
		--function quantized_projection --configuration query_X1 \
		--compiler-flags "$(CFLAGS_B1) $(QUERY_FLAGS)" --work-units 37824 \
		--extension xqmac --libdir "$(SPIKE_LIBDIR)" --output $(QUERY_DIR)/query_X1.json
	$(PYTHON) ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf $(QUERY_DIR)/query_X2 \
		--function quantized_projection --configuration query_X2 \
		--compiler-flags "$(CFLAGS_B1) $(QUERY_FLAGS) -DUSE_XREQUANT8" \
		--work-units 37824 --extension xqmac --libdir "$(SPIKE_LIBDIR)" \
		--output $(QUERY_DIR)/query_X2.json

$(WALLY_BENCH_DIR)/query_B1: quantized_projection.c quantized_projection_kernel.h custom_isa.h custom_isa_ref.h \
		$(QUERY_DIR)/query_fixture.h ../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) $(QUERY_FLAGS) -DUSE_SCALAR_MAC -DREPORT_WALLY_CYCLES \
		-T../common/test.ld -I../common -o $@ $< ../common/crt.S ../common/syscalls.c

$(WALLY_BENCH_DIR)/query_X1: quantized_projection.c quantized_projection_kernel.h custom_isa.h custom_isa_ref.h \
		$(QUERY_DIR)/query_fixture.h ../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) $(QUERY_FLAGS) -DREPORT_WALLY_CYCLES \
		-T../common/test.ld -I../common -o $@ $< ../common/crt.S ../common/syscalls.c

$(WALLY_BENCH_DIR)/query_X2: quantized_projection.c quantized_projection_kernel.h custom_isa.h custom_isa_ref.h \
		$(QUERY_DIR)/query_fixture.h ../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) $(QUERY_FLAGS) -DUSE_XREQUANT8 -DREPORT_WALLY_CYCLES \
		-T../common/test.ld -I../common -o $@ $< ../common/crt.S ../common/syscalls.c

wally-checkpoint-query-bench: $(WALLY_BENCH_DIR)/query_B1 \
		$(WALLY_BENCH_DIR)/query_X1 $(WALLY_BENCH_DIR)/query_X2

$(ATTENTION_DIR)/attention_fixture.h: $(ATTENTION_QUERY_FIXTURE) \
		$(ATTENTION_KEY_FIXTURE) $(ATTENTION_VALUE_FIXTURE) \
		$(ATTENTION_OUTPUT_FIXTURE) \
		../../scripts/prepare_attention_baremetal.py \
		../../scripts/prepare_query_projection_baremetal.py \
		../../scripts/deit_tiny_quantization.py
	$(PYTHON) ../../scripts/prepare_attention_baremetal.py \
		--query "$(ATTENTION_QUERY_FIXTURE)" --key "$(ATTENTION_KEY_FIXTURE)" \
		--value "$(ATTENTION_VALUE_FIXTURE)" \
		--attention-output "$(ATTENTION_OUTPUT_FIXTURE)" --output-dir "$(ATTENTION_DIR)"

$(ATTENTION_DIR)/attention_B1: checkpoint_attention.c quantized_projection_kernel.h \
		custom_isa.h custom_isa_ref.h $(ATTENTION_DIR)/attention_fixture.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	$(RISCV_CC) $(CFLAGS_B1) -DUSE_SCALAR_MAC -I$(ATTENTION_DIR) \
		-T../common/test.ld -I../common -o $@ $< ../common/crt.S ../common/syscalls.c

$(ATTENTION_DIR)/attention_X1: checkpoint_attention.c quantized_projection_kernel.h \
		custom_isa.h custom_isa_ref.h $(ATTENTION_DIR)/attention_fixture.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	$(RISCV_CC) $(CFLAGS_B1) -I$(ATTENTION_DIR) \
		-T../common/test.ld -I../common -o $@ $< ../common/crt.S ../common/syscalls.c

$(ATTENTION_DIR)/attention_X2: checkpoint_attention.c quantized_projection_kernel.h \
		custom_isa.h custom_isa_ref.h $(ATTENTION_DIR)/attention_fixture.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	$(RISCV_CC) $(CFLAGS_B1) -DUSE_XREQUANT8 -I$(ATTENTION_DIR) \
		-T../common/test.ld -I../common -o $@ $< ../common/crt.S ../common/syscalls.c

checkpoint-attention-test: $(ATTENTION_DIR)/attention_B1 \
		$(ATTENTION_DIR)/attention_X1 $(ATTENTION_DIR)/attention_X2
	$(SPIKE) --isa=rv64imc_zicsr $(ATTENTION_DIR)/attention_B1
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac $(ATTENTION_DIR)/attention_X1
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac $(ATTENTION_DIR)/attention_X2

profile-checkpoint-attention: $(ATTENTION_DIR)/attention_B1 \
		$(ATTENTION_DIR)/attention_X1 $(ATTENTION_DIR)/attention_X2
	$(PYTHON) ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf $(ATTENTION_DIR)/attention_B1 \
		--function run_attention --configuration attention_B1 \
		--compiler-flags "$(CFLAGS_B1) -DUSE_SCALAR_MAC" --work-units 29237952 \
		--output $(ATTENTION_DIR)/attention_B1.json
	$(PYTHON) ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf $(ATTENTION_DIR)/attention_X1 \
		--function run_attention --configuration attention_X1 \
		--compiler-flags "$(CFLAGS_B1)" --work-units 29237952 \
		--extension xqmac --libdir "$(SPIKE_LIBDIR)" \
		--output $(ATTENTION_DIR)/attention_X1.json
	$(PYTHON) ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf $(ATTENTION_DIR)/attention_X2 \
		--function run_attention --configuration attention_X2 \
		--compiler-flags "$(CFLAGS_B1) -DUSE_XREQUANT8" --work-units 29237952 \
		--extension xqmac --libdir "$(SPIKE_LIBDIR)" \
		--output $(ATTENTION_DIR)/attention_X2.json

profile-checkpoint-softmax: $(ATTENTION_DIR)/attention_B1 \
		$(ATTENTION_DIR)/attention_X1 $(ATTENTION_DIR)/attention_X2
	$(PYTHON) ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf $(ATTENTION_DIR)/attention_B1 \
		--function run_softmax_value --configuration softmax_value_B1 \
		--compiler-flags "$(CFLAGS_B1) -DUSE_SCALAR_MAC" --work-units 7451328 \
		--output $(ATTENTION_DIR)/softmax_value_B1.json
	$(PYTHON) ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf $(ATTENTION_DIR)/attention_X1 \
		--function run_softmax_value --configuration softmax_value_X1 \
		--compiler-flags "$(CFLAGS_B1)" --work-units 7451328 \
		--extension xqmac --libdir "$(SPIKE_LIBDIR)" \
		--output $(ATTENTION_DIR)/softmax_value_X1.json
	$(PYTHON) ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf $(ATTENTION_DIR)/attention_X2 \
		--function run_softmax_value --configuration softmax_value_X2 \
		--compiler-flags "$(CFLAGS_B1) -DUSE_XREQUANT8" --work-units 7451328 \
		--extension xqmac --libdir "$(SPIKE_LIBDIR)" \
		--output $(ATTENTION_DIR)/softmax_value_X2.json

profile-checkpoint-output: $(ATTENTION_DIR)/attention_B1 \
		$(ATTENTION_DIR)/attention_X1 $(ATTENTION_DIR)/attention_X2
	$(PYTHON) ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf $(ATTENTION_DIR)/attention_B1 \
		--function run_output_projection --configuration attention_output_B1 \
		--compiler-flags "$(CFLAGS_B1) -DUSE_SCALAR_MAC" --work-units 7262208 \
		--output $(ATTENTION_DIR)/output_B1.json
	$(PYTHON) ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf $(ATTENTION_DIR)/attention_X1 \
		--function run_output_projection --configuration attention_output_X1 \
		--compiler-flags "$(CFLAGS_B1)" --work-units 7262208 \
		--extension xqmac --libdir "$(SPIKE_LIBDIR)" --output $(ATTENTION_DIR)/output_X1.json
	$(PYTHON) ../../scripts/profile_projection.py --spike "$(SPIKE)" \
		--objdump "$(OBJDUMP)" --nm "$(NM)" --elf $(ATTENTION_DIR)/attention_X2 \
		--function run_output_projection --configuration attention_output_X2 \
		--compiler-flags "$(CFLAGS_B1) -DUSE_XREQUANT8" --work-units 7262208 \
		--extension xqmac --libdir "$(SPIKE_LIBDIR)" --output $(ATTENTION_DIR)/output_X2.json

$(WALLY_BENCH_DIR)/quantized_X1: quantized_projection.c quantized_projection_kernel.h custom_isa.h \
		custom_isa_ref.h ../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) -DREPORT_WALLY_CYCLES -T../common/test.ld \
		-I../common -o $@ $< ../common/crt.S ../common/syscalls.c

$(WALLY_BENCH_DIR)/quantized_X2: quantized_projection.c quantized_projection_kernel.h custom_isa.h \
		custom_isa_ref.h ../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) -DREPORT_WALLY_CYCLES -DUSE_XREQUANT8 \
		-T../common/test.ld -I../common -o $@ $< ../common/crt.S ../common/syscalls.c

wally-quantized-projection-bench: $(WALLY_BENCH_DIR)/quantized_X1 \
		$(WALLY_BENCH_DIR)/quantized_X2

wally-projection-bench: $(WALLY_BENCH_DIR)/projection_B1 \
		$(WALLY_BENCH_DIR)/projection_X1

$(WALLY_BENCH_DIR)/projection_B1: projection_bench.c custom_isa.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) -DMATRIX_B1 -DREPORT_WALLY_CYCLES \
		-T../common/test.ld -I../common -o $@ $< \
		../common/crt.S ../common/syscalls.c

$(WALLY_BENCH_DIR)/projection_X1: projection_bench.c custom_isa.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) -DUSE_XQMAC8 -DREPORT_WALLY_CYCLES \
		-T../common/test.ld -I../common -o $@ $< \
		../common/crt.S ../common/syscalls.c

wally-projection-cpi-bench: $(WALLY_BENCH_DIR)/projection_cpi_B1 \
		$(WALLY_BENCH_DIR)/projection_cpi_X1

$(WALLY_BENCH_DIR)/projection_cpi_B1: projection_bench.c custom_isa.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) -DMATRIX_B1 -DREPORT_WALLY_CYCLES -DREPORT_WALLY_CPI \
		-T../common/test.ld -I../common -o $@ $< \
		../common/crt.S ../common/syscalls.c

$(WALLY_BENCH_DIR)/projection_cpi_X1: projection_bench.c custom_isa.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) -DUSE_XQMAC8 -DREPORT_WALLY_CYCLES -DREPORT_WALLY_CPI \
		-T../common/test.ld -I../common -o $@ $< \
		../common/crt.S ../common/syscalls.c

wally-cache-study-bench: $(WALLY_BENCH_DIR)/projection_cache_X1

$(WALLY_BENCH_DIR)/projection_cache_X1: projection_bench.c custom_isa.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) -DTOKENS=16 -DUSE_XQMAC8 \
		-DREPORT_WALLY_CYCLES -DREPORT_WALLY_CPI \
		-T../common/test.ld -I../common -o $@ $< \
		../common/crt.S ../common/syscalls.c

wally-cache-attention-study-bench: $(WALLY_BENCH_DIR)/attention_cache_X1

$(WALLY_BENCH_DIR)/attention_cache_X1: projection_bench.c custom_isa.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) -DTOKENS=16 -DINPUT_FEATURES=64 \
		-DOUTPUT_FEATURES=197 -DBATCHES=3 -DATTENTION_QK_BENCH -DUSE_XQMAC8 \
		-DREPORT_WALLY_CYCLES -DREPORT_WALLY_CPI \
		-T../common/test.ld -I../common -o $@ $< \
		../common/crt.S ../common/syscalls.c

$(WALLY_BENCH_DIR)/attention_qk_B1: projection_bench.c custom_isa.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) $(ATTENTION_QK_DEFINES) -DMATRIX_B1 \
		-DREPORT_WALLY_CYCLES -T../common/test.ld -I../common -o $@ $< \
		../common/crt.S ../common/syscalls.c

$(WALLY_BENCH_DIR)/attention_qk_X1: projection_bench.c custom_isa.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) $(ATTENTION_QK_DEFINES) -DUSE_XQMAC8 \
		-DREPORT_WALLY_CYCLES -T../common/test.ld -I../common -o $@ $< \
		../common/crt.S ../common/syscalls.c

wally-attention-qk-bench: $(WALLY_BENCH_DIR)/attention_qk_B1 \
		$(WALLY_BENCH_DIR)/attention_qk_X1

projection_B0: projection_bench.c ../common/crt.S \
		../common/syscalls.c Makefile
	$(RISCV_CC) $(CFLAGS_B0) -T../common/test.ld -I../common \
		-o $@ projection_bench.c ../common/crt.S ../common/syscalls.c

projection_B1: projection_bench.c ../common/crt.S \
		../common/syscalls.c Makefile
	$(RISCV_CC) $(CFLAGS_B1) -DMATRIX_B1 -T../common/test.ld -I../common \
		-o $@ projection_bench.c ../common/crt.S ../common/syscalls.c

projection_X1: projection_bench.c custom_isa.h ../common/crt.S \
		../common/syscalls.c Makefile
	$(RISCV_CC) $(CFLAGS_B1) -DUSE_XQMAC8 -T../common/test.ld -I../common \
		-o $@ projection_bench.c ../common/crt.S ../common/syscalls.c

attention_qk_B1: projection_bench.c custom_isa.h ../common/crt.S \
		../common/syscalls.c Makefile
	$(RISCV_CC) $(CFLAGS_B1) $(ATTENTION_QK_DEFINES) -DMATRIX_B1 \
		-T../common/test.ld -I../common -o $@ $< \
		../common/crt.S ../common/syscalls.c

attention_qk_B0: projection_bench.c ../common/crt.S \
		../common/syscalls.c Makefile
	$(RISCV_CC) $(CFLAGS_B0) $(ATTENTION_QK_DEFINES) \
		-T../common/test.ld -I../common -o $@ $< \
		../common/crt.S ../common/syscalls.c

attention_qk_X1: projection_bench.c custom_isa.h ../common/crt.S \
		../common/syscalls.c Makefile
	$(RISCV_CC) $(CFLAGS_B1) $(ATTENTION_QK_DEFINES) -DUSE_XQMAC8 \
		-T../common/test.ld -I../common -o $@ $< \
		../common/crt.S ../common/syscalls.c

matrix_xqmac8_B0: matrix_xqmac8_test.c ../common/crt.S \
		../common/syscalls.c Makefile
	$(RISCV_CC) $(CFLAGS_B0) -T../common/test.ld -I../common \
		-o $@ matrix_xqmac8_test.c ../common/crt.S ../common/syscalls.c

matrix_xqmac8_B1: matrix_xqmac8_test.c ../common/crt.S \
		../common/syscalls.c Makefile
	$(RISCV_CC) $(CFLAGS_B1) -DMATRIX_B1 -T../common/test.ld -I../common \
		-o $@ matrix_xqmac8_test.c ../common/crt.S ../common/syscalls.c

matrix_xqmac8_X1: matrix_xqmac8_test.c custom_isa.h ../common/crt.S \
		../common/syscalls.c Makefile
	$(RISCV_CC) $(CFLAGS_B1) -DUSE_XQMAC8 -T../common/test.ld -I../common \
		-o $@ matrix_xqmac8_test.c ../common/crt.S ../common/syscalls.c

custom_isa_spike_test: custom_isa_spike_test.c custom_isa.h custom_isa_ref.h \
		../common/crt.S ../common/syscalls.c Makefile
	$(RISCV_CC) $(CFLAGS_B1) -T../common/test.ld -I../common \
		-o $@ custom_isa_spike_test.c ../common/crt.S ../common/syscalls.c

custom_isa_ref_test: custom_isa_ref_test.c custom_isa.h custom_isa_ref.h Makefile
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 -o $@ custom_isa_ref_test.c

.PHONY: checkpoint-block-test profile-checkpoint-block-stages

$(BLOCK_DIR)/block_fixture.h $(BLOCK_DIR)/attention_fixture.h $(BLOCK_DIR)/block_output.npz &: $(BLOCK_FIXTURE) $(BLOCK_PREVIOUS_OUTPUT) $(ATTENTION_QUERY_FIXTURE) \
		$(ATTENTION_KEY_FIXTURE) $(ATTENTION_VALUE_FIXTURE) $(ATTENTION_OUTPUT_FIXTURE) \
		../../scripts/prepare_block_baremetal.py ../../scripts/block_integer.py \
		../../scripts/prepare_attention_baremetal.py \
		../../scripts/prepare_query_projection_baremetal.py ../../scripts/deit_tiny_quantization.py
	$(PYTHON) ../../scripts/prepare_block_baremetal.py \
		--block "$(BLOCK_FIXTURE)" --query "$(ATTENTION_QUERY_FIXTURE)" \
		--key "$(ATTENTION_KEY_FIXTURE)" --value "$(ATTENTION_VALUE_FIXTURE)" \
		--attention-output "$(ATTENTION_OUTPUT_FIXTURE)" --output-dir "$(BLOCK_DIR)" \
		$(if $(BLOCK_PREVIOUS_OUTPUT),--previous-output "$(BLOCK_PREVIOUS_OUTPUT)")

$(BLOCK_DIR)/block_B1: checkpoint_block.c checkpoint_attention.c quantized_projection_kernel.h block_fixedpoint.h \
		custom_isa.h custom_isa_ref.h $(BLOCK_DIR)/block_fixture.h $(BLOCK_DIR)/attention_fixture.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	$(RISCV_CC) $(CFLAGS_B1) -DUSE_SCALAR_MAC -I$(BLOCK_DIR) -I../common \
		-T../common/test.ld -o $@ $< ../common/crt.S ../common/syscalls.c

$(BLOCK_DIR)/block_X1: checkpoint_block.c checkpoint_attention.c quantized_projection_kernel.h block_fixedpoint.h \
		custom_isa.h custom_isa_ref.h $(BLOCK_DIR)/block_fixture.h $(BLOCK_DIR)/attention_fixture.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	$(RISCV_CC) $(CFLAGS_B1) -I$(BLOCK_DIR) -I../common \
		-T../common/test.ld -o $@ $< ../common/crt.S ../common/syscalls.c

$(BLOCK_DIR)/block_X2: checkpoint_block.c checkpoint_attention.c quantized_projection_kernel.h block_fixedpoint.h \
		custom_isa.h custom_isa_ref.h $(BLOCK_DIR)/block_fixture.h $(BLOCK_DIR)/attention_fixture.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	$(RISCV_CC) $(CFLAGS_B1) -DUSE_XREQUANT8 -I$(BLOCK_DIR) -I../common \
		-T../common/test.ld -o $@ $< ../common/crt.S ../common/syscalls.c

$(BLOCK_DIR)/block_stages_B1: checkpoint_block.c checkpoint_attention.c quantized_projection_kernel.h block_fixedpoint.h \
		custom_isa.h custom_isa_ref.h $(BLOCK_DIR)/block_fixture.h $(BLOCK_DIR)/attention_fixture.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	$(RISCV_CC) $(CFLAGS_B1) -DUSE_SCALAR_MAC -DPROFILE_BLOCK_STAGES \
		-I$(BLOCK_DIR) -I../common -T../common/test.ld -o $@ $< \
		../common/crt.S ../common/syscalls.c

$(BLOCK_DIR)/block_stages_X2: checkpoint_block.c checkpoint_attention.c quantized_projection_kernel.h block_fixedpoint.h \
		custom_isa.h custom_isa_ref.h $(BLOCK_DIR)/block_fixture.h $(BLOCK_DIR)/attention_fixture.h \
		../common/crt.S ../common/syscalls.c ../common/test.ld Makefile
	$(RISCV_CC) $(CFLAGS_B1) -DUSE_XREQUANT8 -DPROFILE_BLOCK_STAGES \
		-I$(BLOCK_DIR) -I../common -T../common/test.ld -o $@ $< \
		../common/crt.S ../common/syscalls.c

profile-checkpoint-block-stages: $(BLOCK_DIR)/block_stages_B1 $(BLOCK_DIR)/block_stages_X2
	$(SPIKE) --isa=rv64imc_zicsr $(BLOCK_DIR)/block_stages_B1
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac $(BLOCK_DIR)/block_stages_X2

checkpoint-block-test: $(BLOCK_DIR)/block_B1 $(BLOCK_DIR)/block_X1 $(BLOCK_DIR)/block_X2
	$(SPIKE) --isa=rv64imc_zicsr $(BLOCK_DIR)/block_B1
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac $(BLOCK_DIR)/block_X1
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac $(BLOCK_DIR)/block_X2

.PHONY: checkpoint-encoder-test
$(ENCODER_BUILD_DIR)/layer%/block.o: checkpoint_block.c checkpoint_attention.c \
		quantized_projection_kernel.h custom_isa.h custom_isa_ref.h block_fixedpoint.h encoder_workspace.h \
		$(ENCODER_DIR)/layer%/block_fixture.h $(ENCODER_DIR)/layer%/attention_fixture.h Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) $(ENCODER_DEFINES) -DBLOCK_RUNTIME=encoder_layer_$* \
		-I$(ENCODER_DIR)/layer$* -I../common -c -o $@ $<

$(ENCODER_BUILD_DIR)/encoder: checkpoint_encoder.c $(ENCODER_DIR)/encoder_fixture.h \
		$(ENCODER_OBJECTS) encoder_workspace.c encoder_workspace.h custom_isa.h custom_isa_ref.h ../common/crt.S \
		../common/syscalls.c ../common/test.ld Makefile
	$(RISCV_CC) $(CFLAGS_B1) $(ENCODER_DEFINES) -I$(ENCODER_DIR) -I../common \
		-T../common/test.ld -o $@ $< encoder_workspace.c $(ENCODER_OBJECTS) ../common/crt.S ../common/syscalls.c

checkpoint-encoder-test: $(ENCODER_BUILD_DIR)/encoder
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac $(ENCODER_BUILD_DIR)/encoder

.PHONY: checkpoint-model-input-test
$(ENCODER_BUILD_DIR)/model-input-test: checkpoint_model_input_test.c checkpoint_model_input.c \
		$(ENCODER_DIR)/model_input_fixture.h block_fixedpoint.h \
		quantized_projection_kernel.h custom_isa.h custom_isa_ref.h ../common/crt.S \
		../common/syscalls.c ../common/test.ld Makefile
	mkdir -p $(@D)
	$(RISCV_CC) $(CFLAGS_B1) $(ENCODER_DEFINES) -I$(ENCODER_DIR) -I../common \
		-T../common/test.ld -o $@ checkpoint_model_input_test.c checkpoint_model_input.c \
		../common/crt.S ../common/syscalls.c

checkpoint-model-input-test: $(ENCODER_BUILD_DIR)/model-input-test
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac $(ENCODER_BUILD_DIR)/model-input-test

.PHONY: checkpoint-model-test
$(ENCODER_BUILD_DIR)/model: checkpoint_encoder.c checkpoint_model_input.c checkpoint_model_head.c \
		$(ENCODER_DIR)/encoder_fixture.h $(ENCODER_DIR)/model_input_fixture.h \
		$(ENCODER_DIR)/model_head_fixture.h $(ENCODER_OBJECTS) block_fixedpoint.h encoder_workspace.c encoder_workspace.h \
		quantized_projection_kernel.h custom_isa.h custom_isa_ref.h ../common/crt.S \
		../common/syscalls.c ../common/test.ld Makefile
	$(RISCV_CC) $(CFLAGS_B1) $(ENCODER_DEFINES) -DFULL_MODEL -I$(ENCODER_DIR) -I../common \
		-T../common/test.ld -o $@ checkpoint_encoder.c checkpoint_model_input.c \
		checkpoint_model_head.c encoder_workspace.c $(ENCODER_OBJECTS) ../common/crt.S ../common/syscalls.c

checkpoint-model-test: $(ENCODER_BUILD_DIR)/model
	LD_LIBRARY_PATH="$(SPIKE_LIBDIR):$${LD_LIBRARY_PATH:-}" \
		$(SPIKE) --isa=rv64imc_zicsr --extension=xqmac $(ENCODER_BUILD_DIR)/model

$(TARGET): $(SOURCES) Makefile
	$(RISCV_CC) $(CFLAGS_B0) -T../common/test.ld -I../common -o $@ $(SOURCES)

$(TARGET)_B1: $(SOURCES) Makefile
	$(RISCV_CC) $(CFLAGS_B1) -T../common/test.ld -I../common -o $@ $(SOURCES)

$(TARGET).objdump: $(TARGET)
	$(OBJDUMP) -S -d $< > $@

$(TARGET)_B1.objdump: $(TARGET)_B1
	$(OBJDUMP) -S -d $< > $@

clean:
	rm -f $(TARGET) $(TARGET)_B1 $(TARGET).objdump* $(TARGET)_B1.objdump* \
		$(TARGET).memfile custom_isa_ref_test custom_isa_spike_test \
		matrix_xqmac8_B0 matrix_xqmac8_B1 matrix_xqmac8_X1 \
		projection_B0 projection_B1 projection_X1 \
		attention_qk_B1 attention_qk_X1
