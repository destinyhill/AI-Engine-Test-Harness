# ############################### Help Section ###################################
help:
	@echo "Makefile Usage:"
	@echo "  make config AIE_IMPL=tiling AIE_MODE=identity STEM_TILE_H=16 STEM_TILE_W=16"
	@echo "      Generate AIE compile-time shape/mode config."
	@echo "  make all AIE_IMPL=tiling AIE_MODE=identity STEM_TILE_H=16 STEM_TILE_W=16"
	@echo "      Build identity-copy bring-up graph."
	@echo "  make all AIE_IMPL=tiling AIE_MODE=stem STEM_TILE_H=16 STEM_TILE_W=16 REQUANT_SHIFT=8"
	@echo "      Build YOLOX-S stem graph."
	@echo "  make all AIE_IMPL=stream AIE_MODE=identity STEM_H=128 STEM_W=128"
	@echo "      Build stream identity-copy graph."
	@echo "  make package"
	@echo "      Copy existing build outputs plus data/golden/output into the package directory."
	@echo "  make cpu_ref"
	@echo "      Build local CPU reference helpers."
	@echo "  make run"
	@echo "      Run package script when TARGET=hw."
	@echo "  make cleanall"
	@echo "      Remove generated files."

# ############################### Settings Section ###################################

MK_PATH := $(abspath $(lastword $(MAKEFILE_LIST)))
export TEST_HARNESS_REPO_PATH ?= $(shell bash -c 'export MK_PATH=$(MK_PATH); echo $${MK_PATH%/examples/*}')

DEVICE ?= vek280
DEBUG ?= 0
STEM_H ?= 8
STEM_W ?= 8
STEM_TILE_H ?= 16
STEM_TILE_W ?= 16
REQUANT_SHIFT ?= 8
AIE_MODE ?= stem
AIE_IMPL ?= tiling

include ${TEST_HARNESS_REPO_PATH}/test_harness/common.mk

TEMP_DIR := _x_temp.$(TARGET).${PLATFORM_NAME}.xpfm
PKG_DIR := pkg.$(TARGET).${PLATFORM_NAME}.xpfm

TEST_HARNESS_XSA := ${TEST_HARNESS_REPO_PATH}/bin/vek280_test_harness.xsa
AIE_CONFIG := aie/stem_config.h

AIE_CXX_FLAGS := -I $(XILINX_VITIS)/aietools/include
AIE_CXX_FLAGS += -I ./aie
AIE_CXX_FLAGS += -I ${TEST_HARNESS_REPO_PATH}/include/aie
AIE_CXX_FLAGS += -I ${TEST_HARNESS_REPO_PATH}/src/aie
AIE_CXX_FLAGS += --target=$(AIETARGET) --aie.pl-freq=312.5 --aie.event-trace=runtime --aie.event-trace-port=gmio
AIE_CXX_FLAGS += --platform=${TEST_HARNESS_XSA}
AIE_CXX_FLAGS += --aie.workdir=$(TEMP_DIR)/Work --aie.output-archive=$(TEMP_DIR)/libadf.a

HOST_CXX_FLAGS := ${HOST_CONFIG_FLAGS} -I ./ -I ./aie -I ./host -I${TEST_HARNESS_REPO_PATH}/include/ps
HOST_LD_FLAGS := -lpthread

ifeq ($(DEBUG), 1)
	HOST_CXX_FLAGS += -g -DDEBUG
endif

CLIENT_EXE := $(TEMP_DIR)/client_exe
XCLBIN := $(TEMP_DIR)/vek280_test_harness.xclbin
AIE_ADF := $(TEMP_DIR)/libadf.a
RUN_DEPS := $(CLIENT_EXE) ${XCLBIN} run_script.sh

HOST_SRCS := host/run_stem.cpp host/load_bin.cpp host/compare_output.cpp
HOST_DEPS := $(HOST_SRCS) host/tensor_meta.h
CPU_REF_EXES := cpu_ref/conv3x3_s1_ref cpu_ref/requant_ref cpu_ref/silu_lut_ref

${PKG_DIR}:
	mkdir -p $@

$(TEST_HARNESS_XSA):
	cd ${TEST_HARNESS_REPO_PATH}/bin && ${TEST_HARNESS_REPO_PATH}/test_harness/scripts/download.sh

$(CLIENT_EXE): $(HOST_DEPS) $(AIE_CONFIG)
	mkdir -p $(dir $@)
	${CXX} -o $@ $(HOST_SRCS) $(HOST_CXX_FLAGS) ${HOST_LD_FLAGS}

download_xsa: $(TEST_HARNESS_XSA)

.PHONY: FORCE all config package

config: $(AIE_CONFIG)

$(AIE_CONFIG): FORCE
	@tmp="$@.tmp"; \
	{ \
		printf '#pragma once\n'; \
		printf '#define STEM_H %s\n' '$(STEM_H)'; \
		printf '#define STEM_W %s\n' '$(STEM_W)'; \
		printf '#define STEM_TILE_H %s\n' '$(STEM_TILE_H)'; \
		printf '#define STEM_TILE_W %s\n' '$(STEM_TILE_W)'; \
		printf '#define STEM_REQUANT_SHIFT %s\n' '$(REQUANT_SHIFT)'; \
		if [ '$(AIE_MODE)' = 'identity' ]; then \
			printf '#define YOLOX_STEM_IDENTITY 1\n'; \
		fi; \
		if [ '$(AIE_IMPL)' = 'stream' ]; then \
			printf '#define YOLOX_STEM_IMPL_STREAM 1\n'; \
		elif [ '$(AIE_IMPL)' = 'window' ]; then \
			printf '#define YOLOX_STEM_IMPL_WINDOW 1\n'; \
		else \
			printf '#define YOLOX_STEM_IMPL_TILING 1\n'; \
		fi; \
	} > "$$tmp"; \
	if ! cmp -s "$$tmp" "$@"; then \
		mv "$$tmp" "$@"; \
	else \
		rm "$$tmp"; \
	fi

$(AIE_ADF): ./aie/graph.cpp ./aie/graph.h ./aie/conv3x3_s1_int8.cc ./aie/conv3x3_s1_int8.h ./aie/kernels.h $(AIE_CONFIG) ${TEST_HARNESS_XSA}
	@echo "Compiling: $(AIE_ADF)"
	v++ -c --mode aie $(AIE_CXX_FLAGS) ./aie/graph.cpp ${TEST_HARNESS_XSA}

build_client_exe: $(CLIENT_EXE)

${XCLBIN}: ${AIE_ADF}
ifeq ($(TARGET), hw)
	v++ -p -t ${TARGET} -f ${TEST_HARNESS_PLATFORM} -o $@ $^ \
		--config ${TEST_HARNESS_REPO_PATH}/cfg/package_aie_only.cfg \
		--package.defer_aie_run \
		--advanced.param package.enableAiePartitionDrc=0 \
		--package.out_dir ${TEMP_DIR}
else
	cp ${AIE_ADF} $@
endif

package: | ${PKG_DIR}
	@test -f "$(CLIENT_EXE)" || { echo "ERROR: missing $(CLIENT_EXE). Run make all AIE_IMPL=$(AIE_IMPL) AIE_MODE=$(AIE_MODE) STEM_TILE_H=$(STEM_TILE_H) STEM_TILE_W=$(STEM_TILE_W) first."; exit 1; }
	@test -f "${XCLBIN}" || { echo "ERROR: missing ${XCLBIN}. Run make all AIE_IMPL=$(AIE_IMPL) AIE_MODE=$(AIE_MODE) STEM_TILE_H=$(STEM_TILE_H) STEM_TILE_W=$(STEM_TILE_W) first."; exit 1; }
	cp -r $(RUN_DEPS) ${PKG_DIR}/
	cp -r data golden output ${PKG_DIR}/
	chmod +x ${PKG_DIR}/run_script.sh

all: check_vitis download_xsa $(RUN_DEPS) | ${PKG_DIR}
	cp -r $(RUN_DEPS) ${PKG_DIR}/
	cp -r data golden output ${PKG_DIR}/
	chmod +x ${PKG_DIR}/run_script.sh

run: all
ifeq ($(TARGET), hw)
ifneq ($(CPU), arm)
	cd ${PKG_DIR} && LD_LIBRARY_PATH=${LD_LIBRARY_PATH} ./run_script.sh stem $(STEM_H) $(STEM_W)
endif
endif

cpu_ref: $(CPU_REF_EXES)

cpu_ref/conv3x3_s1_ref: cpu_ref/conv3x3_s1_ref.cpp
	${CXX} -std=c++17 -O2 -o $@ $^

cpu_ref/requant_ref: cpu_ref/requant_ref.cpp
	${CXX} -std=c++17 -O2 -o $@ $^

cpu_ref/silu_lut_ref: cpu_ref/silu_lut_ref.cpp
	${CXX} -std=c++17 -O2 -o $@ $^

cleanall:
	rm -rf AIECompiler.log Work* x86simulator_output xcd.log .Xil AIESimulator.log Map_Report.csv \
		aiesimulator_output/ diag_report.log pl_sample_counts sol.db xsc_report.log v++* *libadf.a pkg* _x* \
		package_hw .AIE_SIM_CMD_LINE_OPTIONS *.log $(CPU_REF_EXES) $(AIE_CONFIG)
