# Build pinned and aurora variants of the Asahi runtime + small GPU tests.
# Run from anywhere:  make -f asahi/aurora-eval/eval.mk -j8 all
# Everything is written under asahi/aurora-eval/variants/<v>/.
#
# ds4_asahi.c does #include "asahi/graph_kernels.h" with quotes, which is
# resolved relative to ds4_asahi.c's own directory before any -I path, so a
# plain -I cannot shadow the shipped header. Each variant therefore compiles a
# COPY of ds4_asahi.c placed next to its own asahi/graph_kernels.h.

EVAL := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT := $(abspath $(EVAL)/../..)
CC ?= cc
CFLAGS := -O3 -ffast-math -g -march=native -Wall -Wextra -std=c99 -D_GNU_SOURCE \
          -fno-finite-math-only -DDS4_NO_GPU -DDS4_ASAHI_BUILD \
          $(shell pkg-config --cflags libdrm liburing)
LIBS := -lm -pthread $(shell pkg-config --libs libdrm liburing)
VARIANTS := pinned aurora
PROGS := bench-compressor hot-kernel-bench test-graph test-flash test-metal-math test-parity test-matrix test-mma

all: $(foreach v,$(VARIANTS),$(addprefix $(EVAL)/variants/$(v)/,$(PROGS)))

define variant
V$(1) := $(EVAL)/variants/$(1)
$$(V$(1))/asahi/graph_kernels.h: $(EVAL)/$(1)/graph_kernels.h
	mkdir -p $$(V$(1))/asahi
	cp $$< $$@
$$(V$(1))/asahi/kernels.h: $(ROOT)/asahi/kernels.h
	mkdir -p $$(V$(1))/asahi
	cp $$< $$@
$$(V$(1))/ds4_asahi.c: $(ROOT)/ds4_asahi.c
	mkdir -p $$(V$(1))
	cp $$< $$@
$$(V$(1))/runtime.o: $$(V$(1))/ds4_asahi.c $$(V$(1))/asahi/graph_kernels.h $$(V$(1))/asahi/kernels.h $(ROOT)/ds4_asahi.h
	$(CC) $(CFLAGS) -I$(ROOT) -c -o $$@ $$<
$$(V$(1))/bench-compressor: $(ROOT)/speed-bench/asahi_compressor_bench.c $$(V$(1))/runtime.o
	$(CC) $(CFLAGS) -I$(ROOT) -o $$@ $$^ $(LIBS)
$$(V$(1))/hot-kernel-bench: $(EVAL)/hot_kernel_bench.c $$(V$(1))/runtime.o
	$(CC) $(CFLAGS) -I$(ROOT) -o $$@ $$^ $(LIBS)
$$(V$(1))/test-graph: $(ROOT)/tests/test_asahi_graph.c $$(V$(1))/runtime.o
	$(CC) $(CFLAGS) -I$(ROOT) -o $$@ $$^ $(LIBS)
$$(V$(1))/test-flash: $(ROOT)/tests/test_asahi_flash.c $$(V$(1))/runtime.o
	$(CC) $(CFLAGS) -I$(ROOT) -o $$@ $$^ $(LIBS)
$$(V$(1))/test-parity: $(ROOT)/tests/test_asahi_parity.c $$(V$(1))/runtime.o
	$(CC) $(CFLAGS) -I$(ROOT) -o $$@ $$^ $(LIBS)
$$(V$(1))/test-matrix: $(ROOT)/tests/test_asahi_matrix.c $$(V$(1))/runtime.o
	$(CC) $(CFLAGS) -I$(ROOT) -o $$@ $$^ $(LIBS)
$$(V$(1))/test-metal-math: $(ROOT)/tests/test_asahi_metal_math.c $$(V$(1))/runtime.o
	$(CC) $(CFLAGS) -fno-fast-math -I$(ROOT) -o $$@ $$^ $(LIBS)
$$(V$(1))/test-mma: $(ROOT)/tests/test_asahi_mma.c $$(V$(1))/runtime.o
	$(CC) $(CFLAGS) -fno-fast-math -I$(ROOT) -o $$@ $$^ $(LIBS)
endef
$(foreach v,$(VARIANTS),$(eval $(call variant,$(v))))

.PHONY: all
