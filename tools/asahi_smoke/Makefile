CC ?= cc
CFLAGS ?= -O2 -g -Wall -Wextra -Werror
PKG_CFLAGS := $(shell pkg-config --cflags libdrm liburing)
PKG_LIBS := $(shell pkg-config --libs libdrm liburing)

.PHONY: all shaders smoke
all: probe shaders

probe: probe.c ../../ds4_iq2_tables_cuda.inc
	$(CC) $(CFLAGS) $(PKG_CFLAGS) $< -o $@ $(PKG_LIBS) -lm

shaders:
	python3 vendor/assemble.py -i copy.s -o copy.bin -quiet
	python3 build_shaders.py

smoke: all
	python3 run.py
