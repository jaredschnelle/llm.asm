SHELL := /bin/bash
export TMPDIR := $(CURDIR)/build

TARGET ?= nvidia-ga10x
include ../targets/$(TARGET).mk

DRV_DIR := drivers/$(GPU_DRIVER)
GPU := r610_rpc radix3 vbios_fwsec gmmu_v2
OBJECTS := $(addprefix build/,$(addsuffix .o,$(GPU)))
FIRMWARE ?= $(GSP_FIRMWARE)
MODEL ?= /mnt/ssd/models/qwen3-0.6b/asm-q8_0/qwen3-0.6b-q8_0-fp16s.asmbin
GGUF ?=
ISO_OUT ?= build/llm-asm-$(TARGET).iso
NVIDIA ?= build/open-gpu-kernel-modules-610.43.02

.PHONY: all qwen35-efi iso media pair-media boot verify clean

all: build/BOOTX64.EFI build/libgpu.so

build:
	mkdir -p $@

build/manifest.inc: tests/fixtures.py $(MODEL) $(FIRMWARE) | build
	python3 $< "$(MODEL)" "$(FIRMWARE)"

build/ga102_blobs.inc: tests/extract_ga102_blobs.py | build
	python3 $< "$(NVIDIA)" $@

NET_DEPS := $(wildcard hal/*.inc drivers/net_e1000/*.inc net/*.inc)

build/BOOTX64.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* tests/*.inc) $(NET_DEPS) build/manifest.inc build/ga102_blobs.inc
	nasm -Wall -Werror $(NASMFLAGS) -f bin $< -o $@

build/BOOTX64_PAIR.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* tests/*.inc) $(NET_DEPS) build/manifest.inc build/ga102_blobs.inc
	nasm -Wall -Werror $(NASMFLAGS) -DGA10X_PAIR -DFAST_DEV -f bin $< -o $@

pair-media: build/BOOTX64_PAIR.EFI
	bash tests/pair_media.sh "$(FIRMWARE)"

.PHONY: pair-reduction-media
PTXAS ?= ptxas
CHEVRON_VECTORS ?= build/chevron-reduction-reference.zip

build/pair_reduce.cubin: $(DRV_DIR)/pair_reduce.ptx | build
	$(PTXAS) -arch=sm_86 --maxrregcount=32 -v $< -o $@

build/pair_reduce.sass: build/pair_reduce.cubin
	objcopy -I elf64-little -O binary --only-section=.text.reduce_pair $< $@
	test -s $@

build/pair_vectors.bin: tests/pack_pair_vectors.py $(CHEVRON_VECTORS) | build
	python3 $< "$(CHEVRON_VECTORS)" $@

build/BOOTX64_REDUCTION.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* tests/*.inc) $(NET_DEPS) build/manifest.inc build/ga102_blobs.inc build/pair_reduce.sass build/pair_vectors.bin
	nasm -Wall -Werror $(NASMFLAGS) -DGA10X_PAIR -DGA10X_REDUCTION -DFAST_DEV -f bin $< -o $@

pair-reduction-media: build/BOOTX64_REDUCTION.EFI
	bash tests/pair_media.sh "$(FIRMWARE)" $< build/ga10x-reduction.iso

.PHONY: four-reduction-media decode-edge-media
build/four_vectors.bin: tests/pack_pair_vectors.py $(CHEVRON_VECTORS) | build
	python3 $< "$(CHEVRON_VECTORS)" $@ 4

build/four_reduce.cubin: $(DRV_DIR)/four_reduce.ptx | build
	$(PTXAS) -arch=sm_86 --maxrregcount=32 -v $< -o $@

build/four_reduce.sass: build/four_reduce.cubin
	objcopy -I elf64-little -O binary --only-section=.text.reduce_four $< $@
	test -s $@

build/BOOTX64_DECODE_EDGES.EFI: private NASMFLAGS += -DGA10X_DECODE_EDGE_TIMING
build/BOOTX64_FOUR.EFI build/BOOTX64_DECODE_EDGES.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* tests/*.inc) $(NET_DEPS) build/manifest.inc build/ga102_blobs.inc build/four_reduce.sass build/four_vectors.bin
	nasm -Wall -Werror $(NASMFLAGS) -DGA10X_PAIR -DGA10X_FOUR -DGA10X_REDUCTION -DFAST_DEV -f bin $< -o $@

decode-edge-media: build/BOOTX64_DECODE_EDGES.EFI
	bash tests/pair_media.sh "$(FIRMWARE)" $< build/ga10x-decode-edges.iso

four-reduction-media: build/BOOTX64_FOUR.EFI
	bash tests/pair_media.sh "$(FIRMWARE)" $< build/ga10x-four.iso

.PHONY: qfn-w4-media
build/BOOTX64_QFN_W4.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* tests/*.inc) $(NET_DEPS) build/manifest.inc build/ga102_blobs.inc build/four_reduce.sass build/four_vectors.bin build/qfn_w4.sass build/qfn_w4_fixture.bin
	nasm -Wall -Werror $(NASMFLAGS) -DGA10X_PAIR -DGA10X_FOUR -DGA10X_REDUCTION -DGA10X_QFN_W4 -DFAST_DEV -f bin $< -o $@

qfn-w4-media: build/BOOTX64_QFN_W4.EFI
	bash tests/pair_media.sh "$(FIRMWARE)" $< build/ga10x-qfn-w4.iso

.PHONY: qfn-ple-media
build/BOOTX64_QFN_PLE.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* tests/*.inc) $(NET_DEPS) build/manifest.inc build/ga102_blobs.inc build/four_reduce.sass build/four_vectors.bin build/qfn_w4.sass build/qfn_w4_fixture.bin build/ple_meta.inc build/ple_tokens.bin build/ple_expected.bin
	nasm -Wall -Werror $(NASMFLAGS) -DGA10X_PAIR -DGA10X_FOUR -DGA10X_REDUCTION -DGA10X_QFN_W4 -DQFN_PLE -DFAST_DEV -f bin $< -o $@

qfn-ple-media: build/BOOTX64_QFN_PLE.EFI
	bash tests/pair_media.sh "$(FIRMWARE)" $< build/ga10x-qfn-ple.iso

.PHONY: qfn-dn-conv-media
build/BOOTX64_QFN_DN_CONV.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* tests/*.inc) $(NET_DEPS) build/manifest.inc build/ga102_blobs.inc build/four_reduce.sass build/four_vectors.bin build/qfn_w4.sass build/qfn_w4_fixture.bin build/dn_conv.sass build/dn_conv_fixture.bin
	nasm -Wall -Werror $(NASMFLAGS) -DGA10X_PAIR -DGA10X_FOUR -DGA10X_REDUCTION -DGA10X_QFN_W4 -DQFN_DN_CONV -DFAST_DEV -f bin $< -o $@

qfn-dn-conv-media: build/BOOTX64_QFN_DN_CONV.EFI
	bash tests/pair_media.sh "$(FIRMWARE)" $< build/ga10x-dn-conv.iso

qwen35/build/qwen35_bm.bin: qwen35/bm_qwen35_main.asm qwen35/bm_qwen35.ld
	$(MAKE) -C qwen35 GPU_ISA=$(GPU_ISA)

build/BOOTX64_QWEN35.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* tests/*.inc) $(NET_DEPS) qwen35/build/qwen35_bm.bin build/manifest.inc build/ga102_blobs.inc
	nasm -Wall -Werror $(BAREMETAL_DEFINES) $(NASMFLAGS) -f bin $< -o $@

qwen35-efi: build/BOOTX64_QWEN35.EFI

iso: build/BOOTX64_QWEN35.EFI
	@if [ -z "$(GGUF)" ]; then echo "Usage: make iso GGUF=/path/to/model.gguf [TARGET=nvidia-ga10x] [ISO_OUT=out.iso]"; exit 1; fi
	bash qwen35/pack_iso.sh "$(GGUF)" "$(ISO_OUT)" build/BOOTX64_QWEN35.EFI build/GSP.DAT

build/%.o: $(DRV_DIR)/%.asm $(DRV_DIR)/r610_structs.inc | build
	nasm -Wall -Werror -f elf64 $< -o $@

build/libgpu.so: $(OBJECTS)
	ld -shared -z noexecstack -o $@ $^

media: build/BOOTX64.EFI
	bash tests/media.sh

boot: media
	python3 tests/boot.py iso
	python3 tests/boot.py img
	python3 tests/boot.py img reboot
	python3 tests/boot.py img corrupt

build/native: tests/native.asm tests/shared.inc drivers/nvidia_ga10x/ga10x_identity.inc $(OBJECTS)
	nasm -Wall -Werror -f elf64 $< -o build/native.o
	ld -z noexecstack -o $@ build/native.o $(OBJECTS)

verify: build/libgpu.so build/native
	build/native "$(FIRMWARE)"
	PYTHONDONTWRITEBYTECODE=1 python3 tests/verify.py "$(FIRMWARE)" "$(NVIDIA)"

clean:
	rm -rf build
	$(MAKE) -C qwen35 clean
