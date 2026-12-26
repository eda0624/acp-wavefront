# make cpu    sequential, OpenMP and MPI programs
# make gpu    CUDA programs (needs nvcc)
# make test   check everything that was built against the public test cases
ifeq ($(shell uname),Darwin)
# macOS: Apple's own gcc is clang without OpenMP, so use the newest Homebrew gcc
CC    := $(shell ls /opt/homebrew/bin/gcc-[0-9]* /usr/local/bin/gcc-[0-9]* 2>/dev/null | sort -V | tail -1)
ARCH  := $(shell for f in -mcpu=native -mcpu=apple-m1; do echo 'int x;' | $(CC) $$f -x c -c - -o /dev/null 2>/dev/null && echo $$f && break; done)
export OMPI_CC = $(CC)
else
CC     = gcc
ARCH   = -march=native
endif
MPICC  = mpicc
NVCC   = nvcc
CFLAGS = -O3 $(ARCH) -Wall -Wextra
NVFLAGS = -O3

CPU = seq reference omp_diag omp_tiled seq_skew omp_skew
MPI = pingpong mpi_pipeline
GPU = cuda_launch cuda_naive cuda_tiled cuda_opt cuda_skew

.PHONY: all cpu gpu test clean info
all: cpu gpu
cpu: $(CPU:%=bin/%) $(MPI:%=bin/%)
gpu: $(GPU:%=bin/%)

$(CPU:%=bin/%): bin/%: src/%.c src/common.h src/tile.h | bin
	$(CC) $(CFLAGS) -fopenmp $< -o $@
$(MPI:%=bin/%): bin/%: src/%.c src/common.h src/tile.h | bin
	$(MPICC) $(CFLAGS) $< -o $@
$(GPU:%=bin/%): bin/%: src/%.cu src/common.h src/cuda_common.h | bin
	$(NVCC) $(NVFLAGS) $< -o $@
bin:
	mkdir -p bin

test:
	bash scripts/test.sh
clean:
	rm -rf bin
info:
	@echo "compiler: $$($(CC) --version | head -1)"
	@echo "flags: $(strip $(CFLAGS))"
