# ACP Term Project: Wavefronts at Scale

Eda Selmani

This project finds the best local alignment of two DNA sequences with the Smith-Waterman algorithm. There is a sequential, an OpenMP, an MPI and a CUDA version. The extension is D3 (skewed dependency).

My ID is k = 9, so match = 3, mismatch = -3, gap = -5 and seed = 9017.

## What you need

On a Mac: brew install gcc open-mpi

On Ubuntu: sudo apt install build-essential openmpi-bin libopenmpi-dev time

For the CUDA programs: an NVIDIA GPU and nvcc. I used Google Colab with a Tesla T4. The notebook is colab_gpu.ipynb.

## How to build

    make cpu
    make gpu

## How to test

    make test

The last line must say "wrong: 0".

## How to run

N and M are the table sizes and 9 is the ID.

Sequential:

    bin/seq 10000 10000 9

OpenMP, one loop per anti-diagonal:

    OMP_NUM_THREADS=8 bin/omp_diag 10000 10000 9

OpenMP with tiles, the last number is the tile size:

    OMP_NUM_THREADS=8 bin/omp_tiled 10000 10000 9 512

MPI ping-pong:

    mpirun -np 2 bin/pingpong

MPI pipeline, the last number is the block height:

    mpirun -np 4 bin/mpi_pipeline 10000 10000 9 32

CUDA naive, tiled and optimized, the last number is the tile size:

    bin/cuda_naive 10000 10000 9
    bin/cuda_tiled 10000 10000 9 256
    bin/cuda_opt 10000 10000 9 256

Extension D3, sequential, OpenMP and CUDA:

    bin/seq_skew 10000 10000 9
    OMP_NUM_THREADS=8 bin/omp_skew 10000 10000 9 512
    bin/cuda_skew 10000 10000 9 128

Every alignment program prints the best score, its position, the checksum and the time.

## How to repeat the measurements

    bash run_all.sh cpu
    bash run_all.sh gpu

The results are saved in the logs folder. To build the report from them (needs Python with matplotlib and numpy, pandoc and LibreOffice):

    python3 scripts/make_report.py
    
## How to run the CUDA part on Google Colab

Step 1: Download this repository with Code, Download ZIP. If your computer unpacks it, compress the folder again.

Step 2: Open https://colab.research.google.com/github/eda0624/acp-wavefront/blob/main/colab_gpu.ipynb

Step 3: Choose Runtime, Change runtime type, T4 GPU.

Step 4: Run the first cell and choose the ZIP file. It must show "Tesla T4".

Step 5: Run the second cell. It builds and tests everything. The last line must say "checks: 396 wrong: 0".

Step 6 (optional): Run the third cell to repeat the GPU measurements and the fourth cell to download the new logs.

## Folders

src: the source code

scripts: the tests and the report builder

logs: the raw results of all runs

report: the plots and the text template that the report builder uses.
