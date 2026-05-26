# CUDA Kernel Implementations — EE 508: Hardware Foundations of ML

Seven CUDA kernels of increasing complexity, covering core GPU programming patterns that underpin modern ML systems. Implemented and benchmarked on USC's CARC cluster (NVIDIA P100 GPU).

## What's Implemented

| Exercise | File | Topic |
|----------|------|-------|
| 1 | `1_threads_intro/threads_intro.cu` | Thread & block indexing |
| 2 | `2_vector_add/vector_add.cu` | Parallel vector addition with CPU/GPU timing comparison |
| 3 | `3_reduction/reduction.cu` | Shared-memory tree reduction (two-stage sum) |
| 4 | `4_matmul_naive/matmul_naive.cu` | Naive matrix multiplication (1024×1024) |
| 5 | `5_matmul_shared/matmul_shared.cu` | Tiled matmul with shared memory (32×32 tiles, bank-conflict padding) |
| 6 | `6_coalescing/coalescing.cu` | Memory coalescing: measuring strided vs. coalesced access on a 4096×4096 matrix |
| 7 | `7_bank_conflicts/bank_conflicts.cu` | Shared-memory bank conflicts: unpadded `[32][32]` vs. padded `[32][33]` transpose |

### Key concepts covered
- Global index computation (`blockIdx * blockDim + threadIdx`)
- `__shared__` memory, `__syncthreads()`, and the stride-halving tree reduction pattern
- 2D thread grids for matrix operations; row-major indexing
- Tile loading in shared memory to reduce global memory traffic
- Why `threadIdx.x → column` (coalesced) beats `threadIdx.x → row` (strided) by measurable bandwidth
- The +1 padding trick (`tile[32][33]`) that eliminates 32-way shared-memory bank conflicts during transpose

All kernels include automatic validation against a CPU reference and CUDA event-based timing.

## Build & Run

Each exercise is self-contained with its own `Makefile`.

```bash
cd files/2_vector_add
make        # compile
make run    # compile + run
make clean  # remove binary
```

Requires: CUDA toolkit, `nvcc`, a CUDA-capable GPU.

To run on USC CARC, request a GPU node first:

```bash
salloc --gres=gpu:1 --time=01:00:00 --partition=gpu
```

## Results (NVIDIA P100, CARC)

All 7 exercises produce `PASS` or `Validation PASSED` against CPU reference outputs.

Notable performance observations from Exercises 6 and 7:
- **Coalesced vs. uncoalesced** (4096×4096 matrix): coalesced access ran measurably faster due to fewer global memory transactions per warp.
- **Bank conflict padding** (4096×4096 transpose): padded `tile[32][33]` eliminated the 32-way shared-memory conflict, reducing kernel time.

## Repository Structure

```
files/
├── 1_threads_intro/    threads_intro.cu, Makefile
├── 2_vector_add/       vector_add.cu, Makefile
├── 3_reduction/        reduction.cu, Makefile
├── 4_matmul_naive/     matmul_naive.cu, Makefile
├── 5_matmul_shared/    matmul_shared.cu, Makefile
├── 6_coalescing/       coalescing.cu, Makefile
└── 7_bank_conflicts/   bank_conflicts.cu, Makefile
```

> **Note:** Compiled binaries are excluded. Build from source using the Makefiles above.

## References

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA Runtime API Reference](https://docs.nvidia.com/cuda/cuda-runtime-api/)
- Course: EE 508 — Hardware Foundations of Machine Learning, USC Viterbi (Spring 2026), Instructor: Arash Saifhashemi
