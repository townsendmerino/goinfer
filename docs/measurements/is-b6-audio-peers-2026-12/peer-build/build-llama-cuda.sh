#!/bin/bash
# IS-B6: llama.cpp v1.2.0 CUDA build, second attempt: the local CUDA 12.6 toolkit lacks nvml.h, which ggml-cuda includes
# (it loads NVML at run time); the header comes from NVIDIA's nvidia-nvml-dev-cu12 12.6.77 wheel in the is-b6 venv.
set -uo pipefail
P=$HOME/goinfer-work/is-b6/peers; CM=$HOME/.local/bin/cmake; NV=$HOME/goinfer-work/is-b6/venv/lib/python3.14/site-packages/nvidia/nvml_dev/include
mv $P/llama.cpp/build-cuda $P/llama.cpp/build-cuda.attempt1-no-nvml 2>/dev/null
$CM -S $P/llama.cpp -B $P/llama.cpp/build-cuda -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=$HOME/cuda-toolkit/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=$HOME/micromamba/envs/cudabuild/bin/gcc \
  "-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler -I$NV" "-DCMAKE_CXX_FLAGS=-I$NV" -DCMAKE_CUDA_ARCHITECTURES=75 > $P/llama.cpp/build-cuda.configure.log 2>&1 || { echo "configure FAILED"; exit 1; }
echo "== $(date -Is) build"
$CM --build $P/llama.cpp/build-cuda -j8 --target llama-server llama-mtmd-cli > $P/llama.cpp/build-cuda.build.log 2>&1 || { echo "build FAILED"; exit 1; }
echo "== $(date -Is) done"
