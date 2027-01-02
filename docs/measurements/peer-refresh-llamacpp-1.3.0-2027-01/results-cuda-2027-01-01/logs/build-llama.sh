#!/bin/bash
# llama.cpp v1.3.0, CUDA (v1.2.0's build-cuda options) and CPU only (v1.2.0's build options, all defaults but Release)
set -e
cd ~/goinfer-bench/peers
[ -d llama.cpp-v1.3.0 ] || git -c advice.detachedHead=false clone --depth 1 -b v1.3.0 https://github.com/ggml-org/llama.cpp llama.cpp-v1.3.0
cd llama.cpp-v1.3.0; git rev-parse HEAD
export PATH=$HOME/cuda-toolkit/bin:~/.local/lib/python3.14/site-packages/cmake/data/bin:$PATH
LF="-Wl,-rpath,$HOME/cuda-extra/lib -Wl,-rpath,$HOME/cuda-toolkit/lib64 -L$HOME/cuda-toolkit/lib64 -L$HOME/cuda-extra/lib"
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release -DLLAMA_UI_HUGGING_FACE=OFF \
  -DCMAKE_CUDA_COMPILER=$HOME/cuda-toolkit/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=$HOME/micromamba/envs/cudabuild/bin/gcc \
  "-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler -I$HOME/goinfer-bench/peers/nvml-include" \
  "-DCMAKE_EXE_LINKER_FLAGS=$LF" "-DCMAKE_SHARED_LINKER_FLAGS=$LF"
cmake --build build-cuda --target llama-server -j 14
echo BUILD-CUDA-DONE $(date +%T)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j 14
echo BUILD-CPU-DONE $(date +%T)
sha256sum build-cuda/bin/llama-server build/bin/llama-server
