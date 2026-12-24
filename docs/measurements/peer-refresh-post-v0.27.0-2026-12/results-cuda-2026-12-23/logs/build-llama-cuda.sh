#!/bin/bash
# llama.cpp v1.2.0 with CUDA, the options of llama.cpp-v1.1.1-build.sh, in its own build folder
set -e
cd ~/goinfer-bench/peers/llama.cpp-v1.2.0
export PATH=$HOME/cuda-toolkit/bin:~/.local/lib/python3.14/site-packages/cmake/data/bin:$PATH
LF="-Wl,-rpath,$HOME/cuda-extra/lib -Wl,-rpath,$HOME/cuda-toolkit/lib64 -L$HOME/cuda-toolkit/lib64 -L$HOME/cuda-extra/lib"
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release -DLLAMA_UI_HUGGING_FACE=OFF \
  -DCMAKE_CUDA_COMPILER=$HOME/cuda-toolkit/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=$HOME/micromamba/envs/cudabuild/bin/gcc \
  "-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler -I$HOME/goinfer-bench/peers/nvml-include" \
  "-DCMAKE_EXE_LINKER_FLAGS=$LF" "-DCMAKE_SHARED_LINKER_FLAGS=$LF"
cmake --build build-cuda --target llama-server -j 14
echo BUILD-DONE $(date +%T)
