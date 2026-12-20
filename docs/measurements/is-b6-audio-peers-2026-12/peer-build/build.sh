#!/bin/bash
# IS-B6 peer builds: CUDA (sm_75) and CPU-only of whisper.cpp v1.9.6 and llama.cpp v1.2.0.
set -uo pipefail
P=$HOME/goinfer-work/is-b6/peers
CM=$HOME/.local/bin/cmake
CUDA=(-DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=$HOME/cuda-toolkit/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=$HOME/micromamba/envs/cudabuild/bin/gcc -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler -DCMAKE_CUDA_ARCHITECTURES=75)
COMMON=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF)
rc=0
b() { # src builddir targets... ; extra flags in $EXTRA
  local src=$1 bd=$2; shift 2
  echo "== $(date -Is) configure $src -> $bd"
  $CM -S $P/$src -B $P/$src/$bd "${COMMON[@]}" "${EXTRA[@]}" > $P/$src/$bd.configure.log 2>&1 || { echo "configure FAILED $src/$bd"; rc=1; return; }
  echo "== $(date -Is) build $src/$bd"
  $CM --build $P/$src/$bd -j8 --target "$@" > $P/$src/$bd.build.log 2>&1 || { echo "build FAILED $src/$bd"; rc=1; return; }
  echo "== $(date -Is) done $src/$bd"
}
EXTRA=(-DGGML_CUDA=OFF -DWHISPER_BUILD_EXAMPLES=ON); b whisper.cpp build-cpu whisper-server
EXTRA=(-DGGML_CUDA=OFF -DLLAMA_CURL=OFF); b llama.cpp build-cpu llama-server llama-mtmd-cli
EXTRA=("${CUDA[@]}" -DWHISPER_BUILD_EXAMPLES=ON); b whisper.cpp build-cuda whisper-server
EXTRA=("${CUDA[@]}" -DLLAMA_CURL=OFF); b llama.cpp build-cuda llama-server llama-mtmd-cli
echo "== $(date -Is) all done rc=$rc"
exit $rc
