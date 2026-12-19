#!/usr/bin/env bash
# build_ptx.sh — regenerate cuda/testdata/*.ptx from the .cu sources in this directory (compiled from a fixed staging directory, see STAGE below).
#
# WHY THIS EXISTS
# ---------------
# The cgo-free CUDA backend embeds PTX (go:embed, cuda/kernels.go) and hands it to the
# driver's JIT at run time. That keeps the RUNTIME toolkit-free — but the PTX itself is a
# build-time artifact, and an artifact you cannot regenerate is an artifact you cannot
# review, audit, or change. Every shipped .ptx must be reproducible from a .cu in this
# directory by running this script.
#
# WHY NVRTC AND NOT NVCC
# ----------------------
# nvcc drives a HOST compiler and includes host C++ headers, so it inherits the host
# toolchain's constraints. On this box (gcc 15) nvcc's `cicc` cannot parse libstdc++'s
# bf16 literal in <c++config.h> and dies, even with -allow-unsupported-compiler; CUDA
# 12.6 also refuses gcc > 13 outright. NVRTC compiles CUDA C++ -> PTX with NO host
# compiler and no host headers, so it sidesteps the host-toolchain coupling entirely.
# It only needs the CUDA headers for <cuda_fp16.h> (the f16 group scales).
#
# USAGE
#   ./build_ptx.sh              # rebuild all kernels
#   ./build_ptx.sh fused_qkv    # rebuild one
#
# Override discovery with NVRTC_LIB (dir containing libnvrtc.so.12 AND
# libnvrtc-builtins.so.*) and CUDA_INC (dir containing cuda_fp16.h).
set -euo pipefail
cd "$(dirname "$0")"

ARCH="${ARCH:-compute_75}" # RTX 2070 SUPER (Turing). PTX is forward-compatible via the JIT.

find_first() { for c in "$@"; do [ -e "$c" ] && { echo "$c"; return; }; done; }

if [ -z "${NVRTC_LIB:-}" ]; then
	lib=$(find_first \
		"../../.cuda_tools/nvidia/cuda_nvrtc/lib/libnvrtc.so.12" \
		"$HOME"/.local/lib/python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12 \
		"$HOME"/cuda-toolkit/targets/x86_64-linux/lib/libnvrtc.so.12 \
		"$HOME"/.venv*/lib/python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12 \
		/usr/local/cuda/lib64/libnvrtc.so.12 \
		/usr/lib64/libnvrtc.so.12 || true)
	[ -n "${lib:-}" ] && NVRTC_LIB="$(dirname "$lib")"
fi
if [ -z "${CUDA_INC:-}" ]; then
	hdr=$(find_first \
		"../../.cuda_tools/nvidia/cuda_runtime/include/cuda_fp16.h" \
		"$HOME"/.local/lib/python*/site-packages/nvidia/cuda_runtime/include/cuda_fp16.h \
		"$HOME"/cuda-toolkit/targets/x86_64-linux/include/cuda_fp16.h \
		"$HOME"/.venv*/lib/python*/site-packages/nvidia/cuda_runtime/include/cuda_fp16.h \
		/usr/local/cuda/include/cuda_fp16.h \
		/usr/include/cuda_fp16.h || true)
	[ -n "${hdr:-}" ] && CUDA_INC="$(dirname "$hdr")"
fi
if [ -z "${NVRTC_LIB:-}" ] || [ -z "${CUDA_INC:-}" ]; then
	echo "build_ptx: could not locate NVRTC and/or the CUDA headers." >&2
	echo "  NVRTC_LIB=${NVRTC_LIB:-<not found>}  (needs libnvrtc.so.12 + libnvrtc-builtins.so.*)" >&2
	echo "  CUDA_INC=${CUDA_INC:-<not found>}    (needs cuda_fp16.h)" >&2
	echo "Install with:  pip install nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12" >&2
	echo "then re-run with NVRTC_LIB=... CUDA_INC=... $0" >&2
	exit 1
fi
echo "build_ptx: NVRTC_LIB=$NVRTC_LIB"
echo "build_ptx: CUDA_INC=$CUDA_INC"

targets=("$@")
[ ${#targets[@]} -eq 0 ] && targets=($(ls ./*.cu | xargs -n1 basename | sed 's/\.cu$//'))

# The sources are compiled from ONE FIXED DIRECTORY and the results copied back. NVRTC V12.9.86 emits one of several PTX texts for
# tower_base.cu depending on the absolute directory it compiles in, so building in the checkout made `gate ptx` read FAIL in some
# checkouts and PASS in others (docs/measurements/sb12-cuda-gate-gpu-2026-10-29/ptx-tower-base-path/read.txt). The path below
# reproduces every committed PTX; do not change it without regenerating them. One build at a time may use it (flock).
STAGE=/tmp/goinfer-nvrtc-build/cuda
mkdir -p "$STAGE/out"
exec 9>"$STAGE/../lock"
flock 9
find "$STAGE" -maxdepth 1 -type f \( -name '*.cu' -o -name '*.cuh' \) -delete
find "$STAGE/out" -maxdepth 1 -type f -name '*.ptx' -delete
cp ./*.cu ./*.cuh "$STAGE"/
NVRTC_BIN="${NVRTC_COMPILE_BIN:-$STAGE/nvrtc-compile}"
if [ -z "${NVRTC_COMPILE_BIN:-}" ]; then
	go build -o "$NVRTC_BIN" ./cmd/nvrtc-compile
fi
nvrtc() {
	(cd "$STAGE" && LD_LIBRARY_PATH="$NVRTC_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
		NVRTC_SO="$NVRTC_LIB/libnvrtc.so.12" "$NVRTC_BIN" "$@")
}

mkdir -p testdata
for k in "${targets[@]}"; do
	src="./${k%.cu}.cu"
	[ -f "$src" ] || { echo "build_ptx: no such kernel source: $src" >&2; exit 1; }
	# A kernel that needs a newer PTX target than the directory's builds at it alone; the resident loads it only where the device can
	# run it (an older device's JIT refuses the module) and keeps the compute_75 kernel it replaces.
	karch="$ARCH"
	case "${k%.cu}" in
	gemm_w4a8_tc80 | gemm_f16_tc80) karch=compute_80 ;; # mma.sync m16n8k32 s8
	esac
	nvrtc "$src" "out/${k%.cu}.ptx" "$karch" "$CUDA_INC"
	# The f16 towers' module again for a compute_75 card, where its tensor-core product is two m16n8k8 instead of one m16n8k16.
	if [ "${k%.cu}" = gemm_f16_tc80 ]; then
		nvrtc "$src" "out/${k%.cu}_sm75.ptx" "$ARCH" "$CUDA_INC"
	fi
	# A source that includes kvtype.cuh is also built with the KV cache as f16: <name>_kv16.ptx, the twin module the resident loads
	# for an f16 KV build (docs/completed/task-cuda-f16-kv-2026-10.md). The module above is built WITHOUT the define and must not change.
	if grep -q 'kvtype.cuh' "$src"; then
		nvrtc "$src" "out/${k%.cu}_kv16.ptx" "$ARCH" "$CUDA_INC" -DKV_F16
	fi
	# The modules whose every KV access goes through KV_LDS and the quantizing store are also built with the KV cache as int8 and per-(position,
	# head) f32 scales: <name>_kv8.ptx (docs/measurements/cuda-kv-i8-2026-11/scope.md). A module joins this list only when it is ready; the others
	# do not compile under -DKV_I8 and are not built.
	case "${k%.cu}" in
	gemv_fwd | glue | prefill_batched | decode_fa | decode_splitkv | prefill_splitkv | attn_fused | attn_fused_bm) nvrtc "$src" "out/${k%.cu}_kv8.ptx" "$ARCH" "$CUDA_INC" -DKV_I8 ;;
	esac
	# The four modules whose kernels a capped layer takes (attention, attn_batched, splitkv_scores, the flash-decode lane's fa_partial*)
	# are also built with the attention softcap, at both KV types: <name>_cap.ptx and <name>_kv16_cap.ptx (cuda/attnscore.cuh). The
	# plain modules above do not change.
	case "${k%.cu}" in
	glue | prefill_batched | decode_splitkv | decode_fa)
		for variant in "cap:-DATTN_SOFTCAP" "kv16_cap:-DKV_F16 -DATTN_SOFTCAP"; do
			nvrtc "$src" "out/${k%.cu}_${variant%%:*}.ptx" "$ARCH" "$CUDA_INC" ${variant#*:}
		done
		;;
	esac
done
cp "$STAGE"/out/*.ptx testdata/
