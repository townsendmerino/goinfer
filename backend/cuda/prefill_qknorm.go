//go:build cuda

package cuda

import gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"

// qkNormPostRoPE reports whether the layer applies its Q/K norm to the rotated vectors, after RoPE (Hunyuan), and not before.
func (L *cudaLayer) qkNormPostRoPE() bool {
	return L.walk.Attn.QKNorm && L.walk.Attn.QKNormPostRoPE
}

// qkNormRows is decode's qk_norm over M rows: L's Q/K RMSNorm in place on q and on nKV K heads of k, bit-identical to the
// norm applied a token at a time. A KV-shared layer normalizes q only.
func (r *cudaResident) qkNormRows(L *cudaLayer, q, k Buffer, nKV, hd, M int) error {
	p := &L.walk.Attn.QKNormParams
	addOne := int32(0)
	if p.AddOne {
		addOne = 1
	}
	nH, kNorm := r.nH, L.kNorm
	if p.Whole {
		nH, nKV, hd = 1, 1, r.nH*hd
	}
	if L.kvShared {
		// nKV=0 launches no K blocks, and a shared layer has no k_norm weight to bind (an empty Buffer is a nil deref).
		nKV, kNorm = 0, L.qNorm
	}
	return r.launch(r.bQKN, LaunchConfig{GridX: uint32(nH + nKV), GridY: uint32(M), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: 128 * 8},
		Arg(q), Arg(k), Arg(L.qNorm), Arg(kNorm),
		gpu.ArgValue(int32(nH)), gpu.ArgValue(int32(nKV)), gpu.ArgValue(int32(hd)),
		gpu.ArgValue(r.eps), gpu.ArgValue(addOne), gpu.ArgValue(int32(M)))
}
