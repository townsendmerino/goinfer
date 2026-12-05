// w4perm.cu — the in-VRAM nibble permutation for int4 expert slots filled straight from a .giw mapping.
//
// A separate module so that adding it regenerates no other PTX. The mapping holds an int4 tensor's canonical words (element i at
// nibble i); the int4 GEMVs read the permuted words wpack.Permute writes on the host (element i at nibble 2i for i < 4, 2(i-4)+1
// for i >= 4). A slot filled from the mapping is permuted here, in place, after its copy and before any kernel reads it.

extern "C" {
__global__ void w4_nibble_permute(unsigned int* w, int n) {
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
		unsigned int x = w[i], o = 0;
#pragma unroll
		for (int k = 0; k < 8; k++) {
			int p = k < 4 ? 2 * k : 2 * (k - 4) + 1;
			o |= ((x >> (4 * k)) & 0xFu) << (4 * p);
		}
		w[i] = o;
	}
}
}
