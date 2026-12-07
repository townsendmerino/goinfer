package sidecar

import (
	"os"
	"strings"

	"github.com/townsendmerino/aikit/v2/gguf"
)

// ProjectedSidecarBytes is the size a sidecar built at quant will have, projected from the source
// GGUF's tensor shapes (a header read: no weights are paged in). The source's own size is not a
// usable proxy: the sources are already quantized, so a sidecar can be larger than its source and a
// check on the source's size could pass while the transcode still ran out of disk.
//
// Pricing, per element, the payload plus its scales, rounded up:
//   - matrices at the quant: int4 0.5 B + an f32 scale per group of 32 (per row, rounded up);
//     int8/int8int8 1 B + scales;
//     int4mix puts FFN tensors at int4 and the rest at int8; f32 4 B;
//   - the token embedding and LM head at int8 under int4 and int4mix (the loader's pin);
//   - vectors (norms, biases) at f32.
//
// A fixed allowance per tensor and per file covers the header, shapes and alignment, and a 3% margin the
// rest (on a tiny model those fixed costs are most of the file; on a real one, noise). ok is false when the header does not
// parse; the caller then falls back to the source's size.
func ProjectedSidecarBytes(ops Ops, ggufPath, quant string) (int64, bool) {
	g, err := ops.OpenGGUFMmap(ggufPath)
	if err != nil {
		return 0, false
	}
	defer g.Close()
	return ProjectedGGUFSidecarBytes(g, quant)
}

// ProjectedGGUFSidecarBytes is ProjectedSidecarBytes over an already-parsed header. It reads only tensor names and
// shapes, so g may be parsed from a prefix of the file that ends after the tensor directory (pull projects the sidecar
// of a file it has not fetched yet).
func ProjectedGGUFSidecarBytes(g *gguf.GGUFFile, quant string) (int64, bool) {
	const (
		perTensor = 256     // name, kind, shape and alignment padding
		perFile   = 1 << 16 // header, config and the frame
	)
	total := float64(perFile)
	for _, name := range g.Names() {
		dims, ok := g.Dims(name)
		if !ok {
			return 0, false
		}
		total += perTensor
		n := 1.0
		for _, d := range dims {
			n *= float64(d)
		}
		if len(dims) < 2 {
			total += n * 4 // vectors stay f32
			continue
		}
		// Scales are per group of 32 along a row (GGUF dims[0] is the row), rounded up per row.
		cols := float64(dims[0])
		rows := n / cols
		groups := rows * float64((dims[0]+31)/32)
		int4 := n*0.5 + groups*4
		int8 := n + groups*4
		pinned := strings.HasPrefix(name, "token_embd") || strings.HasPrefix(name, "output.")
		switch quant {
		case "", "f32":
			total += n * 4
		case "int4":
			if pinned {
				total += int8
			} else {
				total += int4
			}
		case "int4mix":
			if !pinned && strings.Contains(name, "ffn_") {
				total += int4
			} else {
				total += int8
			}
		default: // int8, int8int8
			total += int8
		}
	}
	return int64(total * 1.03), true
}

// ProjectedDirSidecarBytes is projectedSidecarBytes for a safetensors directory: the sizes of its .safetensors
// files, scaled from a 16-bit source to the quant's bytes per element with its group scales (int4 0.5 + 4/32, int8 1 +
// 4/32, f32 4), plus the same 3% margin. A bundled vision tower is in the files and not in the sidecar, and an f32 source
// is twice the elements' bytes, so both over-count, which is the safe direction for a disk check. ok is false when the
// directory holds no .safetensors file.
func ProjectedDirSidecarBytes(dir, quant string) (int64, bool) {
	ents, err := os.ReadDir(dir)
	if err != nil {
		return 0, false
	}
	var src int64
	for _, e := range ents {
		if !strings.HasSuffix(e.Name(), ".safetensors") {
			continue
		}
		if fi, err := e.Info(); err == nil {
			src += fi.Size()
		}
	}
	if src == 0 {
		return 0, false
	}
	perElem := 1 + 4.0/32 // int8, int8int8, int4mix (its attention stays int8)
	switch quant {
	case "", "f32":
		perElem = 4
	case "int4":
		perElem = 0.5 + 4.0/32
	}
	return int64(float64(src) / 2 * perElem * 1.03), true
}
