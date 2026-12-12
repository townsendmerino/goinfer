package paging

import (
	"os"
	"strconv"
	"strings"

	"github.com/townsendmerino/aikit/v2/gguf"
)

// ExpertBounds are bounds, read from a .gguf's tensor directory, on what a working-set prediction reads from the sidecar
// .giw built from that file (MappedExpertBytes, and the dense weights), each on the side that makes the predicted rate no
// lower than the one computed on the sidecar: a check made before the sidecar is written refuses only what the load would.
type ExpertBounds struct {
	Total     int64 // a lower bound of the routed-expert bytes the mapping backs, 0 where the file names no routed experts
	MaxExpert int64 // an upper bound of one expert, before a pager trims it to whole pages
	Dense     int64 // a lower bound of the weights read every token
	Experts   int   // every routed expert
	Layers    int   // a lower bound of the layers a load holds: the blocks the file names
}

// storedWidth is the stored bytes of n elements of a matmul tensor at quant, by what the tensor is: a bound from below
// (lower) or from above. A sidecar stores int4 as a nibble an element and int8 as a byte; which tensor takes which at each
// quant is wbuild.MatmulQuant's and QuantMode.Embedding's rule. At int4 the embedding is priced as int4, the smaller of
// the two heads a load can take. ok is false at a quant weight paging cannot read (mem.QuantPages).
func storedWidth(quant string) (expert, attn, embed func(n int64) int64, ok bool) {
	nibble := func(n int64) int64 { return n / 2 }
	whole := func(n int64) int64 { return n }
	switch quant {
	case "int4":
		return nibble, nibble, nibble, true
	case "int4mix":
		return nibble, whole, whole, true
	case "int8", "int8int8":
		return whole, whole, whole, true
	}
	return nil, nil, nil, false
}

// GGUFExpertBounds reads ExpertBounds from g for a load at quant of a model of numLayers layers with nExperts routed
// experts a block; the zero value at a quant storedWidth does not price. Lower bounds price each tensor at the width the
// sidecar stores it and take two pages off every expert projection (a pager keeps a projection's page-aligned interior).
// MaxExpert prices a byte an element, which no stored width exceeds. Dense counts the token embedding and the attention
// projections alone, which every family holds. Blocks past numLayers are not counted: a load drops them.
func GGUFExpertBounds(g *gguf.GGUFFile, numLayers, nExperts int, quant string) ExpertBounds {
	var e ExpertBounds
	expert, attn, embed, ok := storedWidth(quant)
	if nExperts <= 0 || !ok {
		return e
	}
	trim := int64(nExperts) * 2 * int64(os.Getpagesize()-1)
	perExpert := map[int]int64{}
	blocks := map[int]bool{}
	for _, name := range g.Names() {
		dims, ok := g.Dims(name)
		if !ok || len(dims) < 2 {
			continue
		}
		elems := int64(1)
		for _, d := range dims {
			elems *= int64(d)
		}
		if name == "token_embd.weight" {
			e.Dense += embed(elems)
			continue
		}
		rest, ok := strings.CutPrefix(name, "blk.")
		if !ok {
			continue
		}
		idx, tail, _ := strings.Cut(rest, ".")
		li, err := strconv.Atoi(idx)
		if err != nil || li < 0 || li >= numLayers {
			continue
		}
		blocks[li] = true
		switch {
		case len(dims) == 3 && strings.HasSuffix(tail, "_exps.weight"):
			e.Total += max(expert(elems)-trim, 0)
			perExpert[li] += elems/int64(nExperts) + 1
		case tail == "attn_q.weight" || tail == "attn_k.weight" || tail == "attn_v.weight" || tail == "attn_output.weight":
			e.Dense += attn(elems)
		}
	}
	for _, b := range perExpert {
		e.MaxExpert = max(e.MaxExpert, b)
	}
	e.Layers, e.Experts = len(blocks), len(perExpert)*nExperts
	return e
}
