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
	MaxExpert int64 // an upper bound of one expert
	Dense     int64 // a lower bound of the weights read every token
	Experts   int   // every routed expert
	Layers    int   // the blocks that hold them
}

// GGUFExpertBounds reads ExpertBounds from g for a model of numLayers blocks with nExperts routed experts a block. Lower
// bounds price an element at four bits, the smallest a sidecar stores, and take two pages off every expert projection (a
// pager keeps a projection's page-aligned interior); the upper bound prices a byte an element. Dense counts the token
// embedding and the attention projections alone, which every family holds. Blocks past numLayers are not counted: a load
// drops them.
func GGUFExpertBounds(g *gguf.GGUFFile, numLayers, nExperts int) ExpertBounds {
	var e ExpertBounds
	if nExperts <= 0 {
		return e
	}
	trim := int64(nExperts) * 2 * int64(os.Getpagesize()-1)
	perExpert := map[int]int64{}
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
			e.Dense += elems / 2
			continue
		}
		rest, ok := strings.CutPrefix(name, "blk.")
		if !ok {
			continue
		}
		idx, tail, _ := strings.Cut(rest, ".")
		li, err := strconv.Atoi(idx)
		if err != nil || li >= numLayers {
			continue
		}
		switch {
		case len(dims) == 3 && strings.HasSuffix(tail, "_exps.weight"):
			e.Total += max(elems/2-trim, 0)
			perExpert[li] += elems/int64(nExperts) + 1
		case tail == "attn_q.weight" || tail == "attn_k.weight" || tail == "attn_v.weight" || tail == "attn_output.weight":
			e.Dense += elems / 2
		}
	}
	for _, b := range perExpert {
		e.MaxExpert = max(e.MaxExpert, b)
	}
	e.Layers, e.Experts = len(perExpert), len(perExpert)*nExperts
	return e
}
