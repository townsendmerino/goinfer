package arch

// Loop describes a looped decoder (Nanbeige4.3): its NumLayers layer visits run the PhysLayers physical layers in order,
// NumLayers/PhysLayers times. Every visit has its own KV slot; visit i uses physical layer i mod PhysLayers's weights
// (WeightLayerOf), so a build loads, a .giw stores and the memory plan prices PhysLayers layers.
type Loop struct {
	PhysLayers    int
	SkipFinalNorm bool // false: FinalNorm also runs after every loop but the last, as well as before the LM head
}

// StoredLayers is the number of layers whose weights a build loads and a .giw stores: the physical layers of a looped
// decoder or an Inkling 2 model, else NumLayers.
func (a *Architecture) StoredLayers() int {
	switch {
	case a.Loop != nil:
		return a.Loop.PhysLayers
	case a.Inkling2 != nil:
		return a.Inkling2.PhysLayers
	case a.SenseNovaLoop != nil:
		return a.SenseNovaLoop.PhysLayers
	}
	return a.NumLayers
}
