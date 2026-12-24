// Package interp holds the configuration and captured intermediate records for
// opt-in forward-pass interpretability traces (post-activation MLP neuron spikes,
// per-head post-softmax attention weights and entropy, MoE router boundary margins,
// and per-layer sublayer residual contributions). It imports only the standard library
// so both decoder and cpuengine can share its types without an import cycle.
package interp
