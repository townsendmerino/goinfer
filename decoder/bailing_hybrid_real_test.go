//go:build realckpt

// Real-model gate for Ling-3.0-tiny (model_type "bailing_hybrid"): Kimi Delta Attention and MLA layers on a released
// checkpoint, loaded int8int8 with the default MLA projections. Fixture: the go:generate lines in
// refforward_goldens_realckpt_test.go.
//
//	go test -tags realckpt ./decoder/ -run TestBailingHybridReal -v -timeout 30m
package decoder

import (
	"testing"

	"github.com/townsendmerino/goinfer/internal/testgate"
)

func TestBailingHybridReal_gate(t *testing.T) {
	testgate.RequireHeavy(t)
	realLogitOracle(t, assetPath(t, "GOINFER_LING3_TINY"), "../testdata/bailing_hybrid_real_golden.json.gz",
		"bailing_hybrid", "bailing_hybrid", "refforward float64 (Ling-3.0-tiny; int8 resident)")
}
