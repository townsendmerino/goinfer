//go:build realckpt

package decoder

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// TestMLAInt8_promptSet compares int8 MLA arms against f32 MLA on the prompts of
// testdata/mla_int8_promptset.json (token ids per model, from each model's own tokenizer), every arm fed the f32 arm's greedy tokens.
// docs/measurements/mla-int8-2026-12-04/results.md has the rule.
//
//	GOINFER_HEAVY_TESTS=1 go test -count=1 -tags realckpt ./decoder/ -run TestMLAInt8_promptSet -v -timeout 3h
func TestMLAInt8_promptSet(t *testing.T) {
	testgate.RequireHeavy(t)
	const steps, clear = 20, 0.5
	raw, err := os.ReadFile("../testdata/mla_int8_promptset.json")
	if err != nil {
		t.Fatal(err)
	}
	var set map[string][][]int
	if err := json.Unmarshal(raw, &set); err != nil {
		t.Fatal(err)
	}
	for _, md := range []struct{ name, env string }{{"v2lite", "GOINFER_DEEPSEEK_V2LITE"}, {"moonlight", "GOINFER_DEEPSEEK_MOONLIGHT"}} {
		ckpt := assetPath(t, md.env)
		prompts := set[md.name]
		if len(prompts) == 0 {
			t.Fatalf("no prompts for %s", md.name)
		}
		var feed [][]int      // per prompt, the tokens fed: the prompt and then the f32 arm's greedy picks
		var ref [][][]float32 // per prompt, the f32 logits at every generated position
		run := func(arm string, seams *loadSeams, each func(p int, logits [][]float32)) {
			m, err := Load(ckpt, Options{Quant: "int8int8", seams: seams})
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			for p := range prompts {
				if p == len(feed) {
					feed = append(feed, slices.Clone(prompts[p]))
				}
				n := len(feed[p])
				if len(ref) > p {
					n -= steps - 1
				}
				cache := m.NewCache(n + steps)
				var logits []float32
				for _, id := range feed[p][:n] {
					if logits, err = m.forward(id, cache); err != nil {
						t.Fatal(err)
					}
				}
				var got [][]float32
				for i := range steps {
					got = append(got, slices.Clone(logits))
					if i == steps-1 {
						break
					}
					if len(ref) <= p {
						feed[p] = append(feed[p], sampling.Argmax(logits))
					}
					if logits, err = m.forward(feed[p][n+i], cache); err != nil {
						t.Fatal(err)
					}
				}
				each(p, got)
				fmt.Fprintf(os.Stderr, "[mla-set] %s %s prompt %d/%d done\n", md.name, arm, p+1, len(prompts))
			}
		}
		run("f32", &loadSeams{MLAKeepF32: true}, func(_ int, l [][]float32) { ref = append(ref, l) })
		for _, arm := range []string{"q-f32", "kva-f32"} {
			seams := &loadSeams{MLAProjF32: map[string]bool{}}
			if k, ok := strings.CutSuffix(arm, "-f32"); ok {
				seams.MLAProjF32[k] = true
			}
			minCos, agree, total, clearAgree, clearTotal := 1.0, 0, 0, 0, 0
			run(arm, seams, func(p int, l [][]float32) {
				for i := range l {
					a := sampling.Argmax(ref[p][i])
					second := float32(-1e30)
					for j, x := range ref[p][i] {
						if j != a && x > second {
							second = x
						}
					}
					same := sampling.Argmax(l[i]) == a
					c := float64(logitCosine(l[i], ref[p][i]))
					if c < 0.99 {
						fmt.Fprintf(os.Stderr, "[mla-set] %s %s LOW prompt %d step %d cosine %.6f gap %.4f\n", md.name, arm, p, i, c, ref[p][i][a]-second)
					}
					minCos = min(minCos, c)
					total++
					if same {
						agree++
					}
					if ref[p][i][a]-second >= clear {
						clearTotal++
						if same {
							clearAgree++
						} else {
							fmt.Fprintf(os.Stderr, "[mla-set] %s %s MISS prompt %d step %d gap %.4f\n", md.name, arm, p, i, ref[p][i][a]-second)
						}
					}
				}
			})
			fmt.Fprintf(os.Stderr, "[mla-set] RESULT %s %s: min cosine %.6f, agree %d/%d, clear %d/%d\n", md.name, arm, minCos, agree, total, clearAgree, clearTotal)
		}
	}
}
