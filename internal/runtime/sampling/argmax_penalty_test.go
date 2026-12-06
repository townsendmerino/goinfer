package sampling

import "testing"

func TestArgmaxEquivalent_falseWhenPenaltiesConfiguredBeforeObserve(t *testing.T) {
	cases := []struct {
		name string
		p    SamplingParams
	}{
		{"repeat", SamplingParams{Temperature: 0, RepeatPenalty: 1.5}},
		{"presence", SamplingParams{Temperature: 0, PresencePenalty: 0.5}},
		{"frequency", SamplingParams{Temperature: 0, FrequencyPenalty: 0.5}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := NewSampler(tc.p)
			if s.ArgmaxEquivalent() {
				t.Fatalf("ArgmaxEquivalent() = true before Observe with %+v, want false", tc.p)
			}
		})
	}
}
