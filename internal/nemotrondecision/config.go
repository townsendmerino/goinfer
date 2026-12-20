// Package nemotrondecision implements NVIDIA's Nemotron 3.5 Decision 8B
// decision pipeline: decision.json loading, prompt preparation matching
// decision_utils.py / decision_template.jinja, and single-pass bidirectional
// option scoring through the backbone's lm_head rows.
package nemotrondecision

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
)

const (
	KindNoul   = "noul"
	KindChoice = "choice"
	KindScore  = "score"

	LayoutStateSeesOwnQuestion = "state_sees_own_question"
	LayoutStateSeesNoQuestions = "state_sees_no_questions"
	LayoutStateSeesAll         = "state_sees_all_questions"
)

// Config is decision.json from a Nemotron 3.5 Decision checkpoint.
type Config struct {
	Labels                  map[string][]string `json:"labels"`
	Temperature             map[string]float64  `json:"temperature"`
	NoulOptions             []string            `json:"noul_options"`
	MaxCandidatesPerRead    int                 `json:"max_candidates_per_read"`
	MaxQuestions            int                 `json:"max_questions"`
	MaxInputTokens          int                 `json:"max_input_tokens"`
	ReadoutTokenID          int                 `json:"readout_token_id"`
	StateEndTokenID         *int                `json:"state_end_token_id"`
	DecisionAttentionLayout string              `json:"decision_attention_layout"`
}

// IsDecisionDir reports whether path is a Nemotron Decision checkpoint directory
// carrying both decision.json and decision_template.jinja.
func IsDecisionDir(path string) bool {
	if path == "" {
		return false
	}
	for _, name := range []string{"decision.json", "decision_template.jinja"} {
		st, err := os.Stat(filepath.Join(path, name))
		if err != nil || st.IsDir() {
			return false
		}
	}
	return true
}

// LoadConfig reads and validates dir/decision.json and verifies dir/decision_template.jinja exists.
func LoadConfig(dir string) (*Config, error) {
	if _, err := os.Stat(filepath.Join(dir, "decision_template.jinja")); err != nil {
		return nil, fmt.Errorf("nemotrondecision: decision_template.jinja: %w", err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "decision.json"))
	if err != nil {
		return nil, fmt.Errorf("nemotrondecision: decision.json: %w", err)
	}
	var cfg Config
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("nemotrondecision: decision.json: %w", err)
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &cfg, nil
}

// Validate checks that every required field of decision.json is well-formed.
func (c *Config) Validate() error {
	if len(c.NoulOptions) != 2 || c.NoulOptions[0] != "false" || c.NoulOptions[1] != "true" {
		return fmt.Errorf("nemotrondecision: noul_options must be [\"false\", \"true\"], got %v", c.NoulOptions)
	}
	if c.MaxCandidatesPerRead < 1 || c.MaxQuestions < 1 || c.MaxInputTokens < 1 {
		return fmt.Errorf("nemotrondecision: max_candidates_per_read, max_questions, and max_input_tokens must be positive")
	}
	if c.ReadoutTokenID < 0 {
		return fmt.Errorf("nemotrondecision: readout_token_id must be non-negative, got %d", c.ReadoutTokenID)
	}
	if c.StateEndTokenID != nil && (*c.StateEndTokenID < 0 || *c.StateEndTokenID == c.ReadoutTokenID) {
		return fmt.Errorf("nemotrondecision: state_end_token_id (%d) must be non-negative and distinct from readout_token_id (%d)", *c.StateEndTokenID, c.ReadoutTokenID)
	}
	switch c.DecisionAttentionLayout {
	case "", LayoutStateSeesOwnQuestion, LayoutStateSeesNoQuestions, LayoutStateSeesAll:
	default:
		return fmt.Errorf("nemotrondecision: unsupported decision_attention_layout %q", c.DecisionAttentionLayout)
	}
	for _, kind := range []string{KindChoice, KindScore, KindNoul} {
		labels := c.Labels[kind]
		if len(labels) == 0 {
			return fmt.Errorf("nemotrondecision: missing labels for %q", kind)
		}
		seen := make(map[string]bool, len(labels))
		for _, lb := range labels {
			if lb == "" || seen[lb] {
				return fmt.Errorf("nemotrondecision: empty or duplicate label %q for %q", lb, kind)
			}
			seen[lb] = true
		}
		temp := c.TemperatureFor(kind)
		if math.IsNaN(temp) || math.IsInf(temp, 0) || temp <= 0 {
			return fmt.Errorf("nemotrondecision: temperature for %q must be finite and positive, got %v", kind, temp)
		}
	}
	return nil
}

// TemperatureFor returns the configured temperature for kind (default 1.0).
func (c *Config) TemperatureFor(kind string) float64 {
	if c.Temperature != nil {
		if t, ok := c.Temperature[kind]; ok {
			return t
		}
	}
	return 1.0
}
