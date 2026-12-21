package clairic

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

const (
	MaxSpan             = 64
	TrimClasses         = 8
	NumberDigits        = 12
	MinExponent         = -12
	MaxExponent         = 15
	ExponentClasses     = MaxExponent - MinExponent + 2 // 29 (0 = zero, 1..28 = 10^-12..10^15)
	YearDigits          = 4
	YearLow             = 1800
	YearHigh            = 2199
	YearOutside         = YearHigh - YearLow + 1 // 400
	YearClasses         = YearOutside + 1        // 401
	DigitSlots          = NumberDigits + YearDigits + 2 + 2 + 2 + 2
	YearSlot            = NumberDigits
	DaySlot             = NumberDigits + YearDigits
	HourSlot            = NumberDigits + YearDigits + 2
	MinuteSlot          = NumberDigits + YearDigits + 4
	SecondSlot          = NumberDigits + YearDigits + 6
	GroupDigits         = 3
	GroupClasses        = 1000
	GroupLow            = -4
	GroupHigh           = 5
	NumberGroups        = GroupHigh - GroupLow + 1 // 10
	GroupRank           = 256
	LexicalDigits       = 4
	EstimateSpreadLimit = 2.0
	ListSlots           = 32
	NumberWidth         = 2 + ExponentClasses + NumberDigits*10
	DateWidth           = YearDigits*10 + YearClasses + 12 + 31
	TimeWidth           = 24 + 60 + 60
	MaskedLogit         = -1e9
)

// RouteKinds orders the 8 scalar/list field kinds embedded by kind_embedding.
// List item rows for number_list and date_list use indices 8 and 9.
var RouteKinds = [8]string{
	"text",
	"tags",
	"number",
	"date",
	"time",
	"estimate",
	"number_list",
	"date_list",
}

// HeadConfig mirrors clair_head_config.json shipped alongside clair_head.safetensors.
type HeadConfig struct {
	HiddenSize        int    `json:"hidden_size"`
	Bins              int    `json:"bins"`
	PointerWidth      int    `json:"pointer_width"`
	Readout           string `json:"readout"`
	RouteWidth        int    `json:"route_width"`
	RouteLayers       int    `json:"route_layers"`
	RouteHeads        int    `json:"route_heads"`
	SlotRank          int    `json:"slot_rank"`
	EstimateLexical   bool   `json:"estimate_lexical"`
	SpanTrim          bool   `json:"span_trim"`
	AnswerSlots       bool   `json:"answer_slots"`
	AnswerSlotRouting bool   `json:"answer_slot_routing"`
	NumberGroups      bool   `json:"number_groups"`
	NumberPointer     bool   `json:"number_pointer"`
}

func (c *HeadConfig) applyDefaults() {
	if c.Bins == 0 {
		c.Bins = 256
	}
	if c.PointerWidth == 0 {
		c.PointerWidth = 256
	}
	if c.Readout == "" {
		c.Readout = "linear"
	}
	if c.RouteWidth == 0 {
		c.RouteWidth = 1024
	}
	if c.RouteLayers == 0 {
		c.RouteLayers = 2
	}
	if c.RouteHeads == 0 {
		c.RouteHeads = 8
	}
	if c.SlotRank == 0 {
		c.SlotRank = 32
	}
}

func (c HeadConfig) validate() error {
	if c.HiddenSize <= 0 {
		return fmt.Errorf("clairic: invalid hidden_size %d", c.HiddenSize)
	}
	if c.Readout != "lexical" && c.Readout != "linear" {
		return fmt.Errorf("clairic: unsupported readout %q", c.Readout)
	}
	if c.Readout == "lexical" {
		if c.RouteWidth <= 0 || c.RouteHeads <= 0 || c.RouteWidth%c.RouteHeads != 0 {
			return fmt.Errorf("clairic: route_width %d not divisible by route_heads %d", c.RouteWidth, c.RouteHeads)
		}
		if c.SlotRank <= 0 {
			return fmt.Errorf("clairic: invalid slot_rank %d", c.SlotRank)
		}
	}
	if (c.NumberGroups || c.NumberPointer || c.EstimateLexical) && c.Readout != "lexical" {
		return fmt.Errorf("clairic: number_groups/number_pointer/estimate_lexical require lexical readout")
	}
	if c.AnswerSlotRouting && (c.Readout != "lexical" || !c.AnswerSlots) {
		return fmt.Errorf("clairic: answer_slot_routing requires lexical readout and answer_slots")
	}
	return nil
}

// IsClairicDir reports whether dir holds a Clairic extraction head alongside its backbone.
func IsClairicDir(dir string) bool {
	if dir == "" {
		return false
	}
	_, errCfg := os.Stat(filepath.Join(dir, "clair_head_config.json"))
	_, errWt := os.Stat(filepath.Join(dir, "clair_head.safetensors"))
	return errCfg == nil && errWt == nil
}

// LoadConfig reads and validates clair_head_config.json from dir.
func LoadConfig(dir string) (HeadConfig, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "clair_head_config.json"))
	if err != nil {
		return HeadConfig{}, fmt.Errorf("clairic: read config: %w", err)
	}
	var cfg HeadConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return HeadConfig{}, fmt.Errorf("clairic: parse config: %w", err)
	}
	cfg.applyDefaults()
	if err := cfg.validate(); err != nil {
		return HeadConfig{}, err
	}
	return cfg, nil
}
