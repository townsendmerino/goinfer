package config_test

import (
	"flag"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/app/loadflags"
	"github.com/townsendmerino/goinfer/internal/config"
)

// The shared loading flags' help, as goinfer-chat and goinfer-serve each register it, names no task or finding id,
// commit id, phase or machine nickname.
func TestFlagHelp_carriesNoInternalShorthand(t *testing.T) {
	for _, app := range []struct {
		name string
		app  loadflags.App
	}{{"goinfer-chat", loadflags.Chat}, {"goinfer-serve", loadflags.Serve}} {
		fs := flag.NewFlagSet(app.name, flag.ContinueOnError)
		loadflags.Register(fs, app.app)
		fs.VisitAll(func(f *flag.Flag) {
			if got := config.Shorthand(f.Usage); len(got) > 0 {
				t.Errorf("%s -%s help carries internal shorthand %q", app.name, f.Name, got)
			}
		})
	}
}

func TestShorthand_plants(t *testing.T) {
	for text, want := range map[string][]string{
		"measured on PT5's run":                  {"PT5"},
		"(task-never-swap-2026-09.md S4)":        {"S4"},
		"an M35/M26-class load":                  {"M35", "M26"},
		"finding KS-B3 and G-S10k, row PT1f":     {"KS-B3", "G-S10k", "PT1f"},
		"a clean 400 (audit R-10)":               {"R-10"},
		"goinfer a11c56b 2026-08-24":             {"a11c56b"},
		"dropped in 66d0a05":                     {"66d0a05"},
		"restores every pre-Phase-2 default":     {"Phase-2"},
		"(measured 2026-09-07, nobara-pc)":       {"nobara"},
		"ssh mbp2":                               {"mbp2"},
		"on an M1 Pro, AVX2 or AVX512 and MXFP4": nil,
		"SHA-256, UTF-8, NVFP4, GLM-4.5, LFM2":   nil,
		"Huihui-MoE-5B-A1.7B":                    nil,
		"an RTX 2070 SUPER, 8 GB; 35B-A3B; Q4_K": nil,
		"a decade faded, 1073741824 bytes":       nil,
	} {
		if got := config.Shorthand(text); !slices.Equal(got, want) {
			t.Errorf("Shorthand(%q) = %q, want %q", text, got, want)
		}
	}
}
