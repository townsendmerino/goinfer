package fitcmd

import (
	"encoding/json"
	"fmt"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"io"
	"os"
	"strings"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/fit"
)

// ExitRefused is fit -profile's exit code for a load the recorded machine would refuse; 0 is a load that proceeds (it fits,
// is auto-pinned to a smaller context, or cannot be priced).
const ExitRefused = 4

// machineProfile is the part of a testdata/machines entry the check reads.
type machineProfile struct {
	Name           string `json:"name"`
	AvailableBytes int64  `json:"available_bytes"`
}

// profileVerdict is fit -profile -json's output.
type profileVerdict struct {
	Profile        string        `json:"profile"`
	AvailableBytes int64         `json:"available_bytes"`
	Verdict        string        `json:"verdict"` // fits, capped, refused, unpriced
	Answer         fit.FitAnswer `json:"answer"`
}

// verdictOf names a FitAnswer's outcome.
func verdictOf(a fit.FitAnswer) string {
	switch {
	case !a.Fits:
		return "refused"
	case a.Unpriced != "":
		return "unpriced"
	case a.CtxCapped:
		return "capped"
	default:
		return "fits"
	}
}

// profileRoute is what chooses the load -profile prices on the cpu backend, as it chooses fit's cpu line: the -quant given
// (explicitQuant, "" for the per-family default) and -direct-load.
type profileRoute struct {
	explicitQuant string
	directLoad    bool
}

// profileAnswer is the memory check of the load of path under opts against avail bytes available. On the cpu backend it is the
// load fit's cpu line prices (sourceFor): a fresh sidecar's .giw check, the sidecar load's own checks on a .gguf's header where
// the load builds its sidecar first (a refusal of those checks is the answer's Decline), or the direct build's. -stream-weights
// always reads through the sidecar, so -direct-load does not change its route. Another backend is priced on path as given.
func profileAnswer(path string, opts decoder.Options, r profileRoute, avail int64) (fit.FitAnswer, error) {
	if opts.Backend == "auto" {
		opts.Backend = decoder.AutoBackend().Backend
	}
	if opts.Backend != "" && opts.Backend != "cpu" {
		return decoder.FitQueryAvailable(path, opts, avail)
	}
	src, err := sourceFor(path, opts.Quant, r.explicitQuant, "cpu", opts.ResidentContext, r.directLoad && !opts.StreamWeights)
	if err != nil {
		return fit.FitAnswer{}, err
	}
	opts.Backend, opts.Quant, opts.ActQuantGroup = "cpu", src.quant, src.group
	if src.sidecarFor != "cpu" {
		return decoder.FitQueryAvailable(src.path, opts, avail)
	}
	pre := decoder.PreflightSidecarLoadAvailable(src.path, opts, avail)
	if pre.HeaderErr != nil {
		return fit.FitAnswer{}, pre.HeaderErr
	}
	a := pre.Fit
	if pre.Refusal != nil {
		a.Fits, a.Decline = false, pre.Refusal.Error()
	}
	return a, nil
}

// runProfile prices path under opts as Load's memory check would on the machine profilePath records (profileAnswer), without
// loading it, and writes the answer to w. It returns the exit code.
func runProfile(w io.Writer, path, profilePath string, opts decoder.Options, route profileRoute, asJSON bool) int {
	if strings.HasPrefix(path, "hf:") || strings.HasPrefix(path, "demo:") {
		fmt.Fprintf(os.Stderr, "%s: fit -profile prices a local checkpoint; %s is a reference (pull it first)\n", self(), path)
		return 1
	}
	if _, err := os.Stat(path); err != nil {
		fmt.Fprintf(os.Stderr, "%s: %v\n", self(), err)
		return 1
	}
	b, err := os.ReadFile(profilePath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "%s: %v\n", self(), err)
		return 1
	}
	var p machineProfile
	if err := json.Unmarshal(b, &p); err != nil || p.Name == "" {
		fmt.Fprintf(os.Stderr, "%s: %s is not a machine profile (want a testdata/machines entry): %v\n", self(), profilePath, err)
		return 1
	}
	a, err := profileAnswer(path, opts, route, p.AvailableBytes)
	if err != nil {
		fmt.Fprintf(os.Stderr, "%s: %v\n", self(), err)
		return 1
	}
	v := profileVerdict{Profile: p.Name, AvailableBytes: p.AvailableBytes, Verdict: verdictOf(a), Answer: a}
	if asJSON {
		out, _ := json.Marshal(v)
		fmt.Fprintln(w, string(out))
	} else {
		switch v.Verdict {
		case "refused":
			fmt.Fprintf(w, "fit: REFUSED on %s (%s available):\n%s\n", p.Name, mem.GiB(p.AvailableBytes), a.Decline)
		case "unpriced":
			fmt.Fprintf(w, "fit: UNPRICED on %s: %s\n", p.Name, a.Unpriced)
		case "capped":
			fmt.Fprintf(w, "fit: CAPPED on %s: context %d (model allows %d), needs %s of a %s budget\n", p.Name, a.Ctx, a.MaxCtx, mem.GiB(a.NeedBytes), mem.GiB(a.BudgetBytes))
		default:
			fmt.Fprintf(w, "fit: FITS on %s: needs %s of a %s budget\n", p.Name, mem.GiB(a.NeedBytes), mem.GiB(a.BudgetBytes))
		}
	}
	if v.Verdict == "refused" {
		return ExitRefused
	}
	return 0
}
