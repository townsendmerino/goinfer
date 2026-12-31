package fitcmd

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/townsendmerino/goinfer/decoder"
)

type backendReport struct {
	Backend   string `json:"backend"`
	Placement string `json:"placement"`
	Ctx       int    `json:"ctx"`
	Reason    string `json:"reason"`
}

type liveReport struct {
	Checkpoint struct {
		Path      string `json:"path"`
		ModelType string `json:"model_type"`
	} `json:"checkpoint"`
	Host struct {
		AvailableBytes int64 `json:"available_bytes"`
	} `json:"host"`
	Backends []backendReport `json:"backends"`
}

func writeLiveJSON(path string, available int64, lines []fitLine) int {
	var report liveReport
	report.Checkpoint.Path = path
	report.Checkpoint.ModelType = decoder.PeekModelType(path)
	report.Host.AvailableBytes = available
	code := 0
	for _, l := range lines {
		row := backendReport{Backend: l.backend}
		switch {
		case !l.known:
			row.Placement, row.Reason = "skipped", "no memory probe available (driver/device not found)"
		case l.loadErr != nil:
			row.Placement, row.Reason = "error", l.loadErr.Error()
			code = 1
		default:
			row.Placement, row.Ctx, row.Reason = l.plan.Placement.String(), l.plan.Ctx, l.plan.Reason
		}
		report.Backends = append(report.Backends, row)
	}
	if err := json.NewEncoder(os.Stdout).Encode(report); err != nil {
		fmt.Fprintf(os.Stderr, "%s: writing live fit JSON: %v\n", self(), err)
		return 1
	}
	return code
}
