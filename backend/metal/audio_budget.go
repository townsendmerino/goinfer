//go:build darwin

package metal

import (
	"fmt"

	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// audioTowerFits refuses an audio encoder whose device memory is over the resident memory guard's budget (residentBudget,
// which the memory available now tightens), so the caller keeps it on the CPU. Unified memory pages to swap where a discrete
// card refuses the allocation, so waiting for a failed allocation would be too late.
func audioTowerFits(need int64) error {
	budget, ok := residentBudget()
	return overBudget(need, budget, ok)
}

// overBudget is audioTowerFits' rule; an unreadable budget (ok false) refuses nothing, as the resident guard does.
func overBudget(need, budget int64, ok bool) error {
	if !ok || need <= budget {
		return nil
	}
	return fmt.Errorf("the encoder needs %s of device memory, over this machine's budget of %s", mem.GiB(need), mem.GiB(budget))
}
