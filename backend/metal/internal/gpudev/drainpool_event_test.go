//go:build darwin

package gpudev

import "testing"

func TestEncoderDrainPool_unpinsOSThread(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skip("no Metal device: " + err.Error())
	}
	defer d.ReleaseObjects()

	q := d.NewCommandQueue()
	e := q.Begin()
	if !e.pinned {
		t.Fatal("precondition: Begin() should pin OS thread")
	}
	e.FinishEncoding()
	e.Commit()
	e.WaitDone()
	e.DrainPool()
	if e.pinned {
		t.Fatalf("DrainPool() left e.pinned=true (leaked runtime.LockOSThread)")
	}
}

func TestDeviceNewSharedEvent_trackedInLedger(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skip("no Metal device: " + err.Error())
	}
	defer d.ReleaseObjects()

	_, before := d.LedgerLen()
	_ = d.NewSharedEvent()
	_, after := d.LedgerLen()
	if after != before+1 {
		t.Fatalf("NewSharedEvent() object ledger len = %d, want %d", after, before+1)
	}
}
