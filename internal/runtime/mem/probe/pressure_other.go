//go:build !darwin && !linux

package probe

func readPressure() (PressureSample, bool) { return PressureSample{}, false }

func swapIOBytes() (inBytes, outBytes int64, ok bool) { return 0, 0, false }
