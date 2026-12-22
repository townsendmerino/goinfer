//go:build !darwin || !arm64

package cpuengine

func decodeMatmulWorkers() int { return 0 }
