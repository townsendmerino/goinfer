//go:build !linux

package main

import (
	"fmt"
	"os"
)

func main() {
	fmt.Fprintln(os.Stderr, "nvrtc-compile: only supported on linux")
	os.Exit(2)
}
