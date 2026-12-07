//go:build windows

package main

import "fmt"

func runNight(_ []string) int {
	fmt.Println("night: unsupported on Windows")
	return 1
}
