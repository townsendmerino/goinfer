//go:build windows

package main

import (
	"fmt"
	"io"
	"os"
	"os/exec"
)

const tlBusyRC = 75

func tlHoldExclusive(_ string, _ float64) (func(), error) {
	return func() {}, nil
}

func tlDayHold(_ string, _ float64, _ bool, _ io.Writer) (func(), int) {
	return nil, 0
}

func runTimingLock(args []string) int {
	if len(args) == 0 {
		fmt.Fprintln(os.Stderr, "usage: repotool timing-lock <run|status|check> [args...]")
		return 2
	}
	switch args[0] {
	case "status", "check":
		fmt.Println("free (windows)")
		return 0
	case "run":
		var cmdArgs []string
		for i := 1; i < len(args); i++ {
			if args[i] == "--" {
				cmdArgs = args[i+1:]
				break
			}
		}
		if len(cmdArgs) == 0 {
			return 1
		}
		cmd := exec.Command(cmdArgs[0], cmdArgs[1:]...)
		cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
		if err := cmd.Run(); err != nil {
			if ee, ok := err.(*exec.ExitError); ok {
				return ee.ExitCode()
			}
			return 1
		}
		return 0
	default:
		return 2
	}
}
