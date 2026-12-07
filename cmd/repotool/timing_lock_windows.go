//go:build windows

package main

import "io"

const tlBusyRC = 75

func tlDayHold(_ string, _ float64, _ bool, _ io.Writer) (func(), int) {
	return nil, 0
}
