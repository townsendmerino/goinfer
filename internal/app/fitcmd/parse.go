package fitcmd

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"
)

// ParseInterspersed parses flags and positional operands in any order on fs. When -h or --help appears before a "--"
// terminator, usage is written to os.Stdout and help=true, err=nil is returned; on any other parse error, the flag
// error and usage are written to os.Stderr.
func ParseInterspersed(fs *flag.FlagSet, args []string) (operands []string, help bool, err error) {
	origOut := fs.Output()
	origUsage := fs.Usage
	defer func() {
		fs.SetOutput(origOut)
		fs.Usage = origUsage
	}()

	printUsage := func() {
		if origUsage != nil {
			origUsage()
			return
		}
		fmt.Fprintf(fs.Output(), "Usage of %s:\n", fs.Name())
		fs.PrintDefaults()
	}

	fs.SetOutput(os.Stderr)
	fs.Usage = func() {}

	for rest := args; len(rest) > 0; {
		if err := fs.Parse(rest); err != nil {
			if errors.Is(err, flag.ErrHelp) {
				fs.SetOutput(os.Stdout)
				printUsage()
				return nil, true, nil
			}
			printUsage()
			return nil, false, err
		}
		if fs.NArg() == 0 {
			break
		}
		consumed := len(rest) - fs.NArg()
		if consumedTerminator(fs, rest[:consumed]) {
			operands = append(operands, fs.Args()...)
			break
		}
		operands = append(operands, fs.Arg(0))
		rest = fs.Args()[1:]
	}
	return operands, false, nil
}

func consumedTerminator(fs *flag.FlagSet, slice []string) bool {
	for i := 0; i < len(slice); {
		tok := slice[i]
		if tok == "--" {
			return true
		}
		trimmed := strings.TrimLeft(tok, "-")
		name, _, hasEq := strings.Cut(trimmed, "=")
		if !hasEq {
			if f := fs.Lookup(name); f != nil {
				if b, ok := f.Value.(interface{ IsBoolFlag() bool }); !ok || !b.IsBoolFlag() {
					i += 2
					continue
				}
			}
		}
		i++
	}
	return false
}
