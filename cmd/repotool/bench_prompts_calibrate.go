package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const (
	bpcFormat      = "essay-v2"
	bpcInstruction = "\n\nThe text above is only filler. Now write a long, detailed essay about the history of the printing press."
)

type bpcStringList []string

func (s *bpcStringList) String() string     { return strings.Join(*s, ",") }
func (s *bpcStringList) Set(v string) error { *s = append(*s, v); return nil }

type bpcIntList []int

func (s *bpcIntList) String() string { return fmt.Sprint([]int(*s)) }
func (s *bpcIntList) Set(v string) error {
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil {
		return err
	}
	*s = append(*s, n)
	return nil
}

func bpcMakePrompt(n int) string {
	parts := make([]string, n)
	for i := range parts {
		parts[i] = "the"
	}
	return strings.Join(parts, " ") + bpcInstruction
}

func bpcPromptTokens(port int, timeout time.Duration, text string) (int, error) {
	payload := map[string]any{
		"model":       "bench",
		"stream":      false,
		"max_tokens":  1,
		"temperature": 0,
		"messages":    []map[string]any{{"role": "user", "content": text}},
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return 0, err
	}
	client := &http.Client{Timeout: timeout}
	resp, err := client.Post(fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", port), "application/json", bytes.NewReader(body))
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		return 0, fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	var doc struct {
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&doc); err != nil {
		return 0, err
	}
	return doc.Usage.PromptTokens, nil
}

func bpcCalibrate(depths []int, tolPct float64, measure func(string) (int, error)) (map[int][2]int, error) {
	out := make(map[int][2]int, len(depths))
	for _, target := range depths {
		n := target
		var best [2]int
		hasBest := false
		for iter := 0; iter < 12; iter++ {
			got, err := measure(bpcMakePrompt(n))
			if err != nil {
				return nil, err
			}
			if !hasBest || math.Abs(float64(got-target)) < math.Abs(float64(best[1]-target)) {
				best = [2]int{n, got}
				hasBest = true
			}
			tol := math.Max(3, float64(target)*tolPct/100.0)
			if math.Abs(float64(got-target)) <= tol {
				break
			}
			denom := got
			if denom < 1 {
				denom = 1
			}
			n = int(float64(n) * float64(target) / float64(denom))
			if n < 1 {
				n = 1
			}
		}
		out[target] = best
	}
	return out, nil
}

func runBenchPromptsCalibrate(args []string) int {
	fs := flag.NewFlagSet("bench-prompts-calibrate", flag.ContinueOnError)
	serveBin := fs.String("serve", "", "path to a built goinfer serve binary")
	var models bpcStringList
	fs.Var(&models, "model", "repeatable KEY=PATH; KEY is the prompts.json key prefix")
	var depths bpcIntList
	fs.Var(&depths, "depth", "repeatable target token depth")
	backend := fs.String("backend", "cuda", "backend name")
	quant := fs.String("quant", "int4", `"none" omits -quant`)
	var serveArgs bpcStringList
	fs.Var(&serveArgs, "serve-arg", "repeatable extra arg passed to serve")
	ctxFlag := fs.Int("ctx", 0, "pass -ctx to serve")
	streamWeights := fs.Bool("stream-weights", false, "pass -stream-weights to serve")
	defaultOut := filepath.Join(clFindRepoRoot(), "scripts", "prompts.json")
	outPath := fs.String("out", defaultOut, "output prompts.json path")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *serveBin == "" || len(models) == 0 || len(depths) == 0 {
		fmt.Fprintln(os.Stderr, "usage: repotool bench-prompts-calibrate --serve BIN --model KEY=PATH --depth N [--depth M ...]")
		return 2
	}
	port := bpEnvInt("CALIB_PORT", 8099)
	timeout := time.Duration(bpEnvInt("CALIB_TIMEOUT", 900)) * time.Second

	existing := map[string]any{}
	if b, err := os.ReadFile(*outPath); err == nil {
		if err := json.Unmarshal(b, &existing); err != nil {
			fmt.Fprintf(os.Stderr, "calibrate: parse %s: %v\n", *outPath, err)
			return 1
		}
		fmt.Fprintf(os.Stdout, "merging into %s (%d existing prompt(s))\n", *outPath, len(existing))
	}

	added := 0
	for _, spec := range models {
		key, rawPath, ok := strings.Cut(spec, "=")
		if !ok {
			fmt.Fprintf(os.Stderr, "calibrate: invalid --model %q (want KEY=PATH)\n", spec)
			return 2
		}
		path := bpExpandHome(rawPath)
		if _, err := os.Stat(path); err != nil {
			fmt.Fprintf(os.Stderr, "calibrate: no model at %s\n", path)
			return 1
		}
		if strings.HasPrefix(path, "/srv/models") || strings.HasPrefix(path, "/Volumes/") {
			fmt.Fprintf(os.Stderr, "calibrate: %s is under the archive — copy it to ~/models first\n", path)
			return 1
		}
		argv := []string{*serveBin, "-model", "bench=" + path, "-backend", *backend, "-addr", fmt.Sprintf("127.0.0.1:%d", port)}
		if *quant != "none" {
			argv = append(argv, "-quant", *quant)
		}
		if *ctxFlag != 0 {
			argv = append(argv, "-ctx", strconv.Itoa(*ctxFlag))
		}
		argv = append(argv, serveArgs...)
		if *streamWeights {
			argv = append(argv, "-stream-weights")
		}
		cmd := exec.Command(argv[0], argv[1:]...)
		bpSetProcGroup(cmd)
		if err := cmd.Start(); err != nil {
			fmt.Fprintf(os.Stderr, "calibrate: start serve: %v\n", err)
			return 1
		}
		rc := func() int {
			defer bpStopProc(cmd, 30*time.Second, 3*time.Second)
			if !bpWaitPort(port, timeout) {
				fmt.Fprintf(os.Stderr, "calibrate: server for %s never came up\n", key)
				return 1
			}
			if _, err := bpcPromptTokens(port, timeout, bpcMakePrompt(8)); err != nil {
				fmt.Fprintf(os.Stdout, "  warmup for %s failed (%v) — continuing\n", key, err)
			}
			res, err := bpcCalibrate(depths, 1.0, func(text string) (int, error) {
				return bpcPromptTokens(port, timeout, text)
			})
			if err != nil {
				fmt.Fprintf(os.Stderr, "calibrate: %s: %v\n", key, err)
				return 1
			}
			for _, target := range depths {
				pair := res[target]
				existing[fmt.Sprintf("%s:%d", key, target)] = map[string]any{
					"words":  pair[0],
					"tokens": pair[1],
					"text":   bpcMakePrompt(pair[0]),
					"format": bpcFormat,
				}
				added++
				fmt.Fprintf(os.Stdout, "  %s depth=%d: %d tokens (%d words)\n", key, target, pair[1], pair[0])
			}
			return 0
		}()
		if rc != 0 {
			return rc
		}
	}

	b, err := json.MarshalIndent(existing, "", " ")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	if err := os.WriteFile(*outPath, append(b, '\n'), 0o644); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	fmt.Fprintf(os.Stdout, "wrote %s: %d calibrated, %d total\n", *outPath, added, len(existing))
	return 0
}
