package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBenchmarksTLDR_fresh(t *testing.T) {
	root := ccRepoRoot()
	rendered, err := renderBenchmarksTLDR(root, "docs/benchmarks-tldr.json")
	if err != nil {
		t.Fatalf("renderBenchmarksTLDR: %v", err)
	}
	docPath := filepath.Join(root, "docs", "benchmarks.md")
	if err := syncBenchmarksTLDR(docPath, rendered, false); err != nil {
		t.Fatal(err)
	}
}

func TestBenchmarksTLDR_mutationsAndGaps(t *testing.T) {
	dir := t.TempDir()
	gradeRel := "docs/measurements/sample/grade.txt"
	writeTestFile(t, dir, gradeRel, strings.Join([]string{
		"## sample/decode.json",
		`{"file":"decode.json","model":"0.5B","depth":128,"config":"greedy","peer":"ollama","median":1.25,"outcome":"AHEAD"}`,
		`{"file":"decode.json","model":"0.5B","depth":128,"config":"greedy","peer":"llamacpp","median":0.98,"outcome":"AMBIGUOUS-LOW"}`,
		`{"file":"decode.json","model":"7B","depth":128,"config":"greedy","peer":"ollama","outcome":"VOID","why":"ollama: no runs recorded"}`,
	}, "\n")+"\n")
	writeTestFile(t, dir, "docs/measurements/sample/asr.txt", strings.Join([]string{
		"qwen3-asr-0.6b on cuda",
		"  r = 1.720 -> AHEAD",
		"",
		"Every pass, word errors of 1150:",
	}, "\n")+"\n")

	cfgRel := "docs/benchmarks-tldr.json"
	writeTestFile(t, dir, cfgRel, `{
  "rows": [
    {
      "surface": "**CUDA decode**",
      "setting": "depth 128 vs Ollama / llama.cpp",
      "date": "2026-12-23",
      "build": "`+"`4169173a6`"+`",
      "source": "§B18",
      "cells": [
        {
          "label": "0.5B",
          "kind": "peer_decode",
          "grade_file": "docs/measurements/sample/grade.txt",
          "model": "0.5B",
          "depth": 128,
          "peers": ["ollama", "llamacpp"]
        }
      ]
    },
    {
      "surface": "**ASR**",
      "setting": "CUDA",
      "date": "2026-12-18",
      "build": "`+"`a7ab2d1e3`"+`",
      "source": "§B12",
      "cells": [
        {
          "label": "Qwen3-ASR 0.6B",
          "kind": "asr_text",
          "grade_file": "docs/measurements/sample/asr.txt",
          "model": "qwen3-asr-0.6b",
          "backend": "cuda"
        },
        {
          "label": "Voxtral Mini",
          "kind": "gap",
          "gap_reason": "peer refuses audio at default settings"
        }
      ]
    }
  ]
}`)

	rendered, err := renderBenchmarksTLDR(dir, cfgRel)
	if err != nil {
		t.Fatalf("render valid fixture: %v", err)
	}
	if !strings.Contains(rendered, "0.5B 1.25× / 0.98× (AHEAD / no claim)") {
		t.Fatalf("missing peer_decode reading in:\n%s", rendered)
	}
	if !strings.Contains(rendered, "Qwen3-ASR 0.6B 1.72× (AHEAD) · Voxtral Mini: — *(gap: peer refuses audio at default settings)*") {
		t.Fatalf("missing ASR + gap reading in:\n%s", rendered)
	}

	docPath := filepath.Join(dir, "docs", "benchmarks.md")
	writeTestFile(t, dir, "docs/benchmarks.md", "# Title\n\n"+benchmarksTLDRBegin+"\nstale\n"+benchmarksTLDREnd+"\n")
	if err := syncBenchmarksTLDR(docPath, rendered, false); err == nil {
		t.Fatal("stale doc passed syncBenchmarksTLDR check")
	}
	if err := syncBenchmarksTLDR(docPath, rendered, true); err != nil {
		t.Fatalf("write syncBenchmarksTLDR: %v", err)
	}
	if err := syncBenchmarksTLDR(docPath, rendered, false); err != nil {
		t.Fatalf("fresh doc failed syncBenchmarksTLDR: %v", err)
	}

	// Mutating the stored grader ratio must invalidate the committed doc.
	writeTestFile(t, dir, gradeRel, strings.Join([]string{
		"## sample/decode.json",
		`{"file":"decode.json","model":"0.5B","depth":128,"config":"greedy","peer":"ollama","median":1.41,"outcome":"AHEAD"}`,
		`{"file":"decode.json","model":"0.5B","depth":128,"config":"greedy","peer":"llamacpp","median":0.98,"outcome":"AMBIGUOUS-LOW"}`,
	}, "\n")+"\n")
	mutated, err := renderBenchmarksTLDR(dir, cfgRel)
	if err != nil {
		t.Fatalf("render mutated fixture: %v", err)
	}
	if mutated == rendered {
		t.Fatal("mutated grader ratio produced identical rendered table")
	}
	if err := syncBenchmarksTLDR(docPath, mutated, false); err == nil {
		t.Fatal("doc stayed green after underlying grader ratio changed")
	}

	// Referencing a VOID cell without an explicit gap entry must fail rather than silently omit it.
	writeTestFile(t, dir, gradeRel, `{"file":"decode.json","model":"7B","depth":128,"config":"greedy","peer":"ollama","outcome":"VOID","why":"ollama: no runs recorded"}`+"\n")
	writeTestFile(t, dir, cfgRel, `{
  "rows": [
    {
      "surface": "**CUDA decode**",
      "setting": "depth 128",
      "date": "2026-12-23",
      "build": "x",
      "source": "§B18",
      "cells": [
        {
          "label": "7B",
          "kind": "peer_decode",
          "grade_file": "docs/measurements/sample/grade.txt",
          "model": "7B",
          "depth": 128,
          "peers": ["ollama"]
        }
      ]
    }
  ]
}`)
	if _, err := renderBenchmarksTLDR(dir, cfgRel); err == nil || !strings.Contains(err.Error(), "VOID") {
		t.Fatalf("VOID cell error = %v, want VOID refusal", err)
	}

	// A gap cell without gap_reason must fail.
	if err := os.WriteFile(filepath.Join(dir, filepath.FromSlash(cfgRel)), []byte(`{
  "rows": [
    {
      "surface": "**Total**",
      "setting": "crossover",
      "date": "—",
      "build": "—",
      "source": "legacy",
      "cells": [{"kind": "gap"}]
    }
  ]
}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := renderBenchmarksTLDR(dir, cfgRel); err == nil || !strings.Contains(err.Error(), "gap_reason") {
		t.Fatalf("empty gap_reason error = %v, want gap_reason refusal", err)
	}
}
