package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

type nightReading struct {
	T           time.Time
	Job         string
	Night       bool
	AvailableMB *float64
	Host        string
	Source      string
}

func (c *nightCtx) memoryReadings(path string) []nightReading {
	if path == "" {
		path = c.memoryLog
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var out []nightReading
	for _, ln := range strings.Split(string(raw), "\n") {
		if strings.TrimSpace(ln) == "" {
			continue
		}
		var m map[string]any
		if json.Unmarshal([]byte(ln), &m) != nil {
			continue
		}
		ts, ok := m["t"].(string)
		if !ok {
			continue
		}
		t, err := time.Parse(time.RFC3339, ts)
		if err != nil {
			continue
		}
		var avail *float64
		if v, ok := vrNum(m["available_mb"]); ok {
			avail = &v
		}
		nightVal, _ := m["night"].(bool)
		out = append(out, nightReading{
			T:           t,
			Job:         nightJSONStr(m, "job"),
			Night:       nightVal,
			AvailableMB: avail,
			Host:        nightJSONStr(m, "host"),
			Source:      nightJSONStr(m, "source"),
		})
	}
	return out
}

func (c *nightCtx) recordReading(t time.Time, job string, night bool, availMB float64, source, path, host string) {
	if path == "" {
		path = c.memoryLog
	}
	if host == "" {
		host, _ = os.Hostname()
	}
	if source == "" {
		source = "start"
	}
	_ = os.MkdirAll(filepath.Dir(path), 0o755)
	rec := map[string]any{
		"t":            t.Format(time.RFC3339),
		"job":          job,
		"night":        night,
		"available_mb": availMB,
		"host":         host,
		"source":       source,
	}
	b, _ := json.Marshal(rec)
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return
	}
	defer f.Close()
	_, _ = f.Write(append(b, '\n'))
}

func (c *nightCtx) dayProfile(host, profilesDir string) (name string, availBytes int64, ok bool, path string) {
	dayName, exists := nightFitProfiles[host]
	if !exists {
		return "", 0, false, ""
	}
	if profilesDir == "" {
		profilesDir = filepath.Join(c.repoRoot, "testdata", "machines")
	}
	p := filepath.Join(profilesDir, dayName+".json")
	m := nightReadJSON(p)
	if m == nil {
		return dayName, 0, false, p
	}
	if v, vok := vrNum(m["available_bytes"]); vok {
		return dayName, int64(v), true, p
	}
	return dayName, 0, false, p
}

func (c *nightCtx) computeNightProfile(host string, t time.Time, readings []nightReading, floorName string, floorBytes int64) (map[string]any, string) {
	last := nightLastBegun(t, c.defaultDeadline)
	first := last.AddDate(0, 0, -(nightWindow - 1))
	firstStr, lastStr := first.Format("2006-01-02"), last.Format("2006-01-02")

	var use []nightReading
	nightSet := map[string]bool{}
	lowest := map[string]float64{}
	for _, r := range readings {
		if !r.Night || r.AvailableMB == nil || r.Host != host {
			continue
		}
		nd := nightOf(r.T)
		if nd < firstStr || nd > lastStr {
			continue
		}
		use = append(use, r)
		nightSet[nd] = true
		if cur, exists := lowest[nd]; !exists || *r.AvailableMB < cur {
			lowest[nd] = *r.AvailableMB
		}
	}
	nights := make([]string, 0, len(nightSet))
	for n := range nightSet {
		nights = append(nights, n)
	}
	sort.Strings(nights)
	if len(use) < nightMinReadings || len(nights) < nightMinNights {
		return nil, fmt.Sprintf("only %d night readings over %d nights in the last %d (the night profile needs %d over %d)",
			len(use), len(nights), nightWindow, nightMinReadings, nightMinNights)
	}
	perNight := make([]float64, 0, len(lowest))
	for _, v := range lowest {
		perNight = append(perNight, v)
	}
	allVals := make([]float64, len(use))
	backfilled := 0
	for i, r := range use {
		allVals[i] = *r.AvailableMB
		if r.Source == "backfill" {
			backfilled++
		}
	}
	mb := nightPercentile(perNight, nightPct)
	if mb2 := nightPercentile(allVals, nightPct); mb2 < mb {
		mb = mb2
	}
	recorded := int64(mb * (1 << 20))
	avail := recorded
	out := map[string]any{
		"name":            host + "-night",
		"available_bytes": avail,
		"percentile":      int(nightPct),
		"window_nights":   nightWindow,
		"readings":        len(use),
		"nights":          len(nights),
		"from":            nights[0],
		"to":              nights[len(nights)-1],
		"backfilled":      backfilled,
		"computed_at":     t.Format(time.RFC3339),
		"per_night":       "lowest; the figure is the lower of the per-night and per-reading percentiles",
		"source":          "night: the fit guard's available reading at each job start in a night window, lowest per night",
	}
	if floorBytes < recorded {
		out["available_bytes"] = floorBytes
		out["recorded_available_bytes"] = recorded
		out["floored_at"] = floorName
	}
	return out, ""
}

func nightFitBinary(opts string) []string {
	toks := strings.Fields(opts)
	backend := ""
	for i, t := range toks {
		if (t == "-backend" || t == "--backend") && i+1 < len(toks) {
			backend = toks[i+1]
		} else if strings.HasPrefix(t, "-backend=") {
			backend = strings.TrimPrefix(t, "-backend=")
		} else if strings.HasPrefix(t, "--backend=") {
			backend = strings.TrimPrefix(t, "--backend=")
		}
	}
	switch backend {
	case "cuda":
		return []string{"go", "run", "-tags", "cuda", "./backend/cuda/cmd/chat"}
	case "metal":
		return []string{"go", "run", "./backend/metal/cmd/chat"}
	default:
		return []string{"go", "run", "./demo/chat"}
	}
}

func (c *nightCtx) fitCheck(models, optsList []string, nightJob bool, host, cwd, profilesDir, readingsPath, nightProfPath string) (checks []map[string]any, refusals, warnings []string) {
	if len(models) == 0 {
		return nil, nil, []string{"no --fit-model: this job's loads are not checked at queue time"}
	}
	dayName, ok := nightFitProfiles[host]
	if !ok {
		return nil, nil, []string{fmt.Sprintf("no recorded machine profile for %q (night FIT_PROFILES): this job's loads are not checked", host)}
	}
	if profilesDir == "" {
		profilesDir = filepath.Join(c.repoRoot, "testdata", "machines")
	}
	name := dayName
	profile := filepath.Join(profilesDir, dayName+".json")
	if nightJob {
		dname, dbytes, dok, dpath := c.dayProfile(host, profilesDir)
		if !dok {
			return nil, []string{fmt.Sprintf("the night floor's day profile %s cannot be read or parsed, so this night job cannot be priced on its floor (MM6 option C): fix the file", dpath)}, warnings
		}
		prof, why := c.computeNightProfile(host, c.now(), c.memoryReadings(readingsPath), dname, dbytes)
		if prof == nil {
			warnings = append(warnings, fmt.Sprintf("%s: this night job is priced on the %s profile", why, name))
		} else {
			outP := nightProfPath
			if outP == "" {
				outP = c.nightProfileP
			}
			_ = nightWriteJSON(outP, prof)
			name = nightJSONStr(prof, "name")
			profile = outP
		}
	}

	runCmd := c.fitRunFn
	if runCmd == nil {
		runCmd = func(cmd []string, dir string) (string, string, int) {
			ec := exec.Command(cmd[0], cmd[1:]...)
			ec.Dir = dir
			var outB, errB bytes.Buffer
			ec.Stdout = &outB
			ec.Stderr = &errB
			err := ec.Run()
			rc := 0
			if err != nil {
				if ee, ok := err.(*exec.ExitError); ok {
					rc = ee.ExitCode()
				} else {
					rc = 1
				}
			}
			return outB.String(), errB.String(), rc
		}
	}

	for i, model := range models {
		opts := ""
		if i < len(optsList) {
			opts = optsList[i]
		}
		mPath := model
		if !strings.HasPrefix(model, "hf:") && !strings.HasPrefix(model, "demo:") {
			if !filepath.IsAbs(model) {
				mPath = filepath.Join(cwd, model)
			}
			if abs, err := filepath.Abs(mPath); err == nil {
				mPath = abs
			}
		}
		cmd := append(nightFitBinary(opts), "fit", mPath, "-profile", profile, "-json")
		if opts != "" {
			cmd = append(cmd, strings.Fields(opts)...)
		}
		stdout, stderr, rc := runCmd(cmd, c.repoRoot)
		verdict := "error"
		var answer map[string]any
		lines := strings.Split(strings.TrimSpace(stdout), "\n")
		for k := len(lines) - 1; k >= 0; k-- {
			var m map[string]any
			if json.Unmarshal([]byte(lines[k]), &m) == nil {
				if v, ok := m["verdict"].(string); ok {
					answer = m
					verdict = v
					break
				}
			}
		}
		switch verdict {
		case "fits", "capped", "unpriced", "refused":
		default:
			verdict = "error"
		}
		checks = append(checks, map[string]any{"model": model, "opts": opts, "profile": name, "verdict": verdict})
		if verdict == "refused" {
			why := "refused"
			if ans, ok := answer["answer"].(map[string]any); ok {
				if dec, ok := ans["Decline"].(string); ok && dec != "" {
					why = strings.SplitN(dec, "\n", 2)[0]
				}
			}
			optLabel := opts
			if optLabel == "" {
				optLabel = "no options"
			}
			refusals = append(refusals, fmt.Sprintf("%s (%s) would be refused on %s: %s", model, optLabel, name, why))
		} else if verdict == "error" {
			all := strings.Split(strings.TrimSpace(stderr+stdout), "\n")
			if len(all) > 2 {
				all = all[len(all)-2:]
			}
			refusals = append(refusals, fmt.Sprintf("the fit check for %s could not run (exit %d): %s", model, rc, strings.Join(all, " ")))
		}
	}
	return checks, refusals, warnings
}

func (c *nightCtx) backfillReadings(runsDir, logPath string) int {
	if runsDir == "" {
		runsDir = c.runs
	}
	have := map[string]bool{}
	for _, r := range c.memoryReadings(logPath) {
		have[fmt.Sprintf("%s|%d", r.Job, r.T.Unix())] = true
	}
	matches, _ := filepath.Glob(filepath.Join(runsDir, "*", "*.log"))
	sort.Strings(matches)
	added := 0
	for _, lp := range matches {
		raw, err := os.ReadFile(lp)
		if err != nil {
			continue
		}
		text := string(raw)
		loc := nightStartLogRe.FindStringSubmatchIndex(text)
		if loc == nil {
			continue
		}
		t, err := time.ParseInLocation("2006-01-02 15:04:05", text[loc[2]:loc[3]], time.Local)
		if err != nil || !nightInWindow(t, c.defaultDeadline) {
			continue
		}
		am := nightFitAvailRe.FindStringSubmatch(text[loc[1]:])
		if am == nil {
			continue
		}
		stem := strings.TrimSuffix(filepath.Base(lp), ".log")
		key := fmt.Sprintf("%s|%d", stem, t.Unix())
		if have[key] {
			continue
		}
		gb, err := strconv.ParseFloat(am[1], 64)
		if err != nil {
			continue
		}
		c.recordReading(t, stem, true, float64(int(gb*1024)), "backfill", logPath, "")
		have[key] = true
		added++
	}
	return added
}
