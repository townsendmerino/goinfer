package config

import (
	"regexp"
	"strings"
)

// Shorthand returns the internal shorthand in text that a reader without the project's working notes cannot
// follow: a task or finding id (upper-case letters, perhaps hyphen-joined, then a number), a commit id, a phase name or a machine's
// nickname. Flag help and the `models` listing are read by strangers and carry none of these; a box is
// described by its hardware instead. Hardware, format and standard names that share an id's shape (AVX2,
// MXFP4, SHA-256, LFM2, an L2 norm, an M1 Pro, GLM-4.5) are not reported.
func Shorthand(text string) []string {
	var out []string
	for _, loc := range idPattern.FindAllStringIndex(text, -1) {
		m := text[loc[0]:loc[1]]
		rest := text[loc[1]:]
		if notAnID[m] || versionTail.MatchString(rest) || appleChip.MatchString(m) && appleChipSuffix.MatchString(rest) {
			continue
		}
		out = append(out, m)
	}
	for _, m := range commitPattern.FindAllString(text, -1) {
		if strings.ContainsAny(m, "0123456789") && strings.ContainsAny(m, "abcdef") {
			out = append(out, m)
		}
	}
	out = append(out, phasePattern.FindAllString(text, -1)...)
	return append(out, machinePattern.FindAllString(text, -1)...)
}

var (
	// An id is upper-case letters, optionally hyphen-joined, then a number and at most one lower-case letter.
	idPattern       = regexp.MustCompile(`\b(?:[A-Z]{1,4}-){0,2}[A-Z]{1,4}-?[0-9]+[a-z]?\b`)
	commitPattern   = regexp.MustCompile(`\b[0-9a-f]{7,40}\b`)
	phasePattern    = regexp.MustCompile(`(?i)\bphase[- ]?[0-9]+`)
	machinePattern  = regexp.MustCompile(`(?i)nobara|mbp2`)
	versionTail     = regexp.MustCompile(`^\.[0-9]`) // GLM-4.5, A1.7B: a version or a size, not an id
	appleChip       = regexp.MustCompile(`^M[1-9]$`)
	appleChipSuffix = regexp.MustCompile(`^ (?:Pro|Max|Ultra)\b`)
	notAnID         = map[string]bool{
		"AVX2": true, "AVX512": true, "SHA-256": true, "UTF-8": true, "MXFP4": true, "NVFP4": true, "LFM2": true,
		"L2": true, // the norm
	}
)
