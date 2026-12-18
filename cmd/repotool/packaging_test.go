package main

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// packagingTestSums is a release's checksum list: every plain binary, each digest derived from its own name, and the
// assets no package uses.
func packagingTestSums() []string {
	names := []string{"NOTICE.txt", "goinfer-chat-0.5b-darwin-arm64", "goinfer-chat-1.5b-windows-amd64.exe"}
	for _, bin := range []string{"goinfer-serve-", "goinfer-chat-"} {
		for _, p := range []string{"darwin-amd64", "darwin-arm64", "linux-amd64", "linux-arm64", "windows-amd64.exe", "windows-arm64.exe"} {
			names = append(names, bin+p)
		}
	}
	var lines []string
	for _, n := range names {
		lines = append(lines, fmt.Sprintf("%x  %s\n", sha256.Sum256([]byte(n)), n))
	}
	return lines
}

func packagingTestRender(t *testing.T, tag string, lines []string) ([]packagingFile, error) {
	t.Helper()
	sums, err := packagingParseSums(strings.NewReader(strings.Join(lines, "")))
	if err != nil {
		t.Fatal(err)
	}
	return packagingRender(tag, sums)
}

// TestPackaging_digestsFollowTheirURLs: each URL in a rendered file is an asset of the tag, followed by that asset's own
// digest, and the packages cover each platform once.
func TestPackaging_digestsFollowTheirURLs(t *testing.T) {
	lines := packagingTestSums()
	files, err := packagingTestRender(t, "v1.2.3", lines)
	if err != nil {
		t.Fatal(err)
	}
	pair := regexp.MustCompile(`(?i)(?:url "|InstallerUrl: )https://github\.com/townsendmerino/goinfer/releases/download/v1\.2\.3/([^"\s]+)"?\s+(?:sha256 "|InstallerSha256: )([0-9a-f]{64})`)
	got := map[string][]string{}
	for _, f := range files {
		if strings.Contains(f.Body, "<no value>") {
			t.Errorf("%s has an unfilled field", f.Path)
		}
		for _, m := range pair.FindAllStringSubmatch(f.Body, -1) {
			if want := fmt.Sprintf("%x", sha256.Sum256([]byte(m[1]))); strings.ToLower(m[2]) != want {
				t.Errorf("%s: %s carries digest %s, want %s", f.Path, m[1], m[2], want)
			}
			got[filepath.Base(f.Path)] = append(got[filepath.Base(f.Path)], m[1])
		}
		if n := strings.Count(f.Body, "/releases/download/"); n != len(got[filepath.Base(f.Path)]) {
			t.Errorf("%s: %d download URLs, %d followed by a digest", f.Path, n, len(got[filepath.Base(f.Path)]))
		}
	}
	for file, want := range map[string][]string{
		"goinfer.rb": {
			"goinfer-chat-darwin-amd64", "goinfer-chat-darwin-arm64", "goinfer-chat-linux-amd64", "goinfer-chat-linux-arm64",
			"goinfer-serve-darwin-amd64", "goinfer-serve-darwin-arm64", "goinfer-serve-linux-amd64", "goinfer-serve-linux-arm64",
		},
		"townsendmerino.goinfer.installer.yaml": {"goinfer-serve-windows-amd64.exe", "goinfer-serve-windows-arm64.exe"},
	} {
		slices.Sort(got[file])
		if !slices.Equal(got[file], want) {
			t.Errorf("%s downloads %v, want %v", file, got[file], want)
		}
	}
}

// TestPackaging_platformBlocks: a formula's block for a platform downloads that platform's binaries.
func TestPackaging_platformBlocks(t *testing.T) {
	files, err := packagingTestRender(t, "v1.2.3", packagingTestSums())
	if err != nil {
		t.Fatal(err)
	}
	osName, arch := "", ""
	seen := 0
	for line := range strings.Lines(files[0].Body) {
		switch strings.TrimSpace(line) {
		case "on_macos do":
			osName = "darwin"
		case "on_linux do":
			osName = "linux"
		case "on_arm do":
			arch = "arm64"
		case "on_intel do":
			arch = "amd64"
		}
		if strings.Contains(line, "/releases/download/") {
			seen++
			if !strings.Contains(line, "-"+osName+"-"+arch+`"`) {
				t.Errorf("under %s/%s: %s", osName, arch, strings.TrimSpace(line))
			}
		}
	}
	if seen != 8 {
		t.Errorf("%d URLs seen, want 8", seen)
	}
}

func TestPackaging_wingetLayout(t *testing.T) {
	files, err := packagingTestRender(t, "v1.2.3", packagingTestSums())
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]string{
		"townsendmerino.goinfer.yaml":              "version",
		"townsendmerino.goinfer.installer.yaml":    "installer",
		"townsendmerino.goinfer.locale.en-US.yaml": "defaultLocale",
	}
	for _, f := range files[1:] {
		dir, name := filepath.ToSlash(filepath.Dir(f.Path)), filepath.Base(f.Path)
		if dir != "winget/manifests/t/townsendmerino/goinfer/1.2.3" {
			t.Errorf("%s is not where winget-pkgs wants it", f.Path)
		}
		for _, l := range []string{"PackageIdentifier: townsendmerino.goinfer\n", "PackageVersion: 1.2.3\n", "ManifestType: " + want[name] + "\n"} {
			if !strings.Contains(f.Body, l) {
				t.Errorf("%s has no %q", name, l)
			}
		}
		delete(want, name)
	}
	if len(want) > 0 {
		t.Errorf("not rendered: %v", want)
	}
}

func TestPackaging_orderDoesNotMatter(t *testing.T) {
	lines := packagingTestSums()
	a, err := packagingTestRender(t, "v1.2.3", lines)
	if err != nil {
		t.Fatal(err)
	}
	slices.Reverse(lines)
	b, err := packagingTestRender(t, "v1.2.3", lines)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(a, b) {
		t.Error("the same digests in another order render other files")
	}
}

func TestPackaging_refuses(t *testing.T) {
	lines := packagingTestSums()
	for _, tag := range []string{"", "1.2.3", "v1.2", "v1.2.3-rc1", "v01.2.3", "v1.2.3\nx", "backend/cuda/v1.2.3"} {
		if _, err := packagingTestRender(t, tag, lines); err == nil {
			t.Errorf("tag %q was accepted", tag)
		}
	}
	short := slices.DeleteFunc(slices.Clone(lines), func(l string) bool { return strings.HasSuffix(l, "goinfer-chat-linux-arm64\n") })
	if _, err := packagingTestRender(t, "v1.2.3", short); err == nil || !strings.Contains(err.Error(), "goinfer-chat-linux-arm64") {
		t.Errorf("a missing asset: %v, want an error naming it", err)
	}
	for _, bad := range []string{"deadbeef  goinfer-serve-linux-amd64\n", "<html>\n", lines[0] + strings.Repeat("0", 64) + lines[0][64:]} {
		if _, err := packagingParseSums(strings.NewReader(bad)); err == nil {
			t.Errorf("checksum list %q was accepted", bad)
		}
	}
}

func TestPackaging_command(t *testing.T) {
	dir := t.TempDir()
	sums := filepath.Join(dir, "checksums.txt")
	if err := os.WriteFile(sums, []byte(strings.Join(packagingTestSums(), "")), 0o644); err != nil {
		t.Fatal(err)
	}
	if code := runPackaging([]string{"--tag", "v1.2.3", "--checksums", sums, "--out", dir}); code != 0 {
		t.Fatalf("exit %d", code)
	}
	b, err := os.ReadFile(filepath.Join(dir, "homebrew", "Formula", "goinfer.rb"))
	if err != nil || !strings.Contains(string(b), `version "1.2.3"`) {
		t.Errorf("formula: %v\n%s", err, b)
	}
	if code := runPackaging([]string{"--tag", "v1.2.3"}); code != 2 {
		t.Errorf("missing flags: exit %d, want 2", code)
	}
}
