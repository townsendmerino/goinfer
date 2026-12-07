package main

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"sort"
	"strings"
)

const siteReleaseMinAssets = 20

type ghReleaseAsset struct {
	Name string `json:"name"`
	Size int64  `json:"size"`
	URL  string `json:"url"`
}

type ghRelease struct {
	TagName     string           `json:"tagName"`
	PublishedAt string           `json:"publishedAt"`
	URL         string           `json:"url"`
	Assets      []ghReleaseAsset `json:"assets"`
}

type siteReleaseOut struct {
	Tag       string            `json:"tag"`
	Published string            `json:"published"`
	URL       string            `json:"url"`
	Assets    []ghReleaseAsset  `json:"assets"`
	Checksums map[string]string `json:"checksums"`
}

func runSiteReleaseData(args []string) int {
	tag := "latest"
	outPath := "release.json"
	if len(args) >= 1 {
		tag = args[0]
	}
	if len(args) >= 2 {
		outPath = args[1]
	}
	const repo = "townsendmerino/goinfer"
	runGH := func(ghArgs ...string) ([]byte, error) {
		out, err := exec.Command("gh", ghArgs...).Output()
		if err != nil {
			return nil, fmt.Errorf("gh %s: %w", strings.Join(ghArgs, " "), err)
		}
		return out, nil
	}
	if tag == "latest" {
		raw, err := runGH("release", "view", "--repo", repo, "--json", "tagName")
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		var t struct {
			TagName string `json:"tagName"`
		}
		if err := json.Unmarshal(raw, &t); err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		tag = t.TagName
	}
	raw, err := runGH("release", "view", tag, "--repo", repo, "--json", "tagName,publishedAt,url,assets")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	var rel ghRelease
	if err := json.Unmarshal(raw, &rel); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	if len(rel.Assets) < siteReleaseMinAssets {
		fmt.Fprintf(os.Stderr, "%s: only %d assets attached (expected at least %d); the upload is not finished\n", tag, len(rel.Assets), siteReleaseMinAssets)
		return 1
	}
	sumfiles := []string{"checksums.txt"}
	for _, a := range rel.Assets {
		if a.Name == "checksums-webgpu.txt" {
			sumfiles = append(sumfiles, a.Name)
			break
		}
	}
	sums := make(map[string]string)
	isSumFile := make(map[string]bool)
	for _, sf := range sumfiles {
		isSumFile[sf] = true
		data, err := runGH("release", "download", tag, "--repo", repo, "-p", sf, "-O", "-")
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		for _, ln := range strings.Split(string(data), "\n") {
			parts := strings.Fields(ln)
			if len(parts) == 2 && len(parts[0]) == 64 {
				sums[strings.TrimPrefix(parts[1], "*")] = parts[0]
			}
		}
	}
	var missing []string
	for _, a := range rel.Assets {
		if !isSumFile[a.Name] && sums[a.Name] == "" {
			missing = append(missing, a.Name)
		}
	}
	if len(missing) > 0 {
		if len(missing) > 5 {
			missing = missing[:5]
		}
		fmt.Fprintf(os.Stderr, "%s: no checksum listed for %v\n", tag, missing)
		return 1
	}
	sort.Slice(rel.Assets, func(i, j int) bool {
		return rel.Assets[i].Name < rel.Assets[j].Name
	})
	pub := rel.PublishedAt
	if len(pub) > 10 {
		pub = pub[:10]
	}
	out, err := json.MarshalIndent(siteReleaseOut{
		Tag:       rel.TagName,
		Published: pub,
		URL:       rel.URL,
		Assets:    rel.Assets,
		Checksums: sums,
	}, "", " ")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	if err := os.WriteFile(outPath, out, 0o644); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	fmt.Printf("%s: %d assets, %d checksums -> %s\n", tag, len(rel.Assets), len(sums), outPath)
	return 0
}
