package pull

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"testing"
)

// TestDownload_escapesFileNameInURL: a listed name holding '#', '?' or '%' is requested by that name, by Download and by
// fetchSmall, not as a shorter path, a query or a decoded name.
func TestDownload_escapesFileNameInURL(t *testing.T) {
	body := []byte("hello")
	sum := sha256.Sum256(body)
	var gotPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		_, _ = w.Write(body)
	}))
	defer srv.Close()
	hfCDN = srv.URL
	defer func() { hfCDN = "https://huggingface.co" }()
	for _, name := range []string{"a#b.gguf", "a?b.gguf", "a%20b.gguf", "sub dir/a b.json"} {
		want := "/o/r/resolve/main/" + name
		// '?' cannot be in a Windows file name, so there Download cannot write the file; fetchSmall writes none.
		if runtime.GOOS != "windows" || !strings.ContainsRune(name, '?') {
			f := File{Path: name, Size: int64(len(body)), SHA256: hex.EncodeToString(sum[:])}
			if _, err := Download(context.Background(), "o/r", f, t.TempDir(), nil); err != nil {
				t.Errorf("Download %q: %v", name, err)
			}
			if gotPath != want {
				t.Errorf("Download %q: server saw path %q, want %q", name, gotPath, want)
			}
		}
		if _, err := fetchSmall(context.Background(), "o/r", name, 1<<10); err != nil {
			t.Errorf("fetchSmall %q: %v", name, err)
		}
		if gotPath != want {
			t.Errorf("fetchSmall %q: server saw path %q, want %q", name, gotPath, want)
		}
	}
}
