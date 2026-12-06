package pull

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// TestSelectFile_pinVerifiesWhenListingDeclaresNoDigest: a pinned ref whose listing declares no sha256 takes the pin as
// the file's digest, so Download refuses bytes that do not match it and keeps bytes that do.
func TestSelectFile_pinVerifiesWhenListingDeclaresNoDigest(t *testing.T) {
	good := []byte("model")
	sum := sha256.Sum256(good)
	pin := hex.EncodeToString(sum[:])
	ref := Ref{Repo: "o/r", File: "m.gguf", Pin: pin}
	f, _, err := selectFile([]File{{Path: "m.gguf", Size: int64(len(good))}}, ref)
	if err != nil {
		t.Fatal(err)
	}
	if f.SHA256 != pin {
		t.Fatalf("selected file's digest = %q, want the pin", f.SHA256)
	}
	serve := []byte("evil!")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { _, _ = w.Write(serve) }))
	defer srv.Close()
	hfCDN = srv.URL
	defer func() { hfCDN = "https://huggingface.co" }()
	if _, err := Download(context.Background(), "o/r", f, t.TempDir(), nil); err == nil || !strings.Contains(err.Error(), "checksum mismatch") {
		t.Errorf("Download of bytes that do not match the pin: err = %v, want a checksum mismatch", err)
	}
	serve = good
	if _, err := Download(context.Background(), "o/r", f, t.TempDir(), nil); err != nil {
		t.Errorf("Download of the pinned bytes: %v", err)
	}
}
