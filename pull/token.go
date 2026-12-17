package pull

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
)

// hubHost is the one host a HuggingFace token is sent to.
const hubHost = "huggingface.co"

type tokenKey struct{}

// WithHFToken returns ctx carrying a HuggingFace access token for gated and private repos. Every request pull makes
// under ctx sends it as `Authorization: Bearer` only to https://huggingface.co; a redirect anywhere else (the
// download CDN) goes without it. "" carries none.
func WithHFToken(ctx context.Context, token string) context.Context {
	return context.WithValue(ctx, tokenKey{}, strings.TrimSpace(token))
}

func hfToken(ctx context.Context) string {
	t, _ := ctx.Value(tokenKey{}).(string)
	return t
}

// sendsToken reports whether a request to u may carry the token: HTTPS to huggingface.co on the default port.
func sendsToken(u *url.URL) bool {
	return strings.EqualFold(u.Scheme, "https") && strings.EqualFold(u.Host, hubHost)
}

// setAuth sets or removes req's Authorization header for the token in req's context.
func setAuth(req *http.Request) {
	if tok := hfToken(req.Context()); tok != "" && sendsToken(req.URL) {
		req.Header.Set("Authorization", "Bearer "+tok)
		return
	}
	req.Header.Del("Authorization")
}

// HFToken is the HuggingFace token a command line chose: flagToken, else the file flagFile names, else HF_TOKEN,
// HUGGING_FACE_HUB_TOKEN, and the token file huggingface-cli login writes ($HF_TOKEN_PATH, $HF_HOME/token, or
// ~/.cache/huggingface/token). "" with a nil error is none, and pulls stay anonymous. A flagFile that cannot be read
// is an error; a missing default token file is not.
func HFToken(flagToken, flagFile string) (string, error) {
	if t := strings.TrimSpace(flagToken); t != "" {
		return t, nil
	}
	if flagFile != "" {
		b, err := os.ReadFile(flagFile)
		if err != nil {
			return "", fmt.Errorf("--hf-token-file: %w", err)
		}
		return strings.TrimSpace(string(b)), nil
	}
	for _, v := range []string{"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"} {
		if t := strings.TrimSpace(os.Getenv(v)); t != "" {
			return t, nil
		}
	}
	path := os.Getenv("HF_TOKEN_PATH")
	if path == "" {
		home := os.Getenv("HF_HOME")
		if home == "" {
			h, err := os.UserHomeDir()
			if err != nil {
				return "", nil
			}
			home = filepath.Join(h, ".cache", "huggingface")
		}
		path = filepath.Join(home, "token")
	}
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return "", nil
	}
	if err != nil {
		return "", fmt.Errorf("HuggingFace token file %s: %w", path, err)
	}
	return strings.TrimSpace(string(b)), nil
}
