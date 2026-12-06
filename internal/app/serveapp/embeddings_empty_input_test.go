package serveapp

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// TestHandleEmbeddings_emptyInputIs400: an input that tokenizes to nothing on a decoder-backed embedder is the client's
// error. The embedder's embedders.ErrEmptyInput must reach the reply as 400, not as a 500 from the encode-failure path.
func TestHandleEmbeddings_emptyInputIs400(t *testing.T) {
	e := tinyDecoderEmbedder(t)
	s := &server{embedService: embedService{embed: e, embedID: "tiny", embedDim: e.HiddenDim()}}
	for _, body := range []string{`{"model":"tiny","input":""}`, `{"model":"tiny","input":["hello",""]}`} {
		req := httptest.NewRequest(http.MethodPost, "/v1/embeddings", strings.NewReader(body))
		rec := httptest.NewRecorder()
		s.handleEmbeddings(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Errorf("%s: status %d (%s); want 400", body, rec.Code, strings.TrimSpace(rec.Body.String()))
		}
	}
}
