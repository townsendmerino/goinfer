package main

import (
	"os"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/infer"
)

// TestChatExample_realCheckpoint runs the example's two calls on a small chat-tuned checkpoint (skipped without one): a
// templated reply that ends by itself, and a struct with something in it.
func TestChatExample_realCheckpoint(t *testing.T) {
	const fixture = "../../../testdata/qwen2-gguf/qwen2.5-0.5b-instruct-q8_0.gguf"
	if testing.Short() {
		t.Skip("loads a real checkpoint")
	}
	if _, err := os.Stat(fixture); err != nil {
		t.Skipf("no fixture at %s", fixture)
	}
	m, err := infer.Open(t.Context(), fixture, infer.WithBackend("cpu"))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	r, err := m.Chat(t.Context(), "", infer.User("Say hello in five words"), infer.Options{MaxTokens: 100})
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(r.Text) == "" || r.Truncated {
		t.Errorf("reply %+v, want a short answer that ends by itself", r)
	}
	list, err := infer.GenerateStruct[Algorithms](t.Context(), m, "",
		infer.User("List quicksort and bubble sort as JSON: items, each with name and cost."), infer.Options{MaxTokens: 200})
	if err != nil {
		t.Fatal(err)
	}
	if len(list.Items) == 0 || list.Items[0].Name == "" {
		t.Errorf("got %+v, want at least one named item", list)
	}
	t.Logf("%q; %+v", r.Text, list)
}
