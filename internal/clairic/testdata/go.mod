// This go.mod only keeps internal/clairic/testdata/ out of the root module's zip, which is what `go get` downloads. It declares no
// module anyone requires; tests and tools in a checkout use these files as before. internal/guard/modzip holds the list.
module github.com/townsendmerino/goinfer/internal/clairic/testdata

go 1.27.0
