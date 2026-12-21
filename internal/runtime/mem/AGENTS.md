# internal/runtime/mem — working rules

- Day loop: `go test ./internal/runtime/mem/...` (seconds), and `go test ./decoder -run TestDecisionCensus` (~16 s) for any change to a decision. Never load a model or touch a device here.
- Import nothing from goinfer. Read the OS or a device only in `internal/runtime/mem/probe`; everything here takes its readings as a `Machine`.
- A decision change that moves the census is a red run first: the PR states which groups moved and why, and only then rewrites the golden with `-census.update`. The golden is one text file per host class (`testdata/census/<arch>[-metal].txt.gz`, a group a line, sorted): `-census.update` writes only this host's, and a red CI census job on darwin or linux/arm64 uploads its class's regenerated file as an artifact.
- A guard threshold changes only with the maintainer's word (the root `AGENTS.md`). The Policy's approval stamp (I7) is not built yet; only the maintainer writes one.
- A new invariant goes in `doc.go` with its test name.
