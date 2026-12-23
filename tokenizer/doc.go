// Package tokenizer implements the tokenizers open-weight decoder LLMs ship.
//
// Load is the single entry point for every supported checkpoint container:
//   - a Hugging Face `tokenizer.json` file, or a checkpoint directory containing `tokenizer.json`,
//     `vocab.json` + `merges.txt`, `tekken.json`, or `tiktoken.model` + `tokenizer_config.json`;
//   - a `.gguf` file, reading the embedded tokenizer metadata from its header alone (LoadGGUF);
//   - a `.giw` prequantized bundle, reading only its trailing tokenizer section via ReadAt without touching the weights.
//
// One ordered-merge BPE core serves both main pipelines behind a mode flag:
//   - SentencePiece byte-fallback BPE (Gemma, Llama-2, Mistral, Phi-3): ASCII space → ▁, per-rune symbols, `<0xNN>`
//     byte fallback, and unigram score-rank merging when a GGUF ships scores without a merge list;
//   - Byte-level BPE (GPT-2, Llama-3, Qwen, DeepSeek): split-regex pretokenization and a byte-to-rune map so every
//     byte sequence is in-vocabulary.
//
// EncodeSegments encodes rendered chat-template segments with special-token parsing restricted to template markers so
// untrusted user text cannot forge turn boundaries. NewStream decodes generated token IDs incrementally (`Stream.Write`
// followed by `Stream.Flush`), preserving SentencePiece leading spaces and multi-token UTF-8 sequences.
//
// Golden parity against Hugging Face `tokenizers` and `llama.cpp` is exact ID equality, not a tolerance.
package tokenizer
