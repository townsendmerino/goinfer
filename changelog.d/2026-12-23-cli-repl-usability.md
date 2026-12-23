- **CLI, REPL, `pull`/`fit`/`cache`, and short-name `--model` usability.** `--model` (including `--image`/`--audio`) and
  `infer.Open` now accept curated registry short names from `models` (resolving an existing local path on disk first,
  then the cache or `pull`), suggest `hf:<spec>` on missing `owner/repo:quant` arguments, throttle non-TTY download
  progress to newline lines, and attach ambient `HF_TOKEN` credentials in `goinfer-chat`. One-shot `-p` and piped stdin
  runs omit the interactive REPL's coding system prompt unless `--system` is given, piped stdin reads to EOF as a single
  prompt (combining with `-p` when both are given), and the REPL passes `//` comments and file paths through as prompts,
  supports ```` ``` ```` / `"""` fences and trailing `\` continuations, adds `/clear`, `/undo`, `/top-k`, `/top-p` and
  `/thinking`, and rolls back cancelled or errored user turns. `goinfer-chat` prints short help on errors and writes
  `-h`/`--help`/`help` to stdout; `pull`, `fit`, `cache`, `decide`, `decisions-calibrate` and `check` accept flags in
  any order and exit 0 on `-h`; `fit` accepts `--kv` and fails fast on missing paths; `cache rm` removes cached models
  and sidecars while `cache` counts safetensors directory sidecars; `staleNotice` warns on >1 GiB of old sidecars
  outside the pull cache too; and `--stream-weights` builds and pages `.giw` sidecars for safetensors directories.
