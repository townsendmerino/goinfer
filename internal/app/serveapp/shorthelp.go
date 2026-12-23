package serveapp

import "github.com/townsendmerino/goinfer/internal/app/cliutil"

// shortHelp is goinfer-serve -h: the commands and flags a first run uses. --help prints every flag.
var shortHelp = cliutil.ShortHelp{
	Title: "OpenAI/Anthropic-compatible local inference server.",
	Usage: []cliutil.UsageLine{
		{Args: "--model <file.gguf|dir|hf:owner/repo:quant>", Does: "serve one model"},
		{Args: "--model <f> --web", Does: "and a browser chat UI at /"},
		{Args: "models", Does: "what to download, and what each one costs"},
		{Args: "pull <ref>", Does: "fetch a model, sha256-verified"},
		{Args: "cache", Does: "what pull has put on disk, and the path for each"},
		{Args: "fit <file.gguf|dir>", Does: "will this fit, and how — per backend, before loading"},
		{Args: "connect <agent>", Does: "point a local coding agent at this server"},
		{Args: "check", Does: "drive a running server, per-feature verdicts"},
	},
	Flags: []cliutil.FirstRunFlag{
		{Name: "model", Arg: "<path|ref>", Summary: "what to serve: a .gguf, an HF checkpoint dir, or hf:<owner>/<repo>:<quant>, fetched on first use"},
		{Name: "addr", Arg: "<host:port>", Summary: "listen address (default 127.0.0.1:8080: reachable from this machine only)"},
		{Name: "api-key", Arg: "<key>", Summary: "a shared secret every request must send; set it before listening beyond loopback"},
		{Name: "web", Arg: "", Summary: "serve a browser chat UI at /"},
		{Name: "backend", Arg: "<name>", Summary: "auto (default: a GPU that answers, else the CPU) | cpu | cuda | metal | webgpu"},
		{Name: "quant", Arg: "<q>", Summary: "weight precision: int4 (default) | int8int8 | int4mix | q4k | int8"},
		{Name: "ctx", Arg: "<n>", Summary: "context capacity in positions (0, the default, lets the backend size it)"},
		{Name: "stream-weights", Arg: "", Summary: "run a model bigger than your RAM: page weights from disk instead of holding them"},
		{Name: "weight-cache", Arg: "<GB>", Summary: "with --stream-weights, the resident budget (0, the default, is about half the free RAM)"},
		{Name: "log-requests", Arg: "", Summary: "one line on stderr per request: tokens, time to first token, total time"},
		{Name: "version", Arg: "", Summary: "the version and the backends this binary contains"},
	},
}
