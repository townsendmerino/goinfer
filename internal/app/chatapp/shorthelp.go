package chatapp

import "github.com/townsendmerino/goinfer/internal/app/cliutil"

// shortHelp is goinfer-chat -h: the commands and flags a first run uses. --help prints every flag.
var shortHelp = cliutil.ShortHelp{
	Title: "chat with a local model. One binary, no daemon, no Python.",
	Usage: []cliutil.UsageLine{
		{Args: "models", Does: "what to download, and what each one costs"},
		{Args: "pull <name>", Does: "fetch one, sha256-verified"},
		{Args: "fit <file.gguf|dir>", Does: "will it fit this machine, and how, before you load it"},
		{Args: "--model <file.gguf|dir>", Does: "chat with it"},
		{Args: `--model <f> -p "prompt"`, Does: "one answer on stdout, then exit"},
	},
	Flags: []cliutil.FirstRunFlag{
		{Name: "model", Arg: "<path|ref>", Summary: "a .gguf, an HF checkpoint dir, or hf:<owner>/<repo>:<quant> or demo:<tier>, fetched on first use; omit it in a binary with a model included"},
		{Name: "p", Arg: `"prompt"`, Summary: "answer this one prompt on stdout and exit"},
		{Name: "temp", Arg: "<t>", Summary: "sampling temperature; 0 is greedy, for reproducible output (default 0.7)"},
		{Name: "max", Arg: "<n>", Summary: "most tokens per reply (default 512)"},
		{Name: "backend", Arg: "<name>", Summary: "auto (default: a GPU that answers, else the CPU) | cpu | cuda | metal | webgpu"},
		{Name: "quant", Arg: "<q>", Summary: "weight precision: int4 (default) | int8int8 | int4mix | q4k | int8"},
		{Name: "ctx", Arg: "<n>", Summary: "context capacity in positions (0, the default, lets the backend size it)"},
		{Name: "stream-weights", Arg: "", Summary: "run a model bigger than your RAM: page weights from disk instead of holding them"},
		{Name: "weight-cache", Arg: "<GB>", Summary: "with --stream-weights, the resident budget (0, the default, is about half the free RAM)"},
		{Name: "version", Arg: "", Summary: "the version and the backends this binary contains"},
	},
}
