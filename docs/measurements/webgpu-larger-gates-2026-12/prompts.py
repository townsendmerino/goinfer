#!/usr/bin/env python3
"""Write the two gates' prompts, one JSON object a line, from this repository's own files at one commit.

  prompts.py <commit> <out directory>

Each prompt takes its text from a file no other prompt uses, half of them Markdown documents and half Go source. The order is a hash of
the path, so nothing about a file's content chooses it. The test cuts the text to exactly `rows` tokens, chat frame included.
"""
import hashlib, json, os, subprocess, sys

COMMIT, OUT = sys.argv[1], sys.argv[2]
SEED = "webgpu-larger-gates-2026-12"
# gate: [(cell, prompts, fewest rows, most rows, fewest bytes of text)]
GATES = {
    "split": [("full", 72, 4900, 5600, 32000), ("floor", 72, 2100, 2700, 16000)],
    "rows": [("deep", 60, 3000, 3900, 23000), ("long", 70, 960, 1100, 7000), ("short", 70, 360, 440, 3000)],
}
ASK = {
    ".md": ["Summarize this document in one paragraph.", "What question does this document answer, and what is the answer?",
            "List the three most important facts in this document.", "What would a reader do differently after reading this document?",
            "Explain this document to someone new to the project.", "Which claims in this document rest on a measurement?"],
    ".go": ["Explain what this Go file does.", "List the main types and functions in this Go file and what each is for.",
            "Point out one possible bug or edge case in this Go code and explain it.", "Write a short doc comment for this Go file's main function.",
            "What inputs would make this Go code return an error?", "How would you test this Go code? Name three cases."],
}

def git(*a): return subprocess.run(["git", *a], capture_output=True, check=True).stdout

def h(s): return hashlib.sha256((SEED + s).encode()).hexdigest()

files = {".md": [], ".go": []}
for line in git("ls-tree", "-r", "-l", "--full-tree", COMMIT).decode().splitlines():
    meta, path = line.split("\t", 1)
    ext = os.path.splitext(path)[1]
    if ext in files and meta.split()[1] == "blob" and "testdata/" not in path and SEED not in path:
        files[ext].append((h(path), path, int(meta.split()[3])))
for v in files.values(): v.sort()

used = set()
def take(ext, need):
    for _, path, size in files[ext]:
        if path in used or size < need: continue
        text = git("show", f"{COMMIT}:{path}").decode("utf-8", "replace")
        if "Code generated" in text[:400] or len(text) < need: continue
        used.add(path)
        return path, text
    raise SystemExit(f"no {ext} file of {need} bytes left")

os.makedirs(OUT, exist_ok=True)
for gate, cells in GATES.items(): # the longest cells pick first: they have the fewest files to pick from
    out = []
    for cell, n, lo, hi, need in cells:
        for i in range(n):
            ext = (".md", ".go")[i % 2]
            path, text = take(ext, need)
            k = int(h(f"{gate}|{cell}|{i}"), 16)
            out.append({"id": f"{cell}|{path}", "cell": cell, "rows": lo + k % (hi - lo + 1), "ask": ASK[ext][k // 1000 % len(ASK[ext])],
                        "text": text[:need * 2]})
    out.sort(key=lambda p: ([c[0] for c in cells[::-1]].index(p["cell"]), h(p["id"])))
    with open(os.path.join(OUT, gate + ".jsonl"), "w") as f:
        for p in out: f.write(json.dumps(p) + "\n")
    print(gate, len(out), "prompts")
