# goinfer chat — "an entire LLM in one file" demo (1.5B tier)
#
# Render from the repo root (after warming macOS exec check + page cache once):
#   ./demo/chat/dist/goinfer-chat-1.5b-darwin-arm64 --version > /dev/null
#   cat ./demo/chat/dist/goinfer-chat-1.5b-darwin-arm64 > /dev/null
#   vhs demo/demo.tape    ->  docs/assets/demo.gif + .mp4
#   (needs `vhs` on PATH + `ttyd` + `ffmpeg`)
# --temp 0 keeps every render byte-for-byte identical.

Output docs/assets/demo.gif
Output docs/assets/demo.mp4   # mp4 for Twitter/Bluesky (autoplays, sharper, no GIF size limit)

Set Shell "bash"
Set FontSize 22
Set Width 1100
Set Height 760
Set Padding 20
Set TypingSpeed 35ms

# --- invisible setup: enter dist/ with a clean prompt ---
Hide
Type "cd demo/chat/dist && clear" Enter
Sleep 1s
Show

# --- the hook: an entire 1.5B LLM boots from one static binary ---
Type "./goinfer-chat-1.5b-darwin-arm64 --temp 0" Sleep 600ms Enter
Sleep 4s          # Metal startup self-test + embedded model map -> you> prompt

# --- steer it live (the system-prompt control) ---
Type "/system Reply with a single Go code block. No prose." Sleep 400ms Enter
Sleep 1s

# --- a real prompt: a clean generic, streamed live (the 1.5B writes idiomatic Go) ---
Type "Write a generic Dedup[T comparable](xs []T) []T that removes duplicates, preserving first-seen order." Sleep 500ms Enter
Sleep 6s          # Metal streams 185 tokens in ~2.6s + [tok, TTFT, tok/s decode] lands

# --- the party trick: a model that *cannot* emit invalid JSON (constrained decoding) ---
Type "/reset" Sleep 300ms Enter
Sleep 500ms
Type "/json" Sleep 300ms Enter
Sleep 500ms
Type "Extract repo, version, language and license as JSON from: ken v0.4.0 — an MIT-licensed Go code-search tool." Sleep 500ms Enter
Sleep 4.5s

# --- clean exit ---
Type "/quit" Sleep 400ms Enter
Sleep 1.5s
