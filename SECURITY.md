# Security Policy

## Reporting a vulnerability

Please **do not** open a public GitHub issue for security
vulnerabilities. Instead, use GitHub's private vulnerability reporting:
the **Security** tab → **Report a vulnerability** on
[townsendmerino/goinfer](https://github.com/townsendmerino/goinfer/security/advisories/new).

This is a small project maintained on a best-effort basis; expect an
acknowledgment within a few days. Please include a description, the
affected release tag or commit, and a minimal reproduction if you have
one. Coordinated disclosure is appreciated — give us a chance to ship a
fix before going public.

## Supported versions

goinfer is pre-1.0. Security fixes target the **latest release** and
`main`.

## Security model — what operators should know

goinfer runs open-weight language, vision, audio and embedding models
locally in pure Go (`CGO_ENABLED=0` on the CPU, CUDA and Metal builds;
the optional WebGPU build links `wgpu-native` via cgo). It makes no
telemetry, analytics or update-check calls.

- **Outbound network.** The runtime reaches the network only when
  explicitly asked to fetch a checkpoint from HuggingFace (`pull`, an
  `hf:` or `demo:` model reference, or the web UI's pull action).
  Downloaded files are verified against the SHA-256 HuggingFace
  declares, and a `--hf-token` / `--hf-token-file` bearer token is sent
  only to `https://huggingface.co`, never to download CDN redirects.
  Multimodal HTTP routes (`image_url`, `video`, `input_audio`) accept
  inline `data:` / base64 payloads only and refuse remote URLs (`400`)
  as an SSRF guard.
- **HTTP server bind and authentication (`goinfer-serve`).** `--addr`
  defaults to loopback (`127.0.0.1:8080`) without an API key and checks
  the `Host` header against loopback names (`421` otherwise) to block
  browser DNS-rebinding reads. Any local process or browser tab on the
  same machine can still send requests to an unauthenticated loopback
  port; pass `--api-key` (or `GOINFER_API_KEY`) to require
  authentication locally. Binding a non-loopback address refuses to
  start without `--api-key`.
- **Control and admin routes.** Generation cancel/halt lives on a
  separate per-user Unix domain socket (`0600`) by default. Runtime
  model load/unload (`POST /admin/models/{load,unload}`, which opens
  caller-named paths) is disabled unless `--allow-admin` is passed.
- **Untrusted checkpoints and prompts.** GGUF, safetensors, `.giw` and
  `.giw-kv` readers enforce metadata, header-CRC and allocation ceilings
  before allocating tensor buffers, and image decoders check dimensions
  from headers before decoding pixels. Both the native Go chat renderers
  and the built-in Jinja engine emit segment-tainted spans
  (`Tokenizer.EncodeSegments`) so untrusted user or tool text cannot
  forge special control tokens.

## Scope

In scope: anything that lets an untrusted prompt, HTTP request,
chat-template input or malformed checkpoint/image/audio file escape
memory safety, forge control tokens across a chat turn boundary, bypass
`--api-key` / `Host` / `--allow-admin` / SSRF guards, leak a HuggingFace
token off-origin, or exhaust memory past the documented admission and
allocation bounds.

Out of scope: the text content a model generates for an authorized
caller; resource exhaustion from authorized callers loading models or
contexts within the configured limits; and unauthenticated access from
the same OS user when `goinfer-serve` was started without `--api-key` on
loopback.
