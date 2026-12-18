- **`goinfer-chat pull` reaches gated and private HuggingFace repos.** `--hf-token` or `--hf-token-file` (else
  `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, or the token file `huggingface-cli login` writes) supplies an access token. It
  is sent as `Authorization: Bearer` only over HTTPS to `huggingface.co` and is dropped on every redirect to another
  host or port, such as the download CDN. In Go: `pull.WithHFToken` and `pull.HFToken`.
