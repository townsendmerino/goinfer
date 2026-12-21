# CUDA direct `.gguf` (`q4k`) host RSS after the resident upload (2026-12-20)

Parent: [`../gap-cuda-gguf-vs-giw-2026-12-18/README.md`](../gap-cuda-gguf-vs-giw-2026-12-18/README.md), which found a direct
`q4k` load's host RSS about 615 MiB above the `.giw` sidecar's and left where it sat unmeasured. Ordinary engineering (a
memory fix with bit-identical output), so no registration; this page is the record of where the memory sat and what the
change removed.

## Setup

- **Machine.** NVIDIA GeForce RTX 2070 SUPER, 8 GB, driver 620.70.06; AMD Ryzen 9 5900XT (16 cores), 62 GiB RAM; Linux
  7.3.4 x86_64. Models on local NVMe, already in the page cache.
- **Binaries.** `backend/cuda/cmd/serve`, `CGO_ENABLED=0 -tags cuda`. A (before): `origin/main` at `34f554bec6ed`, sha256
  `80a32c1f29654e30aa846e276c0ae2ac068b54509f648c5e3e3cdf836454a1c8`. B (after): this change merged with `origin/main`, at
  `ee840726b78f`, with
  `internal/runtime/paging/ggufpages.go:DropGGUFTensorPages` called on the load's mapping at the end of
  `decoder/residency.go:Model.withResidency`, sha256
  `573e8052099ee6c8fb39096042485212a9df5fa617588976c7a4049a3ac1f3fa`.
- **Models.** Qwen2.5-Coder-1.5B-Instruct `Q4_K_M` (`qwen2.5-coder-1.5b-instruct-q4_k_m.gguf`, 1,117,320,768 bytes) and
  Qwen2.5-7B-Instruct `Q4_K_M` (`qwen2.5-7b-instruct-q4_k_m.gguf`, 4,683,074,240 bytes).
- **Per cell** ([`run.sh`](run.sh)): a fresh `-backend cuda -ctx 4096 -direct-load -quant q4k` server; 2 s after
  `/v1/models` answers, `VmRSS`, `RssAnon`, `RssFile` (`/proc/<pid>/status`) and the model file's mapped `Rss`
  (`/proc/<pid>/smaps`); then one greedy 32-token chat request, and the same readings again with `VmHWM` and the process's
  `nvidia-smi` MiB. Order A B B A per model, under the box's exclusive timing lock, load average 3.33–5.66 at cell starts (under the box's
  void bar of 8.0; RSS is not a timing reading).

Raw cells: [`rss.tsv`](rss.tsv).

## Results

Means of the two cells per arm (the two agree within 1.5%).

| Model | Arm | `VmRSS` after load | GGUF mapping resident | `RssAnon` | `VmRSS` after a request | `VmHWM` | VRAM |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.5B | A (before) | 1,887 MiB | 940 MiB | 741 MiB | 1,906 MiB | 1,921 MiB | 1,620 MiB |
| 1.5B | B (after) | 949 MiB | 6.9 MiB | 736 MiB | 968 MiB | 1,917 MiB | 1,620 MiB |
| 7B | A (before) | 6,462 MiB | 4,173 MiB | 2,084 MiB | 6,483 MiB | 6,499 MiB | 5,318 MiB |
| 7B | B (after) | 2,295 MiB | 6.9 MiB | 2,082 MiB | 2,317 MiB | 6,499 MiB | 5,318 MiB |

- Every reply is byte-identical between the arms (`reply_sha`), and `resident_bytes` and VRAM are unchanged.
- The mapping stays out of the resident set after a request: the resident decode never reads it.
- `VmHWM`, the load's peak, is unchanged: the pages are faulted in while the weights are built and uploaded, and dropped only
  afterwards.

## Where the rest sits

A heap profile of the 1.5B load on the same box (a throwaway test, not committed) put the remaining anonymous memory in the
weight build's host copies, which the CPU fallback reads and the GPU path does not:
`internal/runtime/wbuild/quantize.go:Hooks.StreamQuantizedEmbed` (447 MiB, two 151,936 × 1,536 tables at one byte a weight:
the int8 token embedding, which the resident's per-token lookup reads on the host, and the int8 output head the file stores
as `Q6_K`) and `Hooks.streamQuantizedRow4` under
`internal/runtime/wbuild/gguf.go` (184 MiB, the size of the 14 `Q6_K` `ffn_down` tensors at one byte a weight: the dense FFN's int8 copies of tensors the file stores as `Q6_K`, which CUDA
uploads as the file's own blocks through `decoder/kquant_native.go:KQuantReader`). Unlike the mapping, these are heap
copies with no file to fault them back from, so freeing them would cost the CPU fallback a rebuild; not changed here.

## Tests

- `decoder/gguf_pages_testhook_test.go:TestDropGGUFTensorPages` (tier 0, CPU): `DropGGUFTensorPages` takes a mapped fixture's quantized
  tensors out of the resident set and every tensor reads back the same bytes.
- `backend/cuda/q4k_fused_resident_test.go:TestGGUFPagesDroppedAfterResidentUpload` (CUDA device test, through
  `decoder.Load`): on the synthetic two-layer Q4_K llama and on the 1.5B, the mapping's resident KiB after the build fall
  under a quarter of a kept load's (1.5B: 962,772 KiB kept, 7,056 KiB dropped), and the resident's logits over 16–24
  positions and a CPU forward that re-reads the dropped pages are bit-identical to the kept load's.
