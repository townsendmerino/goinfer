# What goinfer's idle CPUs wait for while it reads a prompt on x86 (2026-12-03)

**Answer.** Three things, and which one leads depends on the model and the prompt length.

1. **phi3-mini waits for one goroutine** that rounds the activations to int8 before every matrix product: 52% of the pass at 512 tokens and 26% at 3,900 could go if that work were spread over 16 cores. Most of it is not work at all.
   The AVX2 kernel's setup has three instructions in the old SSE encoding (`MOVQ AX, X…` in aikit's `quantizeF32AVX2`) issued while the AVX registers are in use. They stall, and they run again for every 32 values.
   95% of the kernel's samples are on that setup: 7.8 s of a 16.5 s pass at 512 tokens, and 29.5 s of 126 s at 3,900.
2. **Long prompts wait for attention, which prefill caps at 6 workers** (`MaxAttnWorkers`, sized for a Mac's performance cores): 57% of the 0.5B's pass at 3,900 tokens, 35% of the 1.5B's, 26% of phi3-mini's. The 0.5B runs only 5, because its 14 heads split 3-3-3-3-2.
3. **Smaller, on every model:** the activation function is capped at the same 6 (1 to 9% of the pass), and rope, norms and residual adds run on one goroutine (2 to 8%).

**Filling the idle CPUs would not be enough.** With every one of those bounds taken in full, goinfer would be ahead of both peers only on the 0.5B at 512 tokens. Elsewhere it stays at 0.44 to 0.86× llama.cpp, because it also spends more CPU time on the same prompt.

Reported, no release gate. Nothing was changed. The reading rule was written before any cell at these depths.

## Setup

- AMD Ryzen 9 5900XT (16 cores, 32 threads), Linux 7.3.4, **CPU boost off** (3.3 GHz ceiling), 18:37 to 18:50 PST, exclusive timing lock. goinfer `2fe047e5d` (the code of [`ks10-x86-peers-2026-12-03`](../ks10-x86-peers-2026-12-03/README.md)), aikit v1.86.0, 32 workers, CPU.
- `TestKS0_attribution`, one process a cell, with Go's execution trace and 100 Hz CPU profile on, then the same cell with both off as the control.
- The trace gives how many goroutines run at every moment. A CPU sample taken while *n* run stands for 10 ms of CPU and 10/*n* ms of wall. `analyse.py` maps stacks to operations.
- **The bound** of an operation is its wall time less its CPU time ÷ 16: what it would save if its own work were spread evenly over 16 cores. It is an upper limit.

## Results

Seconds a pass; "ceiling" is the pass with every bound taken. The peers' first-token times are the 2026-12-03 served run's, so the last two columns compare across two instruments and are indications.

| model | prompt | pass | idle, of 16 CPUs | attention | round activations | activation function | one-goroutine steps | ceiling | ÷ llama.cpp, now → ceiling | ÷ Ollama, now → ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0.5B | 512 | 0.93 | 49% | 27% | 1% | 9% | 8% | 0.51 | 0.59 → 1.07 | 0.77 → 1.41 |
| 1.5B | 512 | 1.93 | 32% | 12% | 0% | 9% | 7% | 1.35 | 0.61 → 0.86 | 0.69 → 0.98 |
| phi3-mini | 512 | 16.5 | 64% | 6% | **52%** | 2% | 3% | 6.2 | 0.17 → 0.45 | 0.23 → 0.61 |
| 0.5B | 3,900 | 20.1 | 63% | **57%** | 0% | 3% | 2% | 7.5 | 0.25 → 0.67 | 0.28 → 0.76 |
| 1.5B | 3,900 | 26.1 | 45% | **35%** | 0% | 5% | 4% | 14.4 | 0.40 → 0.72 | 0.44 → 0.80 |
| phi3-mini | 3,900 | 126.4 | 57% | **26%** | **26%** | 1% | 3% | 55.3 | 0.19 → 0.44 | 0.26 → 0.60 |

**By the registered rule** (an operation is named if its own bound is at least 10% of the pass), with attention's three parts listed separately as the rule had them:

- 0.5B at 512: the K·Q and V products (13%). 1.5B at 512: **none**; its idle time is spread over five small items.
- phi3-mini at 512: rounding the activations (52%).
- 0.5B at 3,900: attention's softmax (26%), products (20%) and the rest of its tile (10%). 1.5B at 3,900: products (15%) and softmax (14%).
- phi3-mini at 3,900: rounding the activations (26%) and softmax (11%).

The table adds attention's parts together, because they run under one cap.

**CPU time, not idle time.** Two more items came out of the same profiles. They are not waits, but they run under the caps, so they stretch the wait:

- In a long prompt's attention, 46% (0.5B), 39% (1.5B) and 40% (phi3-mini) of the CPU time is the scalar `math.Exp` inside `attendTileFused`, one value at a time. That is a deliberate choice for bit identity, noted in aikit's `fusedattn.go`.
  aikit's `SoftmaxExpAcc64` replays the same function four at a time. Whether it fits that loop has not been tried.
- The matrix products are 78% (0.5B) to 93% (phi3-mini) of all CPU time at 512 tokens, and 45 to 80% at 3,900. What llama.cpp spends there was not measured.

## Validity

- Boost read 0 at both ends of every process. Traced and untraced medians agree within 1.3% (the rule allowed 10%), and the samples' CPU total within 2.3% of the trace's (15%). Idle time outside the listed operations is at most 1.5% (the rule's partial mark was 20%).
- The test process's own swap was 0 in 11 of 12 cells. It was not read in the untraced phi3-mini cell at 3,900, whose process ended before the reading. The traced cell beside it read 0 and has the same time.
- Clock: 3.3 GHz on the Qwens at 512; medians of 2.7 to 3.1 at 3,900 and 2.7 to 2.9 on phi3-mini.
- The stall reading rests on where the samples land and on the instructions in the binary (`66 4c 0f 6e`, the old encoding, after a `vpcmpeqd %ymm12`). The fix has not been timed. A single-step sample can land one or two instructions late, so "setup" here is everything before the loop.
- `analyse.py`'s operation map was fixed on a check at 128 tokens. One fault in it was found and corrected there, before any cell here: Q5_K and Q6_K products had been counted as fan-out.

## Files

`window.sh` ran the cells through `run1.py`; `analysis.txt` is `analyse.py`'s output, `grade.txt` is `grade.py`'s, and `quantize-lines.txt` is `line.py`'s split of the kernel. `raw.tar.gz` has the log, the per-pass times and the per-operation figures. The execution traces
(32 MB) stay on the machine.
