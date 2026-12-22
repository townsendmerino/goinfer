# CUDA cells, v0.27.0 against main ca1c1e522


### 1.5B-default

| cell | arm | first token ms | decode tok/s | load1 at start | available MB | decode path |
|---|---|---|---|---|---|---|
| 1 | v0.27.0 | 90.4 | 263 | 3.08 | 59162 | cuda-resident (int4) |
| 2 | main | 87.7 | 227.9 | 2.34 | 59277 | cuda-resident (q4k) |
| 3 | main | 87.6 | 228.1 | 2.16 | 59274 | cuda-resident (q4k) |
| 4 | v0.27.0 | 89.5 | 265.8 | 1.68 | 59275 | cuda-resident (int4) |
| 5 | v0.27.0 | 89.5 | 266 | 1.33 | 59266 | cuda-resident (int4) |
| 6 | main | 87.3 | 228.1 | 1.16 | 59296 | cuda-resident (q4k) |
| 7 | main | 87.3 | 228.1 | 0.97 | 59264 | cuda-resident (q4k) |
| 8 | v0.27.0 | 89.7 | 265.8 | 0.97 | 59260 | cuda-resident (int4) |

### 1.5B-int4

| cell | arm | first token ms | decode tok/s | load1 at start | available MB | decode path |
|---|---|---|---|---|---|---|
| 1 | v0.27.0 | 89.6 | 265.8 | 0.69 | 59273 | cuda-resident (int4) |
| 2 | main | 90 | 265.8 | 0.61 | 59294 | cuda-resident (int4) |
| 3 | main | 89.5 | 265.9 | 0.57 | 59281 | cuda-resident (int4) |
| 4 | v0.27.0 | 88.9 | 265.9 | 0.73 | 59273 | cuda-resident (int4) |
| 5 | v0.27.0 | 89.1 | 265.8 | 0.74 | 59292 | cuda-resident (int4) |
| 6 | main | 89.6 | 266 | 0.64 | 59296 | cuda-resident (int4) |
| 7 | main | 89.8 | 265.7 | 0.79 | 59261 | cuda-resident (int4) |
| 8 | v0.27.0 | 89.3 | 265.9 | 0.83 | 59286 | cuda-resident (int4) |

### M26-int4

| cell | arm | first token ms | decode tok/s | load1 at start | available MB | decode path |
|---|---|---|---|---|---|---|
| 1 | v0.27.0 | 4627.7 | 48 | 2.02 | 59275 | cuda-resident (int4) |
| 2 | main | 1768.7 | 47.9 | 1.81 | 59341 | cuda-resident (int4) |
| 3 | main | 1769.7 | 47.9 | 2.11 | 59325 | cuda-resident (int4) |
| 4 | v0.27.0 | 4626.4 | 47.9 | 1.38 | 59342 | cuda-resident (int4) |
| 5 | v0.27.0 | 4620.7 | 48 | 3.25 | 59332 | cuda-resident (int4) |
| 6 | main | 1773.2 | 47.7 | 1.99 | 59345 | cuda-resident (int4) |
| 7 | main | 1773.1 | 47.8 | 1.78 | 59332 | cuda-resident (int4) |
| 8 | v0.27.0 | 4624.3 | 47.8 | 1.43 | 59350 | cuda-resident (int4) |

### Ratios, above 1 = main faster

| cell | metric | median | pairs | reading |
|---|---|---|---|---|
| 1.5B-default | first token at 512 | 1.026 | 1.031 1.022 1.025 1.027 | no regression seen |
| 1.5B-default | greedy decode at 128 | 0.858 | 0.867 0.858 0.858 0.858 | SLOWER |
| 1.5B-int4 | first token at 512 | 0.994 | 0.996 0.993 0.994 0.994 | no regression seen |
| 1.5B-int4 | greedy decode at 128 | 1.000 | 1.000 1.000 1.001 0.999 | no regression seen |
| M26-int4 | first token at 512 | 2.611 | 2.616 2.614 2.606 2.608 | no regression seen |
| M26-int4 | greedy decode at 128 | 0.999 | 0.998 1.000 0.994 1.000 | no regression seen |

### Void cells and refused starts

none
