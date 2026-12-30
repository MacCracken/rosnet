# rosnet — Benchmarks

> 1.2.2 capture (2026-11-09), from the P(-1) sweep
> ([`docs/audit/2026-11-09-audit.md`](audit/2026-11-09-audit.md)). Harness:
> `tests/rosnet.bcyr` (stdlib `bench`, batch-timed), run exactly as CI does:
>
> ```sh
> ./scripts/bench-history.sh            # median of 3 runs, appended to bench-history.csv
> CYRIUS_DCE=1 cyrius bench tests/rosnet.bcyr   # one run
> ```
>
> Box: AMD Ryzen 7 5800H (Zen 3), x86_64 Linux, cyrius 6.7.18. Single-threaded,
> SSE2 packed f64 (2 lanes). Re-capture on a toolchain or hardware change, and
> compare rows only within one session on one host — the same binary moves a few
> percent between runs.

## The numbers — 1.2.1 → 1.2.2, same session

Both columns are the median of three runs of the same harness in one session
(`bench-history.csv`, stamps `2026-11-09T19:44:08Z` and `2026-11-09T20:12:46Z`).
Every 1.2.2 kernel returns the same bits as 1.2.1 (see *Reading them honestly*).

| Op | Shape | 1.2.1 | 1.2.2 | Speed-up | Rate (1.2.2) |
|----|-------|------:|------:|---------:|------|
| `t_axpy` | n=768 | 2.29 µs | 2.27 µs | — | scalar on purpose (below) |
| `t_scale` | n=768 | 1.71 µs | **0.19 µs** | 8.9× | |
| `t_add_into` | n=768 | 1.73 µs | **0.25 µs** | 6.8× | |
| `t_sum` | n=768 | 1.81 µs | 1.86 µs | — | order-defined, scalar |
| `t_copy` | n=768 | 1.12 µs | 1.14 µs | — | |
| `t_zero` | n=768×768 | 0.76 ms | 0.77 ms | — | |
| `linear_fwd` | 64×768×768 (GPT-2 projection, T=64) | 33.4 ms | **12.4 ms** | 2.7× | 37.7 M MAC → 3.0 G MAC/s |
| `linear_fwd` | 1×768×12564 (¼ LM-head row¹) | 9.07 ms | **4.08 ms** | 2.2× | full 50257-vocab row ≈ 16 ms |
| `linear_bwd` | 64×768×768 | 70.4 ms | **43.3 ms** | 1.6× | dx + dW = 75.5 M MAC → 1.7 G MAC/s |
| `conv2d_fwd` | 8×8×28×28 → 8, 3×3, pad 1 | 33.4 ms | **4.15 ms** | 8.0× | 3.61 M MAC → 0.87 G MAC/s |
| `conv2d_bwd` | same shape | 45.2 ms | **15.2 ms** | 3.0× | |
| `conv1d_fwd` | 4×16×1024 → 16, K=5, pad 2 | 48.5 ms | **3.64 ms** | 13.3× | 5.24 M MAC → 1.4 G MAC/s |
| `conv1d_bwd` | same shape | 66.4 ms | **18.7 ms** | 3.6× | |

¹ the full weight-tied head W (768×50257 f64 = 309 MB) exceeds the 256 MB alloc
cap, so the bench runs a ¼-vocab slice; the op is linear in N.

**Correction.** The v1.0/1.1 capture gave the conv2d shape as "36.1 M MAC →
~1.1 G MAC/s". The shape is 8·8·28·28·8·3·3 = **3.61 M** MAC, so 1.1's 32.4 ms
was ~0.11 G MAC/s — ten times slower than stated, and ten times slower than
`linear_fwd`, not "holding the linear-kernel rate". The conv1d row added in
1.2.2 showed the same ~0.1 G MAC/s and exposed it.

The v1.0 capture (cycc 6.4.2, 2026-07-04) for reference: `t_axpy` 2 µs,
`linear_fwd` 30.9 ms / 8.5 ms, `linear_bwd` 73.5 ms, `conv2d_fwd` 32.4 ms,
`conv2d_bwd` 43.3 ms. Those are a different toolchain and session; compare the
table above, not across captures.

## What changed in 1.2.2

- **`linear_fwd` and `linear_bwd`'s dW**: each `(row, k)` step is one
  `f64v_axpy(y_row, W_row, x[m,k], n4)` — the packed `y += α·x` builtin over the
  whole row — instead of a 4-wide `f64v_fmadd` per 4 elements after filling a
  4-wide broadcast buffer. Same split point (`n4`), same per-element operations.
- **`t_scale` / `t_add_into`**: `f64v_scale` / `f64v_add` over the even prefix,
  scalar for an odd last element.
- **conv**: the tap window is computed once per output position instead of
  bounds-testing every multiply-add, and base pointers are hoisted. For stride
  1 along W (every shape above), the forward pass runs along the output row:
  per tap, `tmp = x·w` (`f64v_scale`) then `acc += tmp` (`f64v_add`), in chunks
  of 128 outputs. The backward pass packs dW's products (`f64v_mul`, adds kept
  sequential) and runs dx along the row, walking kw downward so every dx element
  still receives its terms in ascending ow.
- Unchanged on purpose: `linear_bwd`'s dx (its 4-lane partial-sum shape is its
  bits; a wider call would mean more lanes), `t_sum` (sequential sum),
  `t_axpy` (see below), `t_copy` / `t_zero` (the stdlib `memcpy` / `memset` are
  byte loops — slower than the 8-byte loops here).

## Reading them honestly

- **Same bits.** Every change keeps each output's sequence of roundings. A
  15,302-line golden dump of raw f64 bit patterns (every CPU op at fixed seeds,
  incl. odd tails, rows of 128+ outputs, padding windows that miss the input,
  K = 0, no-bias paths) is byte-identical between 1.2.1 and 1.2.2, and the
  shipped 1.2.2 bundle gives the same dump under cyrius 6.6.2 (the consumers'
  pin). The suite checks each kernel against the 1.2.1 loops
  (`tests/reference.cyr`), and the fuzz harness does it for 15,000 random
  shapes per CI run.
- **x86_64 vs aarch64.** On x86_64 `f64v_axpy` / `f64v_fmadd` lower to `mulpd`
  then `addpd` (two roundings, exactly the scalar code). On aarch64 cyrius
  lowers both to a fused `FMLA` (one rounding), so `linear_fwd` and
  `linear_bwd`'s dx / dW differ from x86_64 in the last bits there — in 1.2.1
  as in 1.2.2. `t_axpy` stays scalar so it does not gain that divergence;
  `f64v_scale` / `f64v_add` / `f64v_mul` round once on both targets, so the
  BLAS-1 and conv changes are bit-identical everywhere.
- These are still **correctness-first kernels**, not tuned BLAS: SSE2 (2-lane)
  packed ops, no blocking/tiling, no AVX2, no threads. An OpenBLAS-class
  library is still an order of magnitude or more faster on this box. AVX2
  (`f64v256_*`, 4 lanes) would need a runtime CPU check and a new stdlib leaf
  in the bundle — left for a consumer that is throughput-blocked.
- The **GPU profile** (`dist/rosnet-gpu.cyr`, mabda) is benchmarked in its
  consumer (attn11's GPU suite, bit-exact/~1e-13 parity vs this CPU path as the
  oracle); it has no standalone numbers here because the profile's contract is
  parity + dispatch, and device throughput is a mabda/provider property.

## Since 1.2.2

- **1.3.0 and 1.4.0 change no CPU kernel** (`src/tensor.cyr`, `src/linear.cyr`
  and `src/conv.cyr` are byte-identical to 1.2.2). Their `bench-history.csv`
  stamps differ from each other by a few percent across *every* row — including
  `t_scale`, `t_copy` and `t_zero`, whose code did not change — which is host
  drift between sessions, not a regression. Compare rows within one stamp, or
  run an interleaved A/B against the older tree.
- 1.4.0 adds a **`conv2d_fwd stride 2`** row (the same layer downsampling,
  OH = OW = 14, 0.90 M MAC): 4.03 ms at the 1.3.0 stamp, ~0.22 G MAC/s. Strided
  convs run the hoisted scalar loops, about a quarter of the stride-1 row
  kernel's rate. A gather-based row kernel was measured and not adopted (~10%
  faster at stride 2, ~7% slower at stride 3); see the roadmap.
- **1.4.1 adds AVX2** to `linear_fwd`, linear_bwd's dW, `t_scale` and
  `t_add_into` (same bits: `vmulpd` / `vaddpd` round as `mulpd` / `addpd`).
  Measured in alternating processes, median of 5: `linear_fwd` 64×768×768
  12.27 → 11.40 ms, `linear_bwd` 43.36 → 41.94 ms, `t_scale` 205 → 123 ns,
  `t_add_into` 249 → 158 ns, and the new **training-step** row (linear fwd +
  bwd, conv fwd + bwd, SGD update) 74.76 → 72.44 ms (−3.1%).
- **Read per-op rows with care on this CPU.** 256-bit work lowers a
  power-limited laptop CPU's clock for whatever runs next: in the full harness,
  `conv2d_fwd`, which runs right after the AVX2 rows, reads ~20% slower in 1.4.1
  with unchanged code, against 3% run alone. The training-step row measures a
  real mix and is the one to trust for "did this make a workload faster".

## 1.4.3 — convolutions across channels (2026-12-30)

`conv2d_fwd` and `conv2d_bwd` gained three passes that put the channel innermost, with the same bits (CHANGELOG). cyrius
6.7.24, the same box, both versions in one program, the best of alternating rounds, 3×3 filters, pad 1:

| Pictures, channels, stride 2 | forward | backward | backward without dx |
|---|---:|---:|---:|
| 32 of 12×24, 8 → 16 | 18.0 → 4.07 ms | 33.9 → 8.80 ms | 25.7 → 3.97 ms |
| 8 of 28×28, 8 → 8 | 3.61 → 1.12 ms | 7.08 → 2.23 ms | 5.08 → 1.13 ms |
| 8 of 28×28, 1 → 8 | 608 → 214 µs | 1,000 → 800 µs | 763 → 208 µs |
| 8 of 28×28, 8 → 4 | 1.83 → 0.96 ms | 3.57 → 1.69 ms | 2.54 → 0.98 ms |
| 8 of 28×28, 8 → 2 | 914 → 843 µs | 1.80 → 1.40 ms | 1.27 → 0.88 ms |
| 4 of 14×14, 64 → 64 | 26.5 → 4.19 ms | 51.9 → 9.47 ms | 38.0 → 4.14 ms |
| 4 rows of 1,024, 16 → 16, K = 5 | 9.79 → 2.01 ms | 20.4 → 4.16 ms | 14.6 → 2.07 ms |

At stride 1 the backward pass gains 1.4 to 5 times from 4 output channels on (4 of 28×28: 8 → 8 is 2.2×, 32 → 32 4.2×). The forward pass
gains 1.2 to 2.9 times where the row is shorter than twice the output channels; elsewhere the row kernel is the
quicker one and stays.

**How the choice was fitted.** Old against new on 6,453 pairs: strides 1 to 3; kernels of 1, 3 and 5; 1, 2, 4, 5, 8, 16 and 32
channels each way; pictures of 7×7, 14×14, 28×28 and 48×64 and rows of 512; forward, backward, and backward without
dx. A pair that looked more than 6 % slower was timed again, up to four times. What is left above that is host noise
on loops that did not change, and three shapes of 3 to 5 µs (7×7, stride 3, two output channels, with dx). Fit it
again on a CPU with wider vectors.

1×1 kernels have no run of taps, so at stride 1 they stay with the row kernel. They are a matrix product per position;
nobody has asked for that yet.

## 1.4.4 — dx of `linear_bwd` by blocks (2026-12-30)

`linear_bwd` holds the four chains of up to 64 dx elements side by side and adds to all of them with one packed
multiply-add (CHANGELOG). cyrius 6.7.24, the same box, load 4, both versions alternating, median of 5: 64×768×768 44.5 →
29.2 ms, 16×768×768 10.6 → 7.9 ms, the training step 70.5 → 57.8 ms.

**The dx part alone,** old against new in one program, best of alternating rounds; 100 is the old speed:

| Rows, by outputs, 512 inputs | 4 | 10 | 16 | 32 | 64 | 131 | 512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 95 | 94 | 86 | 90 | 94 | 97 | 97 |
| 8 | 92 | 101 | 104 | 117 | 117 | 123 | 170 |
| 16 | 99 | 116 | 117 | 136 | 136 | 148 | 161 |
| 32 | 103 | 181 | 126 | 147 | 163 | 168 | 181 |

**Block sizes.** Eight choices between 80 and 160 KB of stack ran the dx part at 64×768×768 between 1.55 and 1.9 times as fast as
the old loop; blocks of 128 inputs with only 16 rows were the slowest. 64 inputs, 32 outputs and 32 rows take 80 KB
and were among the best at every shape tried. The table and these came from a busy host (181 at 32 rows by 10 outputs is
an outlier): trust the direction, not the last digit.
