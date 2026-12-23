# rosnet — Roadmap

> Open work only, in the order to do it. What shipped is in
> [`CHANGELOG.md`](../../CHANGELOG.md); the current version, source map, tests
> and toolchain are in [`state.md`](state.md).

The API is frozen and audited, and eight repos use it directly (akshara,
anukūlana, attn11, prajna, rupantara, tarka, tentib, vansh). What limits them is
speed: a strided convolution runs about 0.22 G multiply-adds a second, the
matrix product about 3 G.

To check a change, run `cyrius test tests`, the fuzz harness and the aarch64
legs as `.github/workflows/ci.yml` runs them, `cyrius distlib --all --check`,
and `./scripts/bench-history.sh` before and after in one session.

Numbers marked *2026-12-22* come from scratch prototypes on one Ryzen 7 5800H:
*quiet* ones at a load of 1 to 3, *busy* ones at 11 to 19. Trust the ratios more
than the times. "Same bits" there means 0 differing words on finite random inputs
on x86_64, unless the item says more.

## Rules for every 1.x release

- **The public surface is frozen** ([`docs/api.md`](../api.md)). A 1.x minor
  only adds; nothing listed there changes signature or meaning.
- **Optimizations keep the bits** ([ADR 0002](../adr/0002-kernel-optimizations-preserve-bits.md)):
  every output keeps its sequence of roundings, proven by the raw-bit golden
  dump and the oracles in `tests/reference.cyr`. Such work can ride any patch.
  The dump program is not in the repo: the
  [2026-11-09 audit](../audit/2026-11-09-audit.md) (*Method*) lists what it
  covers. Write it again, then compare the old bundle with the new one.
- **Which kind of change is it?** Work that is vectorized, blocked or split
  *across* outputs keeps the bits, because each output still adds its own terms
  in order. Splitting *one output's sum* moves them.
- **A change that moves bits is a numerical release**: its own minor, a
  CHANGELOG entry saying which outputs move and by how much, and a heads-up to
  the consumers whose suites compare bit patterns (attn11's bit-exact GPU
  class, byte-reproducible training).
- **A new stdlib leaf in a bundle's sidecar is consumer-facing**: say so in the
  CHANGELOG and check the eight consumers' manifests first.

## Start here

### 1. Strided convolution: vectorize across channels, same bits

**Today.** `conv2d_fwd` and `conv2d_bwd` run scalar loops whenever SW > 1. The
`conv2d_fwd stride 2` bench row is 4.03 ms (3.1 on a quiet machine), about a
quarter of the stride-1 rate. attn11's `--vision` and `--hearing` models call both
at stride 2 on every training step. vansh wrote its own convolution instead: its
second layer costs 29.6 ms a training step in rosnet and 5.2 ms there
(`vansh/docs/benchmarks.md`).

**Approach.** Keep the signatures and the NCHW arrays. Inside, make the channel
the innermost index.

- *Forward:* copy the filters once per call to (ci, kh, kw, co) order. For each
  output position, start an accumulator of Cout doubles at the bias and add
  x · (one filter row) to it, tap by tap in today's (ci, kh, kw) order.
- *Backward, dW:* the same row step across output channels, into a transposed
  copy that starts from the caller's dW and is written back at the end. db stays
  the running sum it is today.
- *Backward, dx:* across input channels. Hold one picture's dx channels-last,
  visit (co, oh, ow) in today's order, and write it back at the end.

Every value still adds its terms in the same order, so no bit moves.

Measured 2026-12-22, quiet (3×3 filters, pad 1, stride 2, filter copy included),
with 0 words different from rosnet in y, dx, dW and db over 14 shapes (several
kernels and paddings, strides 1 to 3, 1 to 64 channels):

| Pictures, channels | forward, today → new | backward, today → new |
|---|---:|---:|
| 32 of 12×24, 8 → 16 | 9.3 → 1.9 ms | 17.8 → 4.5 ms |
| 1 of 12×24, 8 → 16 | 285 → 62 µs | 541 → 151 µs |
| 8 of 28×28, 8 → 8 (the bench row) | 3.24 → 0.94 ms | 6.21 → 1.96 ms |
| 8 of 28×28, 1 → 8 | 555 → 194 µs | 905 → 610 µs |
| 8 of 28×28, 8 → 4 | 1.64 → 0.69 ms | 3.29 → 1.34 ms |
| 8 of 28×28, 8 → 2 | 808 → 573 µs | 1.60 → 1.02 ms |
| 8 of 28×28, 8 → 1 | 404 → **556 µs** | 826 → **939 µs** |

Busy runs gave about the same ratios. A trial of this design in a copy of rosnet
passed `tests/rosnet.tcyr` and 15,000 fuzz rounds on x86_64, and the fuzz rounds
on aarch64 under qemu (with a scalar multiply and add there), with up to 9 input
and 19 output channels. The fuzz inputs include ±0, subnormals, 1e300 and ±Inf.
The trial took the bench row from 3.10 to 1.02 ms.

**Decide while writing it:**

- *Which path when.* Take the new one when SW > 1 and Cout ≥ 2. With one output
  channel it is slower, so keep the scalar loops. At stride 1 keep
  `_conv2d_fwd_s1` and `_conv2d_bwd_s1`: they win on wide rows and at Cin = 1
  (backward 4.6 ms against 6.8). With more input channels the new backward wins
  at stride 1 too (8 of 28×28, 8 → 8: 16.2 → 7.1 ms), so find the crossover, near
  Cin = 4, as a separate step.
- *Scratch.* The filter copy is Cout × Cin × KH × KW doubles with no upper
  bound, so a fixed function-local buffer cannot hold it. Use one module buffer
  that grows when a larger shape arrives (the bump allocator never frees), or
  take Cout in chunks, for example 128. If the allocation is refused, run the
  scalar loops. The header of `src/conv.cyr` promises "no scratch"; change it.
- *aarch64.* `f64v_axpy` is fused there, and the convolutions must match x86_64
  bit for bit. Use `f64v_scale` then `f64v_add`, as `_conv2d_fwd_s1` does.
- *No bias.* `b` and `db` may be 0, and so may `dx`.

**First step.** Add a private helper beside `_conv2d_fwd_s1`, call it from
`conv2d_fwd`, and check it against `ref_conv2d_fwd` in `tests/reference.cyr`.
Then do `conv2d_bwd`.

**Done when.**

- The golden dump and the oracles are byte-identical on x86_64 and aarch64.
- `fz_conv` in `tests/rosnet.fcyr` draws more than today's 1 to 3 channels: odd
  counts, and counts past any chunk size, for Cin and Cout. Mind CI's time
  limits: at up to 9 × 19 channels the harness took 17 s on x86_64 (limit 60) and
  105 s under qemu (limit 300).
- The `conv2d_fwd stride 2` row is at least 3 times faster than the old code in
  the same session. No stride-1 row and no Cout = 1 shape is slower.
- attn11's `--hearing` prints the same results, and is timed before and after.
  That run (59.0 s on 2026-12-22) is the shared benchmark for this kernel,
  hisab's Fourier transform and tyche's logarithm.

**Sources** (both read as abstracts only).
[1809.10170](https://arxiv.org/abs/1809.10170): direct convolution, written well,
needs no im2col-style packing memory and beats the usual code by 10 to 400 %.
[1808.05567](https://arxiv.org/abs/1808.05567): such kernels come close to peak on
x86.

### 2. `linear_bwd`: compute dx through a transposed tile of W, same bits

**Today.** `linear_bwd` takes 41.94 ms at 64×768×768 against 11.40 ms for
`linear_fwd` (1.4.1). Most of it is dx: four running sums through one memory
slot, four elements per call, so each step waits for the last.

**Approach.** Keep the four chains, because that shape is the result's bits, and
run them for many k at once. Copy 128 rows of W into a transposed tile. For each
n, one packed multiply-add over k adds dy[m,n] · W[k,n] to chain n mod 4. Then
combine the chains and add the scalar tail exactly as today. Each dx element
adds the same terms in the same order.

Measured 2026-12-22 on x86_64, quiet, same bits on every shape tried (dx only,
tile of 128 rows):

| Shape | today | new |
|---|---:|---:|
| 64×768×768 | 30.6 ms | 17.5 ms |
| 64×128×131 | 1,000 µs | 605 µs |
| 16×768×768 | 7.3 ms | 4.7 ms |
| 8×768×768 | 3.6 ms | 2.9 ms |
| 4×768×768 | 1.90 ms | **2.13 ms** |
| 1×768×768 | 473 µs | **1,407 µs** (the tile is copied for one row) |

"Today" in the first two rows is the whole call less its dW part; the other rows
were timed alone. By that arithmetic the whole call at 64×768×768 would go from
41.5 to about 28 ms (−32 %). A busy run gave −25 % (48.1 to about 36). The new
`linear_bwd` was not assembled and timed as one call.

**Decide while writing it:**

- *Row count.* Keep today's loop for small M. The tile pays from about six rows;
  eight is a safe threshold.
- *Tile size.* 128 × N doubles in a module buffer. A tile of 64 rows needs half
  the memory and was within 5 % (18.4 against 17.5 ms). Bound it, and leave shapes
  past the bound on today's loop.
- *Without AVX2.* On SSE2 use `f64v_axpy`. On aarch64 today's chain is a fused
  `f64v_fmadd`, so either keep today's loop there or use `f64v_axpy`, which is
  also fused.
- *Its own function*, as `_ln_bwd_dW` is. Extra locals inside `linear_bwd` made
  its dx loop 8 % slower in 1.4.1.

**First step.** Move the dx loop of `linear_bwd` into its own function,
unchanged, and confirm the golden dump. Then add the tile version beside it.

**Done when.** The golden dump is byte-identical on both targets. `fz_linear` in
`tests/rosnet.fcyr` reaches the new path: today it draws at most 5 rows and 11
columns of x, too few for the threshold or for a full tile. The
`linear_bwd 64x768x768` row falls by at least 20 %. New rows at M = 1, 4 and 16
show no loss at the chosen threshold. An attn11 training run writes the same
checkpoint.

**Tried.** Interleaving eight rows of W without the copy: 34 ms for dx, slower than
today's 30.6. Not worth its code.

### 3. Stop defining `f64_is_finite` twice

**Today.** The stdlib's `math` has defined the same name since cyrius 6.7.21.
Every build with both in scope warns, and `--strict` refuses the pair (CHANGELOG
1.4.2). The two answer alike.

**Approach.** Delete the copy in `src/tensor.cyr` and make `math` a leaf of the
CPU bundle, so the name stays available. A guard is not possible: `lib/math.cyr`
defines no marker to test. The name is in the frozen API, so the CHANGELOG must
say that it now comes from the stdlib, and that `math` is a new leaf in
`dist/rosnet.deps`.

**Needs** the maintainer's agreement to a floor of cyrius 6.7.21; the CPU bundle
compiles from 6.6.2 today. All eight consumers already list `math` and pin
6.7.24.

**With the new floor**, correct four comments that say the packed builtins have
no scalar tail or write whole lane groups. Since cyrius 6.7.19 they write exactly
the count they are given. The comments are above `t_add_into` in
`src/tensor.cyr`, in the SIMD note and above `_ln_ones_init` in `src/linear.cyr`,
and above `_conv2d_fwd_s1` in `src/conv.cyr`. Leave the `n4` split where it is:
ADR 0002 fixes it.

**First step.** Remove the function and write `include "lib/math.cyr"` at the top
of `src/tensor.cyr`. The include is needed: nothing in the bundle calls
`f64_is_finite`, so without it `cyrius distlib` leaves `math` out of
`dist/rosnet.deps`, and the name is gone for a consumer that does not list `math`.
Tried in a scratch copy on 2026-12-22: `math` appears in the sidecar, and a small
consumer builds with `--strict`, which refuses the shipped 1.4.2 bundle.

**Done when.** A consumer builds with `--strict` and no duplicate warning, and
all eight consumer suites pass unchanged.

## After that

### A register-blocked, packed kernel for `linear_fwd` and dW, same bits

**Today.** `linear_fwd` does about 3 G multiply-adds a second. A C model of the
standard design does the same 64×768×768 product 3.5 to 6 times faster with one
thread, no fused operations and the same bits (2026-12-22: 14 → 3.5 ms in one
run, 12.3 → 2.07 ms in another).

**Approach.** Pack W in panels of eight columns, hold a 4 × 8 block of outputs in
registers, run k in order through blocks of 256, and carry the partial sums
between blocks. Each output still adds its terms in k order. x86_64 only:
aarch64 rounds differently by design and keeps its own path.

Cyrius cannot express this today. `f64v256_fmadd` is a memory-to-memory loop
with no unrolling, and nothing stays in a register between calls. Two routes:

- **Hand-written assembly in rosnet**, behind a CPU check, as sigil does for AES
  (`sigil/src/aes_ni.cyr`). The work stays here, but it is a second thing to
  maintain.
- **A request to cyrius.** The smaller half is worth asking for by itself: in the
  C model, today's row step with registers and unrolling, and no packing, is
  already about 2.3 times faster (12.3 → 5.55 ms). A better loop in the builtin
  would help rupantara, tentib and attn11 too. A block builtin is the larger
  half.

**Needs** the maintainer's choice of route. Before a request is written, check
the live cyrius tree; a local checkout can be behind it.

**First step.** Write the 4 × 8 kernel alone and time it on packed data before
touching `linear_fwd`.

**Done when.** `linear_fwd 64x768x768` takes 5 ms or less on the 5800H, the
golden dump is byte-identical, and shapes with M < 4 or N < 8 are no slower.

**Sources.** [BLIS's kernel guide](https://raw.githubusercontent.com/flame/blis/master/docs/KernelsHowTo.md):
a small fixed block updated in a loop over k, on packed panels.
[jart.dev/matmul](https://jart.dev/matmul/): unrolling the outer loops, so that
results stay in registers, is what gains.

## Waiting

Each item waits for a consumer that asks. None is scheduled and none is
breaking.

### Threads

This entry holds the design and the standing of threads for the ML repos. Other
roadmaps point here.

**Waits for** a consumer that is still throughput-bound after the kernels above.
The likely one is rupantara, for processing a prompt. It has two cheaper steps
that need nothing from rosnet: not computing the logits nobody reads, and
threading its own output head. That head was 56 % of a GPT-2 forward on
2026-12-22 (2.31 of 4.14 s for 32 tokens), so threads in `linear_fwd` alone
would gain about 1.3 times there. No consumer runs rosnet's kernels on threads
today.

**Design.** Split by output and compute each output whole on one thread. The
result is then the same at any thread count.

- *A batch:* rows of y in `linear_fwd`, rows of dW, pictures in a convolution.
- *One row* (M = 1, decoding): columns of y, cut at multiples of 4 so that the
  vector body and the scalar tail stay where they are.

Add a new entry with a thread count, for example `linear_fwd_par`, and leave the
serial one as the default. A thread leaf in the sidecar is consumer-facing, so
ship it as a separate profile or an opt-in module. Where the stdlib's
`THREADS_CONCURRENT` is 0, as on AGNOS today, run the serial path.

Measured 2026-12-22, busy, with a column split: 0 bits differ at 1 to 16 threads
on five shapes. 64×768×3072 went from 62.6 to 29.4 ms on four threads and 25.7 on
eight, and from 92.7 to 31.7 ms on four in a second run. A single 768×768 row
gained in one run (363 → 258 µs) and lost in the other (391 → 430 µs), so starting
threads per call does not pay for decoding. That needs a pool that is kept. tula's
roadmap lists a worker pool too; build it once.

**First step when asked.** `linear_fwd_par` beside `linear_fwd`, with a test that
compares the two bit for bit over random shapes, thread counts 1 to 16, and N not
a multiple of 4.

**Done when.** The golden dump is identical at 1, 2, 4 and 8 threads on x86_64
and aarch64, and 64×768×3072 is at least twice as fast on four threads as the
serial call in the same session.

### Linear products over packed quantized weights

**Waits for** anukūlana to schedule its packed quantized forward. Today it
expands quantized weights to f64 before it runs them.

**Approach.** Expand one row of W at a time into a stack buffer and run the
existing row step on it. That gives the same bits as expand-then-run, which is
the oracle. An integer path comes later, if at all. Quantized dtypes step outside
the caller-guarantees contract (they read data, not caller pointers), so the
loader must bounds-check like tula's and anukūlana's parsers (the 1.0 audit's
standing guidance).

**First step when asked.** Ask anukūlana which format comes first (its `convert`
keeps Q8_0, Q4_0 and Q4_1 packed; Q8_0 has the simplest codes), and take the row
layout from tula's format.

**Done when.** A packed forward gives the same logits, bit for bit, as the
expanded one, with the weights held packed in memory.

anukūlana's 2.0 backlog also names an f32 path in rosnet, for parameters kept at
their source precision. Nobody has asked for it here yet. It would be new entries
beside the f64 ones.

### IEEE-754 wideners (f32 / f16 / bf16 → f64)

**Waits for** a second consumer (a GGUF parser or another importer) that needs
them. Then promote them from anukūlana's importer.

### Numerical releases

Each is its own minor under the rules above. **Waits for** a consumer that is
throughput-blocked and accepts the moved bits.

- **A wider `linear_bwd` dx reduction** (more chains). Do the transposed tile
  first: it gains a quarter to a third and moves nothing.
- **Packed `t_axpy` through `f64v_axpy`.** It would bring aarch64's fused
  multiply-add to an op that rounds alike on both targets today. `f64v_scale`
  then `f64v_add` through a small buffer, as in `_conv2d_fwd_s1`, should keep the
  bits and would then be a patch instead. Nobody has measured it.

## Looked at and not worth it

- **Threads that each keep a partial sum.** The result would depend on the
  thread count. Splitting by output gives the speed without that.
- **im2col for convolutions.** The channel kernel gets its 3 to 5 times with no
  im2col buffer.
- **A gather for strided rows** (1.4.0). Bit-identical, but about 10 % faster at
  stride 2 and 7 % slower at stride 3. A gather costs about as much per element
  as the multiply-add it replaces.
- **A phase-split layout for strided rows** (each input row split once into SW
  runs). Proposed after the gather and never built; the channel kernel makes it
  unnecessary.
- **vansh's batch-innermost convolution as rosnet's layout.** About 1.5 times
  faster than the channel kernel on the backward pass at batch 32, but 3 to 15
  times slower at batch 1, which is how a single sound is heard.
- **Cache blocking alone.** No gain (10.9 to 11.1 ms against 10.9): the limit is
  the emitted inner loop, not memory.
- **Fused multiply-add on x86_64.** It rounds once instead of twice and moves
  every result. It belongs to the contract question in the 2.0 backlog.
- **The GPU as a speedup.** attn11 measured its whole forward on the device at 2
  to 4 times slower than the CPU, and the whole training step at 4 to 7 times
  (`attn11/docs/benchmarks.md`). The GPU profile is there for parity.

## 2.0.0 backlog — breaking, only if a consumer forces it

Nothing here is planned. Each item would break the frozen 1.x contract, so it
waits until a real consumer need outweighs migrating eight consumers.

- **Hot-path bounds / shape checking.** The audited substrate contract is
  caller-guarantees; checking every call is a contract change, and per-element
  checks would tax the loops rosnet exists to provide.
- **A shape-carrying tensor handle** instead of a raw pointer plus caller-held
  dims. It is what would make the checks above cheap (one check per call) and
  what broadcasting or views would need.
- **Error returns instead of exiting.** `t_alloc` exits on failure by contract;
  a library that returns errors changes every call site.
- **GPU control as API:** an explicit context or flags instead of the
  consumer-set globals `g_gpu` / `g_gpu_tc`, and fallback reason codes instead
  of a bare non-0.
- **One cross-target numerical contract.** Today x86_64 rounds the packed
  multiply-add twice and aarch64 once, so `linear_fwd` / `linear_bwd` differ in
  the last bits between them. Making them agree either costs aarch64 its fused
  path or moves every x86_64 result — a contract decision, not a patch.

## Out of scope

- A murti-style resident-model / runtime layer (hoosh's seam, per
  `agnosticos docs/development/planning/murti.md`).
- GPU provider work: devices, drivers, other vendors (mabda's surface, not
  rosnet's).

## Small corrections to make

- `docs/development/state.md`, *Consumers*: eight, not six. akshara (only
  `t_alloc` and `t_zero`), anukūlana, attn11, prajna, rupantara, tarka and tentib
  declare 1.4.1. vansh declares 1.4.2 and calls the convolutions only in its
  test.
- `docs/development/state.md`, *Next* and the 1.4.0 entry: nothing is carried
  over to attn11 any more. It is on cyrius 6.7.24, and its
  `tests/gpu_attn_bwd.cyr` checks hd 32 and 64 on the device.
- `.github/workflows/release.yml`: move softprops/action-gh-release from v3.0.3
  to v3.0.4, with the commit SHA in akshara's workflow, when the file is next
  touched.
