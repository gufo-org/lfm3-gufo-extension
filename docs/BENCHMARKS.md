# LFM3 1.7B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory. Official `Q8_0` GGUF
(`b3f2ae5d`). HTTP, greedy, thinking off. Gufo `f87cc9d2` (Nix build) with
this extension at `53d92491` (0.8.0), measured December 18, 2026 with
`tools/bench/bench-model.py`. Positive gain favors Gufo. **TODO** means unmeasured: the
llama.cpp reference (b12205 or newer, the first release with LFM3) has not
been run yet.
[Quality and measurement details](QUALITY.md) · [Benchmark configuration](artifacts/bench.json)

These rows replace the November 10, 2026 measurement on Gufo `bd6b0fdd`.
Depth 0 is no longer measured and keeps its November 10 row. Against the rows
they replace, single-user prefill is within -1.3% to +3.7% and decode within
-0.4% to +0.5%, multi-user AR is within -1.2% to -0.3%, loading is 0.15 s
faster, and peak memory is 1.8 GiB lower. A Gorgon Halo host's results are in
[their own section](#gorgon-halo-gfx1151-radeon-8065s).

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| LFM3 1.7B Q8_0 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8789.59 | TODO | TODO | 109.30 | TODO | TODO |
| 4,096 | 8229.30 | TODO | TODO | 106.06 | TODO | TODO |
| 8,192 | 7784.80 | TODO | TODO | 103.42 | TODO | TODO |
| 12,288 | 7431.27 | TODO | TODO | 100.72 | TODO | TODO |
| 16,384 | 7111.72 | TODO | TODO | 98.37 | TODO | TODO |
| 32,768 | 6110.18 | TODO | TODO | 90.11 | TODO | TODO |
| 65,536 | 4769.68 | TODO | TODO | 77.57 | TODO | TODO |
| 131,072 | 3291.49 | TODO | TODO | 60.45 | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Single user, DFlash2

pp2048 / tg128 with the LFM3-1.7B DFlash2 Q8_0 drafter; depth is the cached
prefix in tokens. The mixed workload asks for a summary and a story, the
repetitive one for a word-for-word copy; pp is the higher of the two.

<!-- bench:single-drafter -->
<!-- /bench -->

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.
Every session is prefilled before timed decoding; throughput sums individual
request decode rates.

<!-- bench:multi-ar -->
| LFM3 1.7B Q8_0 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 109.08 | TODO | TODO |
| 2 | 197.48 | TODO | TODO |
| 4 | 347.85 | TODO | TODO |
| 6 | 466.20 | TODO | TODO |
| 8 | 551.97 | TODO | TODO |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multiple users, DFlash2

Same prompts and method as the AR table, with the drafter.

<!-- bench:multi-drafter -->
<!-- /bench -->

## Loading time

C1, context capacity 262144, AR. Cold model file (evicted from the page
cache and verified non-resident) to HTTP readiness.

<!-- bench:loading -->
| LFM3 1.7B Q8_0<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q8_0 | 0.87 | TODO | TODO |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

C1, context capacity 133121, AR. Peak device memory in use reported by HIP.

<!-- bench:memory -->
| LFM3 1.7B Q8_0 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 8.67 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 8.92 | TODO | TODO |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)

## Gorgon Halo (`gfx1151`, Radeon 8065S)

These tables come from a Gorgon Halo host: Ryzen AI Max+ PRO 495, Radeon
8065S, about 187 GiB of unified memory. They repeat the workloads above with
the same Gufo build and extension (`f87cc9d2`, `53d92491`, December 19, 2026),
HTTP, greedy, thinking off. llama.cpp was not run on this platform.

Against the Strix Halo rows, single-user prefill is 2.2–5.3% faster and decode
1.8–2.1% faster, and multi-user AR is 0.6–2.0% faster. Loading takes 1.43 s
against 0.87 s. Peak memory is about half, but this host's counter read
0.00 GiB before the server started against 2.38 GiB on the Strix Halo host,
and both workloads peak at the same 4.16 GiB here.

### Single user, autoregressive

<!-- bench:single-ar@gorgon-halo -->
| LFM3 1.7B Q8_0 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 8410.41 | TODO | TODO | 108.20 | TODO | TODO |
| 8,192 | 8022.09 | TODO | TODO | 105.48 | TODO | TODO |
| 12,288 | 7672.01 | TODO | TODO | 102.64 | TODO | TODO |
| 16,384 | 7335.42 | TODO | TODO | 100.41 | TODO | TODO |
| 32,768 | 6375.47 | TODO | TODO | 91.77 | TODO | TODO |
| 65,536 | 4881.80 | TODO | TODO | 78.95 | TODO | TODO |
| 131,072 | 3464.89 | TODO | TODO | 61.53 | TODO | TODO |
<!-- /bench -->

### Multiple users, autoregressive

<!-- bench:multi-ar@gorgon-halo -->
| LFM3 1.7B Q8_0 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 111.25 | TODO | TODO |
| 2 | 199.10 | TODO | TODO |
| 4 | 351.21 | TODO | TODO |
| 6 | 469.13 | TODO | TODO |
| 8 | 558.63 | TODO | TODO |
<!-- /bench -->

### Loading time

<!-- bench:loading@gorgon-halo -->
| LFM3 1.7B Q8_0<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q8_0 | 1.43 | TODO | TODO |
<!-- /bench -->

### Memory occupation

<!-- bench:memory@gorgon-halo -->
| LFM3 1.7B Q8_0 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 4.16 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 4.16 | TODO | TODO |
<!-- /bench -->
