# LFM3 1.7B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory. Official `Q8_0` GGUF
(`b3f2ae5d`). HTTP, greedy, thinking off. Gufo `7f5fc8e2` with this extension
at `54ccd3b` (0.8.1) for the AR, loading and memory tables and at `1588a76` for
the DFlash2 tables, measured December 22, 2026 with `tools/bench/bench-model.py`. Positive gain favors Gufo. **TODO** means unmeasured: the
llama.cpp reference (b12205 or newer, the first release with LFM3) has not
been run yet.
[Quality and measurement details](QUALITY.md) · [Benchmark configuration](artifacts/bench.json)

These rows replace the December 18, 2026 measurement (Gufo `f87cc9d2`,
extension `53d92491`). Depth 0 is no longer measured and keeps its November 10
row. Against the rows they replace, single-user prefill is 1.0-6.3% lower and
decode within -0.3% to +0.2%, multi-user AR is within -1.0% to +0.1%, loading
takes 1.08 s against 0.87 s (one cold sample each), and peak memory is
unchanged. Both the Gufo build and the extension differ between the two runs. A Gorgon Halo host's results are in
[their own section](#gorgon-halo-gfx1151-radeon-8065s).

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| LFM3 1.7B Q8_0 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8789.59 | TODO | TODO | 109.30 | TODO | TODO |
| 4,096 | 8121.30 | TODO | TODO | 106.01 | TODO | TODO |
| 8,192 | 7709.59 | TODO | TODO | 103.27 | TODO | TODO |
| 12,288 | 7298.71 | TODO | TODO | 100.63 | TODO | TODO |
| 16,384 | 7027.08 | TODO | TODO | 98.60 | TODO | TODO |
| 32,768 | 5937.77 | TODO | TODO | 90.04 | TODO | TODO |
| 65,536 | 4471.19 | TODO | TODO | 77.57 | TODO | TODO |
| 131,072 | 3229.68 | TODO | TODO | 60.27 | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Single user, DFlash2

pp2048 / tg128 with the LFM3-1.7B DFlash2 Q8_0 drafter; depth is the cached
prefix in tokens. The mixed workload asks for a summary and a story, the
repetitive one for a word-for-word copy; pp is the higher of the two.

<!-- bench:single-drafter -->
| LFM3 1.7B Q8_0 DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | Gufo tg mixed (tok/s) | llama.cpp AR tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp AR tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 7534.55 | 120.72 | TODO | TODO | 300.28 | TODO | TODO |
| 8,192 | 7106.43 | 158.32 | TODO | TODO | 270.93 | TODO | TODO |
| 12,288 | 6711.36 | 118.44 | TODO | TODO | 270.42 | TODO | TODO |
| 16,384 | 6396.00 | 117.75 | TODO | TODO | 181.85 | TODO | TODO |
| 32,768 | 5304.54 | 91.07 | TODO | TODO | 164.39 | TODO | TODO |
| 65,536 | 4112.49 | 78.47 | TODO | TODO | 119.91 | TODO | TODO |
| 131,072 | 2776.03 | 61.80 | TODO | TODO | 58.31 | TODO | TODO |
<!-- /bench -->

![Single user, DFlash2](artifacts/charts/single-drafter.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.
Every session is prefilled before timed decoding; throughput sums individual
request decode rates.

<!-- bench:multi-ar -->
| LFM3 1.7B Q8_0 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 107.99 | TODO | TODO |
| 2 | 197.42 | TODO | TODO |
| 4 | 348.10 | TODO | TODO |
| 6 | 465.59 | TODO | TODO |
| 8 | 551.46 | TODO | TODO |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multiple users, DFlash2

Same prompts and method as the AR table, with the drafter.

<!-- bench:multi-drafter -->
| LFM3 1.7B Q8_0 DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128.60 | TODO | TODO | 101.89 | TODO | TODO |
| 2 | 196.84 | TODO | TODO | 197.72 | TODO | TODO |
| 4 | 346.95 | TODO | TODO | 348.10 | TODO | TODO |
| 6 | 465.47 | TODO | TODO | 465.97 | TODO | TODO |
| 8 | 551.35 | TODO | TODO | 551.93 | TODO | TODO |
<!-- /bench -->

![Multiple users, DFlash2](artifacts/charts/multi-drafter.svg)

## Loading time

C1, context capacity 262144, AR. Cold model file (evicted from the page
cache and verified non-resident) to HTTP readiness.

<!-- bench:loading -->
| LFM3 1.7B Q8_0<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q8_0 | 1.08 | TODO | TODO |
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
