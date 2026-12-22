# LFM3-VL 2B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory. Official `Q8_0` backbone and
BF16 projector (`b36554cf`). HTTP, greedy, thinking off. Gufo `7f5fc8e2` with
this extension at `54ccd3b` (0.8.1) for the AR, loading, memory and image
encoder tables and at `1588a76` for the DFlash2 tables, measured December 22,
2026 with `tools/bench/bench-model.py`; the photograph rows are from November 9,
2026 (Gufo `365cc5a5`). Positive gain favors Gufo. **TODO** means
unmeasured: the llama.cpp reference (b12205 or newer) has not been run yet.
[Quality](QUALITY.md) · [Benchmark configuration](artifacts/bench.json)

## Single user, autoregressive

Text only, pp2048 / tg128; depth is the cached prefix in tokens. The
projector is loaded, as LFM3-VL requires; the native context is 128,000, so
the deepest depth is 122,880.

<!-- bench:single-ar -->
| LFM3-VL 2B Q8_0 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 8086.64 | TODO | TODO | 105.66 | TODO | TODO |
| 8,192 | 7664.33 | TODO | TODO | 103.47 | TODO | TODO |
| 12,288 | 7346.60 | TODO | TODO | 100.55 | TODO | TODO |
| 16,384 | 6735.64 | TODO | TODO | 98.45 | TODO | TODO |
| 32,768 | 5784.44 | TODO | TODO | 89.95 | TODO | TODO |
| 65,536 | 4436.17 | TODO | TODO | 77.16 | TODO | TODO |
| 122,880 | 3248.16 | TODO | TODO | 61.99 | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Single user, DFlash2

The same with the LFM3-VL-2B DFlash2 Q8_0 drafter; mixed and repetitive
workloads as in the [LFM3 1.7B card](../BENCHMARKS.md#single-user-dflash2).

<!-- bench:single-drafter -->
| LFM3-VL 2B Q8_0 DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | Gufo tg mixed (tok/s) | llama.cpp AR tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp AR tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 7494.26 | 155.96 | TODO | TODO | 223.50 | TODO | TODO |
| 8,192 | 7092.68 | 126.70 | TODO | TODO | 198.14 | TODO | TODO |
| 12,288 | 6685.51 | 120.54 | TODO | TODO | 183.00 | TODO | TODO |
| 16,384 | 6400.22 ± 34.30 | 126.54 ± 19.56 | TODO | TODO | 133.48 ± 24.62 | TODO | TODO |
| 32,768 | 5384.70 | 111.97 | TODO | TODO | 83.09 | TODO | TODO |
| 65,536 | 4130.54 | 96.08 | TODO | TODO | 82.07 | TODO | TODO |
| 122,880 | 2929.80 | 59.99 | TODO | TODO | 67.15 | TODO | TODO |
<!-- /bench -->

![Single user, DFlash2](artifacts/charts/single-drafter.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.

<!-- bench:multi-ar -->
| LFM3-VL 2B Q8_0 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 109.19 | TODO | TODO |
| 2 | 197.58 | TODO | TODO |
| 4 | 349.21 | TODO | TODO |
| 6 | 466.16 | TODO | TODO |
| 8 | 551.38 | TODO | TODO |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multiple users, DFlash2

<!-- bench:multi-drafter -->
| LFM3-VL 2B Q8_0 DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 116.59 | TODO | TODO | 101.86 | TODO | TODO |
| 2 | 197.12 | TODO | TODO | 197.51 | TODO | TODO |
| 4 | 347.64 | TODO | TODO | 347.84 | TODO | TODO |
| 6 | 465.76 | TODO | TODO | 464.55 | TODO | TODO |
| 8 | 550.70 | TODO | TODO | 550.93 | TODO | TODO |
<!-- /bench -->

![Multiple users, DFlash2](artifacts/charts/multi-drafter.svg)

## Loading time

C1, context capacity 128000, DFlash2, with the projector. Cold model files to
HTTP readiness.

<!-- bench:loading -->
| LFM3-VL 2B Q8_0<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q8_0 | 1.18 | TODO | TODO |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

C1, context capacity 128000, AR, with the projector. Peak device memory in
use reported by HIP.

<!-- bench:memory -->
| LFM3-VL 2B Q8_0 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 8.95 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 9.20 | TODO | TODO |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)

## Image encoder

Prompt time of a request carrying one gradient PNG and a one-line question,
one output token, prompt cache off: image decoding and resizing, the vision
tower, the projector and the prefill of the image and text tokens. One warmup,
then the mean of three requests per size.

<!-- bench:image-encoder -->
| LFM3-VL 2B Q8_0 vision<br>RGB image | Merged tokens | Gufo ms | llama.cpp ms | Gain |
| --- | ---: | ---: | ---: | ---: |
| 256×256 | 64 | 71.6 ± 0.2 | TODO | TODO |
| 512×512 | 256 | 115.5 ± 0.6 | TODO | TODO |
| 768×768 | 576 | 223.0 ± 0.9 | TODO | TODO |
| 1024×1024 | 1024 | 371.3 ± 3.9 | TODO | TODO |
<!-- /bench -->

![Image encoder](artifacts/charts/image-encoder.svg)

## Photographs

The same request with a photograph at its native pixel budget, one warmup,
then the fastest of three (one request for 4032×3024). These images are not
resized, so the vision tower sees 16384 and 47376 patches.

| JPEG | Merged tokens | Gufo ms |
| --- | ---: | ---: |
| 2048×2048 | 4113 | 2380 |
| 4032×3024 | 11861 | 15073 |

At 4032×3024, vision attention takes 11.0 s of the request and the backbone
prefill about 2.1 s.
