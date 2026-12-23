# d1-Omni-2B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory. Official `Q8_0` backbone and
BF16 projector (`c53ae0b1`), context 8192, `gufo serve decision`.

## Decision benchmark

The requests Gufo asks of every
[decision model](https://github.com/gufo-org/gufo/blob/main/docs/internal/benchmarks.md#decision-models):
one at a time over HTTP, the median of ten after one warm-up. Words are those
of the text; a 1024×1024 picture or a 10 s recording adds to them. Measured
December 23, 2026 with Gufo `7f7aa04d` (Nix release build) and this extension at
`6bd906a` (0.9.1). The numbers are in [benchmarks.json](benchmarks.json).

<!-- bench:requests -->
| Workload | Words per input | Questions per request | Median request (ms) | Decisions (decisions/s) | Input throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| text | 32 | 1 | 17.94 | 55.7 | 3,678 |
| text | 512 | 1 | 78.61 | 12.7 | 7,569 |
| text | 4,096 | 1 | 849.50 | 1.2 | 5,342 |
| text | 512 | 16 | 156.87 | 102.0 | 7,210 |
| image | 32 | 1 | 385.64 | 2.6 | 2,845 |
| audio | 32 | 1 | 42.27 | 23.7 | 4,566 |
<!-- /bench -->

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| Q8_0 | 0.72 |
<!-- /bench -->

<!-- bench:memory -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| text | 3.63 |
| image | 3.33 |
| audio | 3.08 |
<!-- /bench -->

The same run asked the model the six standard examples and two of our own (a
drawn library card with invented personal data, and a harmless message that
looks similar). [samples/samples.json](samples/samples.json) holds its
unedited answers. A few examples do not measure accuracy;
[QUALITY.md](QUALITY.md) compares the model with its reference.

## Earlier measurements

Gufo `bd6b0fdd` with this extension (November 11, 2026), release build.
Each cell is one warm HTTP request, including transport, media processing,
forward passes and readout; output tokens are always zero and loading is
excluded. Positive gain favors Gufo. **TODO** means unmeasured: the llama.cpp
reference (b12205 or newer, `/v1/systemone`) has not been run yet.

### One question per set

`set_size=1`: every question is its own prompt. Input tokens sum the
separate question prompts. Fixtures from
[d1.py](../../tests/functional/d1.py), with COCO `val2017/000000039769.jpg`
as the picture; the fastest of five warm requests.

| Request | Input tokens | Gufo ms | llama.cpp ms | Gain |
| --- | ---: | ---: | ---: | ---: |
| text | 156 | 25.5 | TODO | TODO |
| image | 665 | 143.7 | TODO | TODO |
| audio | 326 | 55.7 | TODO | TODO |
| json-unicode | 57 | 15.8 | TODO | TODO |
| literal-controls | 51 | 15.6 | TODO | TODO |
| long-state | 734 | 89.1 | TODO | TODO |
| mixed-media | 928 | 186.9 | TODO | TODO |
| spoken-instructions | 158 | 35.7 | TODO | TODO |

### Packed sets and boxes

Default packing reads questions in sets of 16. Grouping changes the trained
function as well as the repeated state work, so these rows are not an
identical-logit comparison with `set_size=1`. Fixtures from
[d1_packed.py](../../tests/functional/d1_packed.py), with
COCO `val2017/000000039769.jpg` as the picture; the second of two runs.

| Request | Input tokens | Gufo ms |
| --- | ---: | ---: |
| 17 text questions, default packing | 436 | 66.2 |
| The same 17, `set_size=1` | 646 | 85.5 |
| 16 text questions, one set | 398 | 54.6 |
| One-picture `boxes` | 571 | 138.3 |
| Audio state | 180 | 38.6 |
| Spoken instructions | 181 | 37.8 |
| Picture, audio and text | 698 | 168.9 |

High-resolution pictures and maximum context are not measured.
