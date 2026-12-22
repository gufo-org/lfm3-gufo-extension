# LFM3 1.7B

Native text inference for LiquidAI LFM3-1.7B on Linux x86-64 / Strix Halo
`gfx1151`.

The 24-layer backbone mixes 13 gated width-seven convolutions, five sliding
attention layers (256 tokens) and six global attention layers. Attention has
Q/K RMSNorm, a sigmoid gate per head, and full-head paired RoPE with masked
frequencies on global layers. Both operator and FFN branches have sandwich
norms. Embedding and vocabulary projection share weights.

## Precision and acquisition

Use **Q8_0 for deployment** and **BF16 for numerical reference**. BF16 is the
original checkpoint precision. F16 is accepted for compatibility; it offers no
weight-memory advantage over BF16. Q4/Q5/Q6, multimodal and decision variants
are not supported by this initial backend.

Weights stay packed on the GPU. Activations, accumulation and convolution
history remain FP32 outside the matrix cores; attention K/V caches are F16,
llama.cpp's default (the checkpoint itself is BF16). Q8 prompt projections
scale each activation row by a power of two and round it to FP16 (11
significant bits per element, far below the Q8_0 weight rounding), with one
FP32 WMMA accumulator per Q8 K32 block. Against the BF16 reference this
matches the earlier 22-bit split activations in KL, top-1 and NLL
([quality](QUALITY.md)). Decode keeps FP32 activations in the Strix Halo
quantized GEMV kernels. BF16 prefill shares weights across rows using the
existing exact BF16/FP32 projection kernels. Prompt attention runs on the
matrix cores: F16 Q, K, V and probabilities, FP32 scores, softmax and
accumulation. Decode attention reads the F16 cache with FP32 Q, probabilities
and accumulation. Cache-free attention (vision encoders,
audio stacks, decision prompts) reads the same F16 K/V rows.

Download from the [official GGUF repository](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf):

```sh
hf download LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-Q8_0.gguf \
  --revision b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf \
  --local-dir models/lfm3
```

Replace the filename with `LFM3-1.7B-BF16.gguf` for reference weights. Model
weights use the [LFM Open License](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE)
and are downloaded separately.

## Usage

```sh
build/release/gufo prompt --model models/lfm3/LFM3-1.7B-Q8_0.gguf \
  --prompt 'What is the capital of France?' --think off
build/release/gufo chat --model models/lfm3/LFM3-1.7B-Q8_0.gguf --think off
build/release/gufo bench --model models/lfm3/LFM3-1.7B-Q8_0.gguf \
  -p 2048 -n 128 -r 3
build/release/gufo serve --sessions 2 llm \
  --model models/lfm3/LFM3-1.7B-Q8_0.gguf --context 4096
```

The CLI reserves 8192 tokens; HTTP accepts `--context` up to the native 262144.
The native limit is a loader limit, not a qualification of maximum-depth quality
or speed. HTTP supports Chat Completions, Responses and Messages, custom stops,
structured JSON and native tool calls. Sessions have independent FP32 state;
the scheduler batches up to eight autoregressive decode rows. RAM checkpoints,
prefix reuse, cancellation recovery and restart-safe disk snapshots are wired
through the shared serving cache. GPU serving drafts with DFlash2 (below). CLI chat retains its live prefix when framing permits.

The full release API matrix still fails: several prompts produce unfinished
reasoning or fail exact-answer/tool expectations. See [quality](QUALITY.md) for
retained failures and the bounded checks that pass; API wiring is not a claim
that this checkpoint meets the release quality bar.

Thinking defaults on; use `--think off` or the HTTP
`chat_template_kwargs.enable_thinking=false` control to disable it. Defaults are
temperature 0.1, top-k 50 and repetition penalty 1.1; explicit sampling controls
override them. Historical assistant thoughts are stripped as in the official
text-only template. The tokenizer uses LFM2's Unicode split and byte-level BPE,
including three-digit number groups.

## DFlash2 drafting

LiquidAI's Q8_0 DFlash2 drafters (`LFM3-1.7B-DFlash2-Q8_0.gguf`,
`LFM3-VL-2B-DFlash2-Q8_0.gguf`; installed by default with each model) run on
the shared core drafter (`gufo/ext/experimental/dflash2_drafter.hpp`):

```sh
build/release/gufo serve llm --model models/lfm3/LFM3-1.7B-Q8_0.gguf \
  --dflash-model models/lfm3/LFM3-1.7B-DFlash2-Q8_0.gguf
```

The drafter reads the residual stream after layers 2, 6, 10, 18 and 22 of
every forwarded row (prompt rows keep every row through layer 22 when a
drafter is attached) and proposes up to 15 tokens per step. One verification
runs the anchor and the chosen proposals with the one-token decode's
arithmetic: Q8_0 dots in the GEMV's order, each row's attention after the rows
before it, and the convolution without updating its history. Its logits equal
one-token decoding bit for bit, so every sampler's output is unchanged. The
commit keeps the accepted rows' convolution history, restores the sliding
rings' rejected slots and moves the frontier to the last kept row.

The width per step maximises expected tokens per cost from the drafter's own
probabilities through a calibration that learns each request's acceptance;
requests whose cycles stop beating plain decoding decode plainly for 16
tokens, then probe again. The drafter attends to every position and needs
the sequence's start: its context keeps the last 8192 positions and, past
them, the first 256 positions pinned (about 2.5 MiB per session, which
checkpoints save too). A prompt restored from the cache restarts the
drafter's context at the restored frontier with those pinned rows, so repeated
prompts accept somewhat less than fresh ones. Concurrent requests decode in the scheduler's autoregressive
batch (their features still feed the drafter); the CLI, `bench` and the NPU
backbone do not draft.

Strix Halo, HTTP C1, greedy, 256 tokens, five prompts (code, prose, a list,
a translation, a 2.3K-token report), median of six requests, decode t/s:

| Model | No drafter | DFlash2 | Accepted |
| --- | --- | --- | --- |
| LFM3-1.7B | 108.2-111.2 | 124.3-270.7 (1.12-2.44x) | 43-83% |
| LFM3-VL-2B | 108.3-111.3 | 114.1-249.6 (1.03-2.24x) | 39-75% |

Four of the six requests per prompt restore the prompt from the cache; the
first, fresh request reaches 147.7-338.2 (1.7B) and 128.4-279.5 (VL) t/s.
All 180 responses equal the no-drafter responses byte for byte.

[Quality](QUALITY.md) · [Benchmarks](BENCHMARKS.md) · [Experiments](EXPERIMENTS.md)
