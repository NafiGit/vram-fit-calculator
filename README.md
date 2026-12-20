# vram-fit-calculator

Work out whether a local LLM actually fits in your GPU memory, before you
download 5 GB of weights and find out the hard way.

Most "will it run" advice only counts the weights. Three things share the
card:

1. **Weights**: `parameters x bits_per_weight / 8`. An 8B model is about
   16 GB at FP16, about 8.5 GB as GGUF Q8_0, and about 4.9 GB as Q4_K_M.
   The name is not the average: Q4_K_M is 4.8944 bits per weight in
   llama.cpp's published table for Llama 3.1 8B, because some tensors are
   kept wider.
2. **KV cache**: `2 x layers x KV_heads x head_dim x context x batch x
   bytes_per_value`. It grows with every token. For Llama 3.1 8B shape
   (32 layers, 8 KV heads, head dim 128, FP16 cache) that is 131,072
   bytes per token: 0.5 GiB at 4K context, 1 GiB at 8K, 4 GiB at 32K, and
   16 GiB at the full 128K the model card advertises. The advertised
   context length is not free.
3. **Overhead**: runtime buffers, activations for the current token or
   prompt chunk, CUDA context, fragmentation, and whatever else is using
   the card (a desktop compositor counts). This tool defaults to 0.5 GiB
   and lets you change it. Treat any estimate with under 0.5 GiB of
   headroom as tight.

Sizes are GiB. An "8 GB" card normally exposes 8192 MiB, which is 8 GiB,
while download pages often list decimal GB. Mixing units is how a file
that "should fit" runs out of memory.

![VRAM fit calculator widget](docs/widget.png)

## CLI

No dependencies, Python 3.9+.

```bash
# Known architecture preset
python3 vram_fit.py --preset llama-3.1-8b --quant q4_k_m --context 8192 --gpu 8

# Any model, by hand
python3 vram_fit.py --params 14 --quant q4_k_m --layers 48 --kv-heads 8 --context 4096

# Architecture from a Hugging Face config.json (params still required,
# because config.json does not contain the parameter count)
python3 vram_fit.py --params 8.03 --config path/to/config.json --context 8192

# Weights-only table for common sizes
python3 vram_fit.py --table

# Machine-readable output; exit code 1 when it does not fit, so it can
# gate a download or launch script
python3 vram_fit.py --preset llama-3.1-8b --json
```

Example output:

```text
model        8.03B params at q4_k_m (4.8944 bits/weight)
context      8,192 tokens, batch 1, KV 2 bytes/value
weights        4.58 GiB
KV cache       1.00 GiB  (32 layers x 8 KV heads x 128 head dim)
overhead       0.50 GiB  (runtime, activations, buffers)
total        6.08 GiB on a 8 GiB card
verdict      fits (+1.93 GiB headroom)
max context  23,958 tokens at this quant and batch
```

Useful flags: `--kv-bytes 1` for an FP8 or Q8 KV cache, `--batch` for
concurrent sequences, `--overhead` to reserve more room, `--gpu` for
other card sizes.

## Widget

`widget.html` is a single self-contained file with sliders for parameters,
quantization, context, layers, KV heads, head dimension, KV bytes, batch,
overhead, and GPU size. Open it in a browser or drop it into a page. It
runs the same math as the CLI.

## What fits in 8 GiB, honestly

Weights only, GiB, computed from the formula above (`--table`):

| Params | FP16 | Q8_0 | Q4_K_M | Ideal INT4 |
|-------:|-----:|-----:|-------:|-----------:|
| 1B | 1.86 | 0.99 | 0.57 | 0.47 |
| 3B | 5.59 | 2.97 | 1.71 | 1.40 |
| 7B | 13.04 | 6.93 | 3.99 | 3.26 |
| 8B | 14.90 | 7.92 | 4.56 | 3.73 |
| 14B | 26.08 | 13.85 | 7.98 | 6.52 |

Then add KV cache and overhead. So on an 8 GiB card: a 3B model fits at
FP16 with room for context; a 7B or 8B model is a Q4_K_M (or Q5/Q6 at
short context) story, not Q8_0, because Q8_0 weights alone leave almost
nothing for the cache; a 14B model does not fit at Q4_K_M once any real
context is added, so it needs a smaller quant, partial CPU offload, or a
bigger card.

## Sources for the constants

- llama.cpp quantize README, bits-per-weight and file sizes for
  Llama 3.1 8B (Q4_K_M 4.8944 bits/weight, 4.58 GiB; Q8_0 8.5008,
  7.95 GiB): https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md
- Hugging Face Transformers bitsandbytes docs, 8-bit and 4-bit (NF4)
  quantization halving and quartering weight memory:
  https://huggingface.co/docs/transformers/main/quantization/bitsandbytes?bnb=4-bit

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The tests pin the math to llama.cpp's published file sizes, check KV
scaling with context, batch, and cache precision, and verify the CLI
exit codes.

## Limits

This is an estimator, not a profiler. Real usage depends on the runtime
(llama.cpp, Ollama, vLLM, Transformers), prompt-processing chunk size,
allocator behaviour, and other processes on the card. MoE models need
their total parameter count for weights even though only some experts
activate per token. When the verdict says tight, believe it.
