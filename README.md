# mini-infer

A minimal LLM inference engine written from scratch in modern C++17. Implements the full GPT-2 architecture including multi-head self-attention with KV Cache, BPE tokenizer, and autoregressive text generation.

No external ML frameworks. No Python runtime. Just pure C++.

## Features

- **Full GPT-2 Architecture** — Multi-head self-attention, FFN, layer norm, embeddings
- **KV Cache** — Efficient autoregressive generation without recomputing past tokens
- **BPE Tokenizer** — Byte-Pair Encoding compatible with GPT-2 vocabulary
- **Sampling Strategies** — Greedy, temperature, top-k, top-p (nucleus) sampling
- **Binary Weight Format** — Fast model loading with mmap-ready format
- **Weight Export Tool** — Python script to convert HuggingFace GPT-2 weights
- **Zero Dependencies** — Pure C++17, optional OpenMP for parallelism

## Architecture

```
┌─────────────────────────────────────────────┐
│                  CLI / API                   │
├─────────────────────────────────────────────┤
│              Text Generation                 │
│         (Sampler + KV Cache)                 │
├─────────────────────────────────────────────┤
│            Transformer Model                 │
│  ┌─────────┐ ┌─────────┐ ┌──────────────┐  │
│  │Attention│ │   FFN   │ │ Layer Norm   │  │
│  │  + RoPE │ │ GELU    │ │  (Pre-norm)  │  │
│  └─────────┘ └─────────┘ └──────────────┘  │
├─────────────────────────────────────────────┤
│              Tensor Library                  │
│    matmul, softmax, layernorm, gelu, ...    │
├─────────────────────────────────────────────┤
│              Weight Loader                   │
│         Binary format (.bin files)           │
└─────────────────────────────────────────────┘
```

## Quick Start

### Build

```bash
mkdir build && cd build
cmake ..
cmake --build .
```

### Run Demo (no model needed)

```bash
./mini-infer --demo --prompt "Hello world"
./mini-infer --demo --prompt "The meaning of life" --max-tokens 50
```

### Run Benchmark

```bash
./mini-infer --benchmark
```

### Run with Real Model

```bash
# 1. Export GPT-2 weights (requires Python + transformers)
pip install transformers torch
python tools/export_gpt2.py --model gpt2 --output models/gpt2.bin

# 2. Run inference
./mini-infer --model models/gpt2.bin --prompt "Once upon a time"
./mini-infer --model models/gpt2.bin --interactive
```

## Project Structure

```
mini-infer/
├── CMakeLists.txt
├── include/
│   ├── tensor.h          # Tensor class (N-dimensional array)
│   ├── transformer.h     # GPT-2 model, KV Cache, weight loader
│   ├── tokenizer.h       # BPE tokenizer
│   └── sampler.h         # Sampling strategies
├── src/
│   ├── core/
│   │   ├── tensor.cpp    # Tensor implementation
│   │   └── ops.cpp       # Tensor operations (matmul, softmax, etc.)
│   ├── models/
│   │   └── gpt2.cpp      # GPT-2 forward pass, weight loading
│   ├── tokenizer/
│   │   ├── tokenizer.cpp # BPE tokenizer implementation
│   │   └── sampler.cpp   # Sampling implementation
│   └── main.cpp          # CLI application
├── tools/
│   ├── export_gpt2.py    # Export HuggingFace weights
│   └── export_model.cpp  # Generate random weights for testing
├── models/               # Model weight files
└── examples/             # Example scripts
```

## Implementation Details

### Tensor

N-dimensional array with row-major storage. Supports:
- Arithmetic operations (+, -, *, /)
- Reductions (sum, mean, max along dimensions)
- Reshape, slice, view
- Factory functions (zeros, ones, arange, randn)

### Matrix Multiplication

Naive O(n) triple-loop implementation. For production use, replace with BLAS or SIMD-optimized kernels.

### Self-Attention with KV Cache

```
Q = x @ W_q,  K = x @ W_k,  V = x @ W_v
K_cache = concat(K_cache, K)
V_cache = concat(V_cache, V)
scores = Q @ K_cache^T / sqrt(d_head)
scores = causal_mask(scores)
probs = softmax(scores)
output = probs @ V_cache
```

KV Cache stores computed K, V from previous tokens, avoiding recomputation during generation.

### Sampling

Supports multiple strategies:
- **Greedy**: Always pick the highest probability token
- **Temperature**: Scale logits before softmax
- **Top-K**: Keep only the K most probable tokens
- **Top-P (Nucleus)**: Keep tokens until cumulative probability reaches P

## CLI Reference

```
mini-infer [options]

Options:
  --model <path>       Path to model weights (.bin)
  --prompt <text>      Input prompt
  --max-tokens <n>     Max tokens to generate (default: 100)
  --temperature <f>    Sampling temperature (default: 0.8)
  --top-k <n>          Top-K sampling (default: 40)
  --top-p <f>          Top-P sampling (default: 0.9)
  --seed <n>           Random seed (default: 42)
  --benchmark          Run performance benchmark
  --demo               Run with random weights
  --interactive        Interactive chat mode
  -h, --help           Show help
```

## Roadmap

- [ ] SIMD-optimized matrix multiplication
- [ ] Quantization (INT8, INT4)
- [ ] GGUF model format support
- [ ] CUDA/GPU backend
- [ ] More model architectures (LLaMA, Mistral)
- [ ] Streaming token output
- [ ] Web interface

## License

MIT
