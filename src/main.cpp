#include "tensor.h"
#include "transformer.h"
#include "tokenizer.h"
#include "sampler.h"
#include <iostream>
#include <string>
#include <chrono>
#include <iomanip>

using namespace mini_infer;

void print_usage() {
    std::cout << R"(
mini-infer — Minimal LLM Inference Engine in C++

Usage:
  mini-infer [options]

Options:
  --model <path>       Path to model weights file (.bin)
  --vocab <path>       Path to vocabulary file
  --prompt <text>      Input prompt
  --max-tokens <n>     Maximum tokens to generate (default: 100)
  --temperature <f>    Sampling temperature (default: 0.8)
  --top-k <n>          Top-K sampling (default: 40)
  --top-p <f>          Top-P sampling (default: 0.9)
  --seed <n>           Random seed (default: 42)
  --benchmark          Run performance benchmark
  --demo               Run with random weights (no model file needed)
  --interactive        Interactive chat mode
  -h, --help           Show this help

Examples:
  mini-infer --demo --prompt "Hello world"
  mini-infer --model gpt2.bin --prompt "The meaning of life is"
  mini-infer --interactive --model gpt2.bin
)" << std::endl;
}

void run_benchmark() {
    std::cout << "=== mini-infer Benchmark ===" << std::endl;
    std::cout << std::endl;

    // Tensor operations benchmark
    {
        int N = 768;
        Tensor a({N, N});
        Tensor b({N, N});
        a.randn(0, 0.02f, 42);
        b.randn(0, 0.02f, 43);

        auto start = std::chrono::high_resolution_clock::now();
        int iters = 10;
        for (int i = 0; i < iters; ++i) {
            volatile auto c = matmul(a, b);
        }
        auto end = std::chrono::high_resolution_clock::now();

        double ms = std::chrono::duration<double, std::milli>(end - start).count() / iters;
        double gflops = (2.0 * N * N * N) / (ms * 1e6);
        std::cout << "MatMul " << N << "x" << N << ": "
                  << std::fixed << std::setprecision(2) << ms << " ms ("
                  << gflops << " GFLOPS)" << std::endl;
    }

    // Softmax benchmark
    {
        int N = 50257;
        Tensor t({N});
        t.randn(0, 1.0f, 42);

        auto start = std::chrono::high_resolution_clock::now();
        int iters = 1000;
        for (int i = 0; i < iters; ++i) {
            volatile auto s = softmax(t);
        }
        auto end = std::chrono::high_resolution_clock::now();

        double ms = std::chrono::duration<double, std::milli>(end - start).count() / iters;
        std::cout << "Softmax (vocab=" << N << "): "
                  << std::fixed << std::setprecision(3) << ms << " ms" << std::endl;
    }

    // Transformer forward pass benchmark
    {
        GPT2Config config;
        config.n_layers = 6;  // Smaller for benchmark
        config.n_heads = 12;
        config.d_model = 768;
        config.d_ff = 3072;

        GPT2 model(config);
        model.init_random(42);

        Tensor input_ids({1});
        input_ids[0] = 100.0f;
        KVCache cache;

        auto start = std::chrono::high_resolution_clock::now();
        int iters = 5;
        for (int i = 0; i < iters; ++i) {
            cache.clear();
            volatile auto logits = model.forward(input_ids, cache, 0);
        }
        auto end = std::chrono::high_resolution_clock::now();

        double ms = std::chrono::duration<double, std::milli>(end - start).count() / iters;
        std::cout << "GPT-2 Forward (6 layers, seq=1): "
                  << std::fixed << std::setprecision(1) << ms << " ms" << std::endl;
    }

    std::cout << std::endl;
    std::cout << "Benchmark complete." << std::endl;
}

void run_demo(const std::string& prompt, int max_tokens, float temperature, int top_k) {
    std::cout << "=== mini-infer Demo (random weights) ===" << std::endl;
    std::cout << "Note: Using random weights, output will be meaningless." << std::endl;
    std::cout << "       This demonstrates the inference pipeline." << std::endl;
    std::cout << std::endl;

    GPT2Config config;
    config.n_layers = 6;
    config.n_heads = 12;
    config.d_model = 768;
    config.d_ff = 3072;

    std::cout << "Initializing model (" << config.n_layers << " layers, "
              << config.d_model << " dim)..." << std::endl;

    GPT2 model(config);
    model.init_random(42);

    std::cout << "Prompt: " << prompt << std::endl;
    std::cout << "Generating..." << std::endl;
    std::cout << std::endl;

    auto start = std::chrono::high_resolution_clock::now();

    // Tokenize input (simple byte-level)
    std::vector<int> ids;
    for (char c : prompt) ids.push_back(static_cast<unsigned char>(c));

    KVCache cache;
    Sampler sampler(42);

    Tensor input({static_cast<int>(ids.size())});
    for (size_t i = 0; i < ids.size(); ++i) input[i] = static_cast<float>(ids[i]);

    std::string result = prompt;
    int generated = 0;

    for (int step = 0; step < max_tokens; ++step) {
        Tensor logits = model.forward(input, cache, cache.seq_len);
        cache.seq_len += input.dim(0);

        Tensor last_logits = logits.slice(0, logits.dim(0) - 1);
        int next_id = sampler.sample(last_logits, temperature, top_k, 0.9f);

        if (next_id == 0) break;
        result += static_cast<char>(next_id);
        generated++;

        input = Tensor({1});
        input[0] = static_cast<float>(next_id);
    }

    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();

    std::cout << result << std::endl;
    std::cout << std::endl;
    std::cout << "Generated " << generated << " tokens in "
              << std::fixed << std::setprecision(2) << elapsed << "s ("
              << std::setprecision(1) << generated / elapsed << " tokens/s)" << std::endl;
}

int main(int argc, char* argv[]) {
    std::string model_path;
    std::string vocab_path;
    std::string prompt = "Hello, I am a language model";
    int max_tokens = 100;
    float temperature = 0.8f;
    int top_k = 40;
    float top_p = 0.9f;
    unsigned seed = 42;
    bool benchmark = false;
    bool demo = false;
    bool interactive = false;

    // Parse arguments
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage();
            return 0;
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--vocab" && i + 1 < argc) {
            vocab_path = argv[++i];
        } else if (arg == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (arg == "--max-tokens" && i + 1 < argc) {
            max_tokens = std::stoi(argv[++i]);
        } else if (arg == "--temperature" && i + 1 < argc) {
            temperature = std::stof(argv[++i]);
        } else if (arg == "--top-k" && i + 1 < argc) {
            top_k = std::stoi(argv[++i]);
        } else if (arg == "--top-p" && i + 1 < argc) {
            top_p = std::stof(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = std::stoul(argv[++i]);
        } else if (arg == "--benchmark") {
            benchmark = true;
        } else if (arg == "--demo") {
            demo = true;
        } else if (arg == "--interactive") {
            interactive = true;
        }
    }

    if (benchmark) {
        run_benchmark();
        return 0;
    }

    if (demo) {
        run_demo(prompt, max_tokens, temperature, top_k);
        return 0;
    }

    if (model_path.empty()) {
        std::cerr << "Error: No model specified. Use --model <path> or --demo" << std::endl;
        std::cerr << "Run 'mini-infer --help' for usage." << std::endl;
        return 1;
    }

    // Load model
    GPT2Config config;
    GPT2 model(config);

    std::cout << "Loading model from " << model_path << "..." << std::endl;
    model.load_weights(model_path);

    if (interactive) {
        std::cout << "=== mini-infer Interactive Mode ===" << std::endl;
        std::cout << "Type your message and press Enter. Type 'quit' to exit." << std::endl;
        std::cout << std::endl;

        while (true) {
            std::cout << "> ";
            std::string input;
            std::getline(std::cin, input);
            if (input == "quit" || input == "exit" || input.empty()) break;

            std::string response = model.generate(input, max_tokens, temperature, top_k);
            std::cout << response << std::endl;
            std::cout << std::endl;
        }
    } else {
        std::string result = model.generate(prompt, max_tokens, temperature, top_k);
        std::cout << result << std::endl;
    }

    return 0;
}
