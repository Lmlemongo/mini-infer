#include "tensor.h"
#include "transformer.h"
#include <iostream>
#include <string>
#include <random>

using namespace mini_infer;

// Export a GPT-2 model with random weights to binary format
// Useful for testing the inference pipeline without actual pretrained weights

void export_random_gpt2(const std::string& path, int n_layers, int d_model, int vocab_size) {
    std::cout << "Exporting random GPT-2 weights to " << path << std::endl;
    std::cout << "  Layers: " << n_layers << std::endl;
    std::cout << "  Model dim: " << d_model << std::endl;
    std::cout << "  Vocab size: " << vocab_size << std::endl;

    std::unordered_map<std::string, Tensor> weights;
    int d_ff = 4 * d_model;
    float scale = std::sqrt(2.0f / d_model);

    // Token and position embeddings
    weights["wte.weight"] = Tensor({vocab_size, d_model});
    weights["wte.weight"].randn(0, scale, 42);
    weights["wpe.weight"] = Tensor({1024, d_model});
    weights["wpe.weight"].randn(0, scale, 43);

    // Transformer layers
    for (int l = 0; l < n_layers; ++l) {
        std::string prefix = "h." + std::to_string(l) + ".";
        unsigned s = 100 + l * 10;

        weights[prefix + "attn.q_proj.weight"] = Tensor({d_model, d_model});
        weights[prefix + "attn.q_proj.weight"].randn(0, scale, s);
        weights[prefix + "attn.k_proj.weight"] = Tensor({d_model, d_model});
        weights[prefix + "attn.k_proj.weight"].randn(0, scale, s + 1);
        weights[prefix + "attn.v_proj.weight"] = Tensor({d_model, d_model});
        weights[prefix + "attn.v_proj.weight"].randn(0, scale, s + 2);
        weights[prefix + "attn.out_proj.weight"] = Tensor({d_model, d_model});
        weights[prefix + "attn.out_proj.weight"].randn(0, scale, s + 3);

        weights[prefix + "ffn.fc1.weight"] = Tensor({d_model, d_ff});
        weights[prefix + "ffn.fc1.weight"].randn(0, scale, s + 4);
        weights[prefix + "ffn.fc2.weight"] = Tensor({d_ff, d_model});
        weights[prefix + "ffn.fc2.weight"].randn(0, scale, s + 5);

        weights[prefix + "ln1.weight"] = Tensor({d_model}, 1.0f);
        weights[prefix + "ln1.bias"] = Tensor({d_model}, 0.0f);
        weights[prefix + "ln2.weight"] = Tensor({d_model}, 1.0f);
        weights[prefix + "ln2.bias"] = Tensor({d_model}, 0.0f);
    }

    weights["ln_f.weight"] = Tensor({d_model}, 1.0f);
    weights["ln_f.bias"] = Tensor({d_model}, 0.0f);

    WeightLoader::save(path, weights);
    std::cout << "Done. Saved " << weights.size() << " tensors." << std::endl;
}

int main(int argc, char* argv[]) {
    std::string output = "models/gpt2-random.bin";
    int n_layers = 12;
    int d_model = 768;
    int vocab_size = 50257;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--output" && i + 1 < argc) output = argv[++i];
        else if (arg == "--layers" && i + 1 < argc) n_layers = std::stoi(argv[++i]);
        else if (arg == "--dim" && i + 1 < argc) d_model = std::stoi(argv[++i]);
        else if (arg == "--vocab" && i + 1 < argc) vocab_size = std::stoi(argv[++i]);
        else if (arg == "-h" || arg == "--help") {
            std::cout << "export-model --output <path> [--layers N] [--dim N] [--vocab N]" << std::endl;
            return 0;
        }
    }

    export_random_gpt2(output, n_layers, d_model, vocab_size);
    return 0;
}
