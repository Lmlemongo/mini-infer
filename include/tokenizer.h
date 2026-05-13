#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <map>
#include <fstream>

namespace mini_infer {

// ─── BPE Tokenizer ──────────────────────────────────────────────────────────
// Minimal Byte-Pair Encoding tokenizer compatible with GPT-2.

class BPETokenizer {
public:
    BPETokenizer() = default;

    // Load vocabulary and merges from files
    void load(const std::string& vocab_path, const std::string& merges_path);

    // Load from a single JSON file (HuggingFace format)
    void load_json(const std::string& tokenizer_json_path);

    // Encode text to token IDs
    std::vector<int> encode(const std::string& text, bool add_bos = false) const;

    // Decode token IDs to text
    std::string decode(const std::vector<int>& ids) const;

    // Decode a single token
    std::string decode_token(int id) const;

    // Vocabulary size
    int vocab_size() const { return static_cast<int>(vocab_.size()); }

    // Special tokens
    int bos_token_id() const { return bos_token_id_; }
    int eos_token_id() const { return eos_token_id_; }

    // Check if loaded
    bool is_loaded() const { return !vocab_.empty(); }

private:
    // vocab: token string -> id
    std::unordered_map<std::string, int> vocab_;
    // inverse: id -> token string
    std::vector<std::string> inv_vocab_;
    // BPE merges (rank = priority)
    std::vector<std::pair<std::string, std::string>> merges_;
    std::map<std::pair<std::string, std::string>, int> merge_ranks_;

    int bos_token_id_ = 50256;
    int eos_token_id_ = 50256;

    // BPE algorithm
    std::vector<std::string> bpe(const std::vector<std::string>& tokens) const;

    // Get BPE merge rank
    int get_rank(const std::string& first, const std::string& second) const;

    // Byte-to-unicode mapping (GPT-2 style)
    std::unordered_map<unsigned char, std::string> byte_encoder_;
    std::unordered_map<std::string, unsigned char> byte_decoder_;
    void init_byte_encoder();

    // Split text into initial tokens
    std::vector<std::string> tokenize(const std::string& text) const;
};

// ─── Simple Tokenizer (for testing without full BPE) ─────────────────────────

class SimpleTokenizer {
public:
    void load_vocab(const std::string& path);

    std::vector<int> encode(const std::string& text) const;
    std::string decode(const std::vector<int>& ids) const;
    std::string decode_token(int id) const;

    int vocab_size() const { return static_cast<int>(vocab_.size()); }
    bool is_loaded() const { return !vocab_.empty(); }

private:
    std::unordered_map<std::string, int> vocab_;
    std::vector<std::string> inv_vocab_;
};

}  // namespace mini_infer
