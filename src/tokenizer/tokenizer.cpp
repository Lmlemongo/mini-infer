#include "tokenizer.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <regex>

namespace mini_infer {

// ─── BPE Tokenizer ──────────────────────────────────────────────────────────

void BPETokenizer::init_byte_encoder() {
    // GPT-2 byte-to-unicode mapping
    std::vector<unsigned char> bs;
    for (int i = 33; i <= 126; ++i) bs.push_back(i);
    for (int i = 161; i <= 172; ++i) bs.push_back(i);
    for (int i = 174; i <= 255; ++i) bs.push_back(i);

    std::vector<unsigned char> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        bool found = false;
        for (unsigned char c : bs) {
            if (c == b) { found = true; break; }
        }
        if (!found) {
            bs.push_back(b);
            cs.push_back(256 + n);
            n++;
        }
    }

    for (size_t i = 0; i < bs.size(); ++i) {
        // Convert to UTF-8 string
        unsigned char b = bs[i];
        unsigned int c = cs[i];

        std::string byte_str;
        if (b < 128) {
            byte_str = static_cast<char>(b);
        } else {
            byte_str = static_cast<char>(0xC0 | (b >> 6));
            byte_str += static_cast<char>(0x80 | (b & 0x3F));
        }

        std::string unicode_str;
        if (c < 128) {
            unicode_str = static_cast<char>(c);
        } else if (c < 2048) {
            unicode_str = static_cast<char>(0xC0 | (c >> 6));
            unicode_str += static_cast<char>(0x80 | (c & 0x3F));
        } else {
            unicode_str = static_cast<char>(0xE0 | (c >> 12));
            unicode_str += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
            unicode_str += static_cast<char>(0x80 | (c & 0x3F));
        }

        byte_encoder_[b] = unicode_str;
        byte_decoder_[unicode_str] = b;
    }
}

void BPETokenizer::load(const std::string& vocab_path, const std::string& merges_path) {
    init_byte_encoder();

    // Load vocab
    std::ifstream vf(vocab_path);
    std::string line;
    int id = 0;
    while (std::getline(vf, line)) {
        if (line.empty()) continue;
        vocab_[line] = id;
        inv_vocab_.push_back(line);
        id++;
    }

    // Load merges
    std::ifstream mf(merges_path);
    int rank = 0;
    while (std::getline(mf, line)) {
        if (line.empty() || line[0] == '#') continue;
        auto space = line.find(' ');
        if (space == std::string::npos) continue;
        std::string first = line.substr(0, space);
        std::string second = line.substr(space + 1);
        merges_.push_back({first, second});
        merge_ranks_[{first, second}] = rank++;
    }
}

void BPETokenizer::load_json(const std::string& path) {
    // Simplified JSON parser for HuggingFace tokenizer format
    // In production, use a proper JSON library
    init_byte_encoder();

    std::ifstream f(path);
    std::string content((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());

    // This is a simplified parser - for production, use nlohmann/json
    // For now, just set up a basic byte-level tokenizer
    for (int i = 0; i < 256; ++i) {
        std::string token = byte_encoder_[static_cast<unsigned char>(i)];
        vocab_[token] = i;
        inv_vocab_.push_back(token);
    }
}

std::vector<std::string> BPETokenizer::tokenize(const std::string& text) const {
    std::vector<std::string> tokens;

    // GPT-2 regex pattern for initial tokenization
    std::regex pattern(R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)");
    // Simplified: split on whitespace and punctuation
    std::string current;
    for (char c : text) {
        if (c == ' ' || c == '\n' || c == '\t' || c == '.' || c == ',' || c == '!' || c == '?') {
            if (!current.empty()) {
                tokens.push_back(current);
                current.clear();
            }
            if (c == ' ') {
                tokens.push_back("Ġ");  // GPT-2 space token
            } else {
                tokens.push_back(std::string(1, c));
            }
        } else {
            current += c;
        }
    }
    if (!current.empty()) tokens.push_back(current);

    return tokens;
}

int BPETokenizer::get_rank(const std::string& first, const std::string& second) const {
    auto it = merge_ranks_.find({first, second});
    return it != merge_ranks_.end() ? it->second : -1;
}

std::vector<std::string> BPETokenizer::bpe(const std::vector<std::string>& tokens) const {
    std::vector<std::string> result;

    for (const auto& token : tokens) {
        // Convert to byte-level tokens
        std::vector<std::string> word;
        for (unsigned char c : token) {
            auto it = byte_encoder_.find(c);
            if (it != byte_encoder_.end()) {
                word.push_back(it->second);
            }
        }

        if (word.size() <= 1) {
            result.insert(result.end(), word.begin(), word.end());
            continue;
        }

        // Apply BPE merges
        bool changed = true;
        while (changed && word.size() > 1) {
            changed = false;
            int best_rank = INT_MAX;
            int best_idx = -1;

            for (size_t i = 0; i < word.size() - 1; ++i) {
                int rank = get_rank(word[i], word[i + 1]);
                if (rank >= 0 && rank < best_rank) {
                    best_rank = rank;
                    best_idx = static_cast<int>(i);
                }
            }

            if (best_idx >= 0) {
                // Merge
                std::string merged = word[best_idx] + word[best_idx + 1];
                word.erase(word.begin() + best_idx + 1);
                word[best_idx] = merged;
                changed = true;
            }
        }

        result.insert(result.end(), word.begin(), word.end());
    }

    return result;
}

std::vector<int> BPETokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int> ids;
    if (add_bos) ids.push_back(bos_token_id_);

    auto tokens = tokenize(text);
    auto bpe_tokens = bpe(tokens);

    for (const auto& tok : bpe_tokens) {
        auto it = vocab_.find(tok);
        if (it != vocab_.end()) {
            ids.push_back(it->second);
        } else {
            // Unknown token: encode as bytes
            for (unsigned char c : tok) {
                auto byte_it = byte_encoder_.find(c);
                if (byte_it != byte_encoder_.end()) {
                    auto vit = vocab_.find(byte_it->second);
                    if (vit != vocab_.end()) {
                        ids.push_back(vit->second);
                    }
                }
            }
        }
    }

    return ids;
}

std::string BPETokenizer::decode_token(int id) const {
    if (id < 0 || id >= static_cast<int>(inv_vocab_.size())) return "";
    return inv_vocab_[id];
}

std::string BPETokenizer::decode(const std::vector<int>& ids) const {
    std::string result;
    for (int id : ids) {
        if (id == bos_token_id_ || id == eos_token_id_) continue;
        std::string token = decode_token(id);
        // Decode byte-level tokens
        for (size_t i = 0; i < token.size();) {
            if (token[i] == 'Ġ') {
                result += ' ';
                i += 2;  // Skip Ġ (2 bytes in UTF-8)
            } else {
                // Try byte decoder
                bool decoded = false;
                for (int len = 3; len >= 1 && i + len <= token.size(); --len) {
                    std::string sub = token.substr(i, len);
                    auto it = byte_decoder_.find(sub);
                    if (it != byte_decoder_.end()) {
                        result += static_cast<char>(it->second);
                        i += len;
                        decoded = true;
                        break;
                    }
                }
                if (!decoded) {
                    result += token[i];
                    i++;
                }
            }
        }
    }
    return result;
}

// ─── Simple Tokenizer ───────────────────────────────────────────────────────

void SimpleTokenizer::load_vocab(const std::string& path) {
    std::ifstream f(path);
    std::string line;
    int id = 0;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        vocab_[line] = id;
        inv_vocab_.push_back(line);
        id++;
    }
}

std::vector<int> SimpleTokenizer::encode(const std::string& text) const {
    std::vector<int> ids;
    for (char c : text) {
        std::string s(1, c);
        auto it = vocab_.find(s);
        if (it != vocab_.end()) {
            ids.push_back(it->second);
        } else {
            ids.push_back(static_cast<unsigned char>(c));
        }
    }
    return ids;
}

std::string SimpleTokenizer::decode(const std::vector<int>& ids) const {
    std::string result;
    for (int id : ids) {
        if (id >= 0 && id < static_cast<int>(inv_vocab_.size())) {
            result += inv_vocab_[id];
        } else if (id >= 0 && id < 256) {
            result += static_cast<char>(id);
        }
    }
    return result;
}

std::string SimpleTokenizer::decode_token(int id) const {
    if (id >= 0 && id < static_cast<int>(inv_vocab_.size())) {
        return inv_vocab_[id];
    }
    return "";
}

}  // namespace mini_infer
