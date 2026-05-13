#!/usr/bin/env python3
"""
Export GPT-2 weights from HuggingFace Transformers to mini-infer binary format.

Usage:
    pip install transformers torch
    python export_gpt2.py --model gpt2 --output models/gpt2.bin

Binary format per tensor:
    [4B: name_len][name_bytes][4B: ndim][ndim*4B: shape][data: float32]
"""

import argparse
import struct
import sys

try:
    import torch
    from transformers import GPT2LMHeadModel
except ImportError:
    print("Error: Install dependencies first:")
    print("  pip install transformers torch")
    sys.exit(1)


def export_model(model_name: str, output_path: str):
    print(f"Loading model: {model_name}")
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.eval()

    print(f"Exporting to: {output_path}")

    # Map HuggingFace names to our names
    name_map = {
        "transformer.wte.weight": "wte.weight",
        "transformer.wpe.weight": "wpe.weight",
        "transformer.ln_f.weight": "ln_f.weight",
        "transformer.ln_f.bias": "ln_f.bias",
    }

    # Rename layer weights
    for name, param in model.named_parameters():
        if name in name_map:
            continue
        # h.0.attn.c_attn.weight -> h.0.attn.q_proj.weight etc.
        if "c_attn" in name:
            # GPT-2 uses combined QKV, need to split
            pass
        elif "c_proj" in name:
            new_name = name.replace("c_proj", "out_proj")
            name_map[name] = new_name
        elif "c_fc" in name:
            if "c_fc" in name and name.endswith("c_fc.weight"):
                new_name = name.replace("c_fc", "fc1")
                name_map[name] = new_name
            elif "c_fc" in name and name.endswith("c_fc.bias"):
                new_name = name.replace("c_fc", "fc1")
                name_map[name] = new_name
        elif "ln_1" in name:
            new_name = name.replace("ln_1", "ln1")
            name_map[name] = new_name
        elif "ln_2" in name:
            new_name = name.replace("ln_2", "ln2")
            name_map[name] = new_name

    with open(output_path, "wb") as f:
        count = 0

        for name, param in model.named_parameters():
            data = param.detach().float().numpy()

            # Handle combined QKV weights (split into Q, K, V)
            if "c_attn" in name:
                # Shape: (d_model, 3*d_model) or (3*d_model,)
                if data.ndim == 2:
                    d = data.shape[0]
                    q = data[:, :d]
                    k = data[:, d:2*d]
                    v = data[:, 2*d:]
                else:
                    d = data.shape[0] // 3
                    q = data[:d]
                    k = data[d:2*d]
                    v = data[2*d:]

                base = name.replace("c_attn", "")
                for suffix, arr in [("q_proj", q), ("k_proj", k), ("v_proj", v)]:
                    write_tensor(f, name_map.get(name, name).replace("c_attn", suffix), arr)
                    count += 1
                continue

            # Rename if needed
            out_name = name_map.get(name, name)

            # GPT-2 fc2 is actually (d_model, d_ff), we need (d_ff, d_model)
            if "fc2" in out_name or "out_proj" in out_name:
                if data.ndim == 2:
                    data = data.T

            write_tensor(f, out_name, data)
            count += 1

    print(f"Done. Exported {count} tensors.")


def write_tensor(f, name: str, data):
    name_bytes = name.encode("utf-8")
    f.write(struct.pack("I", len(name_bytes)))
    f.write(name_bytes)

    ndim = len(data.shape)
    f.write(struct.pack("I", ndim))
    for dim in data.shape:
        f.write(struct.pack("i", dim))

    f.write(data.astype("float32").tobytes())


def main():
    parser = argparse.ArgumentParser(description="Export GPT-2 to mini-infer format")
    parser.add_argument("--model", default="gpt2", help="HuggingFace model name")
    parser.add_argument("--output", default="models/gpt2.bin", help="Output path")
    args = parser.parse_args()

    export_model(args.model, args.output)


if __name__ == "__main__":
    main()
