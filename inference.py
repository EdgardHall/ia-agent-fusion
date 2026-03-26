"""
Inference script for the reversed CADmium model.
Given a CAD JSON sequence, generates a text description.
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

SYSTEM_PROMPT = (
    "You are a CAD description assistant. Given a JSON-based CAD construction "
    "sequence describing a 3D object's design history (sketches, extrusions, etc.), "
    "generate a concise, natural-sounding, geometrically precise description of "
    "the 3D object in plain English. The description should be human-like, clear, "
    "and contain sufficient geometric detail to uniquely identify the object."
)


def load_model(model_path: str, base_model: str = "Qwen/Qwen2.5-Coder-7B-Instruct"):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, model_path)
    model.eval()
    return model, tokenizer


def generate_description(model, tokenizer, cad_json: str, max_new_tokens: int = 512):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Describe the following 3D CAD object based on its construction sequence:\n\n"
                f"{cad_json}"
            ),
        },
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy decoding as in paper
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description="CADmium Reversed Inference")
    parser.add_argument("--model_path", type=str, required=True, help="Path to fine-tuned LoRA model")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--cad_json", type=str, default=None, help="CAD JSON string to describe")
    parser.add_argument("--cad_file", type=str, default=None, help="Path to a file containing CAD JSON")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    args = parser.parse_args()

    model, tokenizer = load_model(args.model_path, args.base_model)

    if args.cad_file:
        with open(args.cad_file, "r") as f:
            cad_json = f.read()
    elif args.cad_json:
        cad_json = args.cad_json
    else:
        print("Enter CAD JSON (end with empty line):")
        lines = []
        while True:
            line = input()
            if line == "":
                break
            lines.append(line)
        cad_json = "\n".join(lines)

    description = generate_description(model, tokenizer, cad_json, args.max_new_tokens)
    print("\n=== Generated Description ===")
    print(description)


if __name__ == "__main__":
    main()
