"""
Inference : CAD JSON -> description texte
Usage:
  Base model only:  python infer.py --model Qwen/Qwen2.5-Coder-7B-Instruct --input ex.json
  With LoRA:        python infer.py --model Qwen/Qwen2.5-Coder-7B-Instruct --lora output/cadmium-reversed/checkpoint-400 --input ex.json
"""
import argparse, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "You are a CAD description assistant. Given a JSON-based CAD construction "
    "sequence describing a 3D object's design history (sketches, extrusions, etc.), "
    "generate a concise, natural-sounding, geometrically precise description of "
    "the 3D object in plain English."
)

def run(model_id, lora_path, input_file):
    print(f"Chargement du modele : {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    if lora_path:
        from peft import PeftModel
        print(f"Chargement du LoRA : {lora_path}")
        model = PeftModel.from_pretrained(model, lora_path)

    model.eval()

    # ── Lire le JSON CAD ───────────────────────────────────────────
    with open(input_file, "r") as f:
        cad_json = f.read().strip()

    if not cad_json:
        print("ERREUR : le fichier d'entree est vide !")
        return

    # ── Formatter le prompt ────────────────────────────────────────
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"Describe this CAD object:\n\n{cad_json}"},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # ── Générer ────────────────────────────────────────────────────
    print("\nGeneration en cours...\n")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.3,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
        )

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    print("=" * 60)
    print("DESCRIPTION GENEREE :")
    print("=" * 60)
    print(response)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--lora", default=None, help="Chemin vers un adaptateur LoRA (optionnel)")
    parser.add_argument("--input", default="ex.json")
    args = parser.parse_args()
    run(args.model, args.lora, args.input)
