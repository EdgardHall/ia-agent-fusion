# ── Cellule 2 : téléchargement + entraînement ─────────────────────
import os, sys, types
os.environ["WANDB_DISABLED"] = "true"
os.environ["WANDB_MODE"] = "disabled"

# Neutralise le wandb cassé avant que trl l'importe
import importlib, importlib.util

def _make_fake(name):
    m = types.ModuleType(name)
    spec = importlib.util.spec_from_loader(name, loader=None)
    m.__spec__ = spec
    m.__loader__ = None
    m.__package__ = name
    m.__path__ = []
    return m

_fake = _make_fake("wandb")
_fake.init = lambda **kw: None
_fake.log = lambda *a, **kw: None
_fake.finish = lambda: None
sys.modules["wandb"] = _fake
for _sub in ["proto", "proto.wandb_telemetry_pb2", "sdk", "sdk.lib",
             "sdk.lib.runid", "errors", "integration_utils",
             "integration_utils.comet"]:
    _m = _make_fake(f"wandb.{_sub}")
    sys.modules[f"wandb.{_sub}"] = _m
sys.modules["wandb.proto.wandb_telemetry_pb2"].Imports = None

from functools import partial
import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from peft import LoraConfig, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer

# ── Modèle ────────────────────────────────────────────────────────
MODEL_DIR = "Qwen2.5-Coder-7B-Instruct"
if not os.path.exists(MODEL_DIR):
    print("Telechargement du modele (~15 GB)...")
    snapshot_download(repo_id="Qwen/Qwen2.5-Coder-7B-Instruct",
                      local_dir=MODEL_DIR, local_dir_use_symlinks=False)
    print("Modele telecharge.")

# ── Config ────────────────────────────────────────────────────────
OUTPUT_DIR = "./output/cadmium-reversed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SYSTEM_PROMPT = (
    "You are a CAD description assistant. Given a JSON-based CAD construction "
    "sequence describing a 3D object's design history (sketches, extrusions, etc.), "
    "generate a concise, natural-sounding, geometrically precise description of "
    "the 3D object in plain English."
)

# ── Tokenizer ─────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ── Dataset ───────────────────────────────────────────────────────
dataset = load_dataset("chandar-lab/CADmium-ds")

def discover_columns(ds):
    text_col = json_col = None
    for col in ds.column_names:
        c = col.lower()
        if any(k in c for k in ["description", "text", "prompt", "caption"]):
            text_col = col
        elif any(k in c for k in ["json", "cad", "sequence", "output", "code"]):
            json_col = col
    if not text_col or not json_col:
        sample = ds[0]
        for col in ds.column_names:
            val = str(sample[col])
            if not text_col and len(val) > 50 and "{" not in val[:20]:
                text_col = col
            elif not json_col and ("{" in val[:50] or "[" in val[:50]):
                json_col = col
    print(f"Colonnes : text='{text_col}'  json='{json_col}'")
    return text_col, json_col

def format_example(example, text_col, json_col):
    cad, desc = example[json_col], example[text_col]
    if not cad or not desc:
        return {"text": ""}
    messages = [
        {"role": "system",    "content": SYSTEM_PROMPT},
        {"role": "user",      "content": f"Describe this CAD object:\n\n{cad}"},
        {"role": "assistant", "content": desc},
    ]
    return {"text": tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False)}

text_col, json_col = discover_columns(dataset["train"])
fmt = partial(format_example, text_col=text_col, json_col=json_col)

train_ds = dataset["train"].map(fmt, num_proc=2).filter(lambda x: len(x["text"]) > 0)
eval_ds = None
for split in ("validation", "test"):
    if split in dataset:
        eval_ds = dataset[split].map(fmt, num_proc=2).filter(lambda x: len(x["text"]) > 0)
        break

print(f"Train: {len(train_ds)}  |  Eval: {len(eval_ds) if eval_ds else 0}")

# ── Modèle + chargement LoRA depuis checkpoint ───────────────────
# Mets ici le chemin vers tes fichiers LoRA uploadés sur Colab
LORA_CHECKPOINT = "./model_7b_millieu_o.22"  # adapter_model.safetensors + adapter_config.json

model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, torch_dtype=torch.bfloat16, trust_remote_code=True)
model.config.use_cache = False

# ── LoRA ──────────────────────────────────────────────────────────
lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=32, lora_alpha=64, lora_dropout=0.05,
    target_modules="all-linear", bias="none",
)

# Charger les poids LoRA du checkpoint si disponible
if os.path.exists(LORA_CHECKPOINT):
    from peft import PeftModel
    print(f"Chargement des poids LoRA depuis {LORA_CHECKPOINT}")
    model = PeftModel.from_pretrained(model, LORA_CHECKPOINT)
    model = model.merge_and_unload()  # fusionne LoRA dans le modèle de base
    print("Poids LoRA charges et fusionnes. On repart avec un nouveau LoRA par-dessus.")
else:
    print("Pas de checkpoint LoRA trouve, training from scratch")

# ── Training ──────────────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=5e-5,            # LR conservateur pour stabilité
    max_grad_norm=1.0,             # gradient clipping anti-explosion
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    bf16=True,
    fp16=False,
    logging_steps=10,
    save_steps=200,
    eval_strategy="no",
    save_total_limit=3,
    weight_decay=0.01,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    dataloader_num_workers=2,
    report_to="none",
    seed=42,
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    peft_config=lora_cfg,
    processing_class=tokenizer,
)

print("Lancement de l'entrainement...")
trainer.train()

final_path = os.path.join(OUTPUT_DIR, "final")
trainer.save_model(final_path)
tokenizer.save_pretrained(final_path)
print(f"Modele sauvegarde dans {final_path}")
