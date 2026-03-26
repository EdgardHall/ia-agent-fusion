# ── Cellule 1 : installer (puis Runtime > Restart session) ────────
import subprocess, sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
    "transformers", "peft", "trl", "datasets",
    "accelerate", "bitsandbytes", "wandb",
    "huggingface_hub", "sentencepiece", "protobuf"], check=True)

print("Installation terminee. Fais Runtime > Restart session puis lance la cellule 2.")
