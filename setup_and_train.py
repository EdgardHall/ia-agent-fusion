import os
import subprocess
import sys
import yaml

# ── 1. Download model if needed ──────────────────────────────────
MODEL_DIR = "Qwen2.5-Coder-14B-Instruct"
if not os.path.exists(MODEL_DIR):
    print("Telechargement du modele...")
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id="Qwen/Qwen2.5-Coder-14B-Instruct",
        local_dir=MODEL_DIR,
        local_dir_use_symlinks=False,
    )
    print("Modele telecharge.")
else:
    print(f"Modele deja present dans {MODEL_DIR}/")

# ── 2. Point config.yaml to local model ──────────────────────────
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

cfg["model_name"] = MODEL_DIR
os.makedirs(cfg.get("output_dir", "./output/cadmium-reversed"), exist_ok=True)

with open("config.yaml", "w") as f:
    yaml.dump(cfg, f, default_flow_style=False)

# ── 3. Train ──────────────────────────────────────────────────────
print("Lancement de l'entrainement...")
result = subprocess.run([sys.executable, "train.py", "--config", "config.yaml"])
sys.exit(result.returncode)
