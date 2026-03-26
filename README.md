# CADmium Reversed: CAD JSON → Text Description

Training pipeline based on [CADmium (arXiv:2507.09792)](https://arxiv.org/abs/2507.09792), but with **input and output reversed**:

| | Original (paper) | This project (reversed) |
|---|---|---|
| **Input** | Text description | JSON CAD sequence |
| **Output** | JSON CAD sequence | Text description |

## Method

Follows the exact training recipe from the paper:
- **Model**: Qwen2.5-Coder-7B-Instruct (configurable to 1.5B / 3B / 14B)
- **Fine-tuning**: LoRA (rank=64, alpha=32) on all linear layers
- **Optimizer**: AdamW (β₁=0.9, β₂=0.999, ε=1e-8)
- **Schedule**: Cosine LR decay, peak 2e-4, 100 warmup steps
- **Precision**: fp16 mixed precision
- **Batch size**: 16 effective (2 × 8 gradient accumulation)
- **Epochs**: 4
- **Dataset**: [chandar-lab/CADmium-ds](https://huggingface.co/datasets/chandar-lab/CADmium-ds) (135k samples)

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train (single GPU)
python train.py --config config.yaml

# Train (multi-GPU with accelerate)
accelerate launch --num_processes=4 train.py --config config.yaml
```

## Inference

```bash
python inference.py \
  --model_path ./output/cadmium-reversed/final \
  --cad_file example.json
```

## Configuration

Edit `config.yaml` to change:
- Model size (`Qwen/Qwen2.5-Coder-1.5B-Instruct`, `3B`, `7B`, `14B`)
- Batch size, learning rate, epochs
- LoRA parameters
- Output directory
- WandB logging (`report_to: "none"` to disable)

## Project Structure

```
fusion/
├── config.yaml       # Training hyperparameters
├── train.py          # Main training script
├── inference.py      # Inference/generation script
├── run_train.sh      # Launch script
├── requirements.txt  # Python dependencies
└── README.md
```
