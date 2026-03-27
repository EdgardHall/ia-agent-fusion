"""
CADmium Reversed Training: JSON CAD Sequence -> Text Description
Based on: "CADmium: Fine-Tuning Code Language Models for Text-Driven Sequential CAD Design"
(https://arxiv.org/abs/2507.09792)

Original paper: text description -> CAD JSON sequence
This script: CAD JSON sequence -> text description (REVERSED)

Training method from the paper:
- Qwen2.5-Coder with LoRA (rank=64, alpha=32) on all linear layers
- AdamW, cosine LR schedule, peak LR=2e-4, 100 warmup steps
- fp16 mixed precision, effective batch size 16, 4 epochs
- Loss computed on assistant response tokens only
"""

import os
import yaml
import argparse
import logging
from functools import partial

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
)
from peft import LoraConfig, TaskType
from trl import SFTTrainer, SFTConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# System prompt for the REVERSED task (CAD -> Text)
# ──────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a CAD description assistant. Given a JSON-based CAD construction "
    "sequence describing a 3D object's design history (sketches, extrusions, etc.), "
    "generate a concise, natural-sounding, geometrically precise description of "
    "the 3D object in plain English. The description should be human-like, clear, "
    "and contain sufficient geometric detail to uniquely identify the object."
)


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def discover_columns(dataset):
    """Auto-discover which columns contain the text description and JSON CAD sequence."""
    columns = dataset.column_names
    logger.info(f"Dataset columns: {columns}")

    # Try common column name patterns
    text_col = None
    json_col = None

    for col in columns:
        col_lower = col.lower()
        # Look for description/text/prompt column
        if any(kw in col_lower for kw in ["description", "text", "prompt", "annotation", "caption"]):
            text_col = col
        # Look for JSON/CAD/sequence column
        elif any(kw in col_lower for kw in ["json", "cad", "sequence", "output", "code", "target"]):
            json_col = col

    # If we only found one or none, use heuristics on remaining columns
    remaining = [c for c in columns if c not in (text_col, json_col)]

    if text_col is None or json_col is None:
        # Sample a row to inspect
        sample = dataset[0]
        for col in remaining:
            val = str(sample[col])
            if text_col is None and len(val) > 50 and "{" not in val[:20]:
                text_col = col
            elif json_col is None and ("{" in val[:50] or "[" in val[:50]):
                json_col = col

    # Last resort: if exactly 2 string columns, assume first=json, second=text or vice versa
    if text_col is None or json_col is None:
        string_cols = []
        sample = dataset[0]
        for col in columns:
            if isinstance(sample[col], str) and len(sample[col]) > 20:
                string_cols.append(col)
        if len(string_cols) == 2:
            # The one containing JSON-like content is the cad column
            for col in string_cols:
                val = str(sample[col])
                if "{" in val[:100] or "sketch" in val.lower()[:200]:
                    json_col = col
                else:
                    text_col = col

    if text_col is None or json_col is None:
        raise ValueError(
            f"Could not auto-detect columns. Found text_col={text_col}, json_col={json_col}. "
            f"Available columns: {columns}. Please set --text_column and --json_column manually."
        )

    logger.info(f"Detected text column: '{text_col}', JSON/CAD column: '{json_col}'")
    return text_col, json_col


def format_chat_reversed(example, text_col, json_col, tokenizer):
    """
    Format a single example as a chat conversation with REVERSED input/output.

    Original (paper):  user=text_description -> assistant=cad_json
    Reversed (ours):   user=cad_json         -> assistant=text_description
    """
    cad_json = example[json_col]
    text_desc = example[text_col]

    if not cad_json or not text_desc:
        return {"text": ""}

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Describe the following 3D CAD object based on its construction sequence:\n\n"
                f"{cad_json}"
            ),
        },
        {"role": "assistant", "content": text_desc},
    ]

    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": formatted}


def main():
    parser = argparse.ArgumentParser(description="CADmium Reversed Training")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config YAML")
    parser.add_argument("--text_column", type=str, default=None, help="Name of the text description column")
    parser.add_argument("--json_column", type=str, default=None, help="Name of the JSON CAD sequence column")
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    # ── Load config ──
    cfg = load_config(args.config)
    logger.info(f"Config: {cfg}")

    # ── Load tokenizer ──
    model_name = cfg["model_name"]
    logger.info(f"Loading tokenizer from {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Load dataset ──
    logger.info(f"Loading dataset: {cfg['dataset_name']}")
    dataset = load_dataset(cfg["dataset_name"])

    # Determine column names
    train_split = dataset["train"]
    if args.text_column and args.json_column:
        text_col, json_col = args.text_column, args.json_column
    else:
        text_col, json_col = discover_columns(train_split)

    # ── Format dataset with reversed I/O ──
    logger.info("Formatting dataset with REVERSED input/output (CAD JSON -> Text Description)")

    format_fn = partial(format_chat_reversed, text_col=text_col, json_col=json_col, tokenizer=tokenizer)

    train_dataset = train_split.map(format_fn, num_proc=os.cpu_count(), desc="Formatting train")
    train_dataset = train_dataset.filter(lambda x: len(x["text"]) > 0)

    eval_dataset = None
    if "validation" in dataset:
        eval_dataset = dataset["validation"].map(format_fn, num_proc=os.cpu_count(), desc="Formatting val")
        eval_dataset = eval_dataset.filter(lambda x: len(x["text"]) > 0)
    elif "test" in dataset:
        eval_dataset = dataset["test"].map(format_fn, num_proc=os.cpu_count(), desc="Formatting test")
        eval_dataset = eval_dataset.filter(lambda x: len(x["text"]) > 0)

    logger.info(f"Train samples: {len(train_dataset)}")
    if eval_dataset:
        logger.info(f"Eval samples: {len(eval_dataset)}")

    # Print a sample
    logger.info(f"Sample formatted text:\n{train_dataset[0]['text'][:1000]}...")

    # ── Load model ──
    logger.info(f"Loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if cfg.get("fp16") else torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa" if torch.cuda.is_available() else None,
    )
    model.config.use_cache = False  # required for gradient checkpointing

    # ── LoRA config (paper: rank=64, alpha=32, all linear layers) ──
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.get("lora_rank", 64),
        lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        target_modules=cfg.get("lora_target_modules", "all-linear"),
        bias="none",
    )
    logger.info(f"LoRA config: rank={lora_config.r}, alpha={lora_config.lora_alpha}")

    # ── Training arguments ──
    output_dir = cfg.get("output_dir", "./output/cadmium-reversed")
    report_to = cfg.get("report_to", "none")

    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=cfg.get("num_train_epochs", 4),
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 2),
        per_device_eval_batch_size=cfg.get("per_device_eval_batch_size", 2),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 8),
        learning_rate=cfg.get("learning_rate", 2e-4),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_steps=cfg.get("warmup_steps", 100),
        weight_decay=cfg.get("weight_decay", 0.0),
        max_grad_norm=cfg.get("max_grad_norm", 1.0),
        fp16=cfg.get("fp16", False),
        bf16=cfg.get("bf16", True),
        adam_beta1=cfg.get("adam_beta1", 0.9),
        adam_beta2=cfg.get("adam_beta2", 0.999),
        adam_epsilon=cfg.get("adam_epsilon", 1e-8),
        logging_steps=cfg.get("logging_steps", 10),
        save_steps=cfg.get("save_steps", 500),
        eval_steps=cfg.get("eval_steps", 500) if eval_dataset else None,
        eval_strategy="steps" if eval_dataset else "no",
        save_total_limit=cfg.get("save_total_limit", 3),
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to=report_to,
        seed=cfg.get("seed", 42),
        max_length=cfg.get("max_seq_length", 4096),
        dataset_text_field="text",
        packing=False,
        remove_unused_columns=True,
    )

    # ── Trainer ──
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    # ── Train ──
    logger.info("Starting training...")
    if args.resume_from_checkpoint:
        logger.info(f"Resuming from checkpoint: {args.resume_from_checkpoint}")
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    else:
        trainer.train()

    # ── Save final model ──
    final_path = os.path.join(output_dir, "final")
    logger.info(f"Saving final model to {final_path}")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)

    logger.info("Training complete!")


if __name__ == "__main__":
    main()
