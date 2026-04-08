import os
import time
import math
import argparse
import torch
from transformers.trainer_utils import get_last_checkpoint
from datasets import load_dataset, load_from_disk
from transformers import (
    PreTrainedTokenizerFast,
    Qwen3_5TextConfig,
    Qwen3_5ForCausalLM,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    default_data_collator,
)
from config import MODEL_CONFIG, TRAINING_HYPERPARAMS

TOKENIZER_PATH = "./.cache/malayalam_tokenizer"
BLOCK_SIZE = 2048
TIME_LIMIT_SEC = 300


class TimeLimitCallback(TrainerCallback):
    def __init__(self, time_limit_seconds):
        self.time_limit_seconds = time_limit_seconds
        self.start_time = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if time.time() - self.start_time >= self.time_limit_seconds:
            control.should_training_stop = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="Run 5-min tuning sprint without saving")
    args = parser.parse_args()

    t_start = time.time()
    if not os.path.exists(TOKENIZER_PATH):
        raise FileNotFoundError("Run prepare.py first!")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(TOKENIZER_PATH)

    head_dim = MODEL_CONFIG["hidden_size"] // MODEL_CONFIG["num_attention_heads"]

    config = Qwen3_5TextConfig(
        vocab_size=len(tokenizer),
        head_dim=head_dim,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        rope_parameters={"rope_theta": MODEL_CONFIG.pop("rope_theta", 10000000.0)},
        **MODEL_CONFIG,
    )
    config._attn_implementation = "sdpa"

    model = Qwen3_5ForCausalLM(config)

    CACHE_PATH = "./.cache/ml_wiki_packed_q35" + ("_tune" if args.tune else "")

    def tokenize_and_pack(examples):
        outputs = tokenizer(examples["text"], add_special_tokens=True)
        concatenated_ids = [item for sublist in outputs["input_ids"] for item in sublist]
        total_length = (len(concatenated_ids) // BLOCK_SIZE) * BLOCK_SIZE
        return {
            "input_ids": [concatenated_ids[i : i + BLOCK_SIZE] for i in range(0, total_length, BLOCK_SIZE)],
            "labels": [concatenated_ids[i : i + BLOCK_SIZE] for i in range(0, total_length, BLOCK_SIZE)],
        }

    if os.path.exists(CACHE_PATH):
        tokenized_datasets = load_from_disk(CACHE_PATH)
    else:
        dataset = load_dataset("wikimedia/wikipedia", "20231101.ml", split="train")

        if args.tune:
            dataset = dataset.train_test_split(test_size=0.05, seed=42)

        tokenized_datasets = dataset.map(
            tokenize_and_pack, batched=True, num_proc=4, remove_columns=["id", "url", "title", "text"], desc="Packing tokens for Qwen 3.5"
        )
        tokenized_datasets.save_to_disk(CACHE_PATH)

    # 1. Base static training arguments
    training_args_dict = dict(
        output_dir="./.cache/qwen35-ml-checkpoints",
        gradient_checkpointing=True,
        bf16=True,
        tf32=True,
        torch_compile=False,
        optim="adamw_torch_fused",
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        max_grad_norm=1.0,
        logging_steps=10,
        report_to="none",
    )

    # 2. Inject AI-Tuned Hyperparameters
    training_args_dict.update(TRAINING_HYPERPARAMS)

    # 3. Apply Mode-Specific Args (Tune vs Full Train)
    if args.tune:
        training_args_dict.update(
            {
                "max_steps": 100000,
                "save_strategy": "no",
                "per_device_eval_batch_size": TRAINING_HYPERPARAMS.get("per_device_train_batch_size", 8),
            }
        )
        callbacks = [TimeLimitCallback(TIME_LIMIT_SEC)]
        train_data = tokenized_datasets["train"]
        eval_data = tokenized_datasets["test"]
    else:
        training_args_dict.update(
            {
                "num_train_epochs": 2,
                "save_steps": 500,
                "save_total_limit": 2,
            }
        )
        callbacks = []
        train_data = tokenized_datasets
        eval_data = None

    training_args = TrainingArguments(**training_args_dict)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        data_collator=default_data_collator,
        callbacks=callbacks,
    )

    if args.tune:
        print(f"--- STARTING {TIME_LIMIT_SEC}-SECOND TUNING SPRINT ---")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        train_result = trainer.train()

        print("Evaluating model...")
        metrics = trainer.evaluate()
        val_loss = metrics.get("eval_loss", float("inf"))
        test_ids = tokenized_datasets["test"]["input_ids"]
        test_bytes = sum(len(tokenizer.decode(seq).encode("utf-8")) for seq in test_ids)
        val_bpb = (val_loss / math.log(2)) * ((len(test_ids) * BLOCK_SIZE) / test_bytes) if test_bytes > 0 else float("inf")

        print("\n=== TUNING RESULTS ===")
        print(f"val_bpb:          {val_bpb:.6f}")
        print(f"training_seconds: {train_result.metrics.get('train_runtime', time.time() - t_start):.1f}")
        print(f"peak_vram_mb:     {torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0:.1f}")

    else:
        print("--- STARTING FULL TRAINING ---")
        checkpoint = get_last_checkpoint("./.cache/qwen35-ml-checkpoints")
        if checkpoint:
            print(f"Resuming from checkpoint: {checkpoint}")

        trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model("./.cache/qwen35-ml-final")
        tokenizer.save_pretrained("./.cache/qwen35-ml-final")
        print("Done! Model saved.")


if __name__ == "__main__":
    main()
