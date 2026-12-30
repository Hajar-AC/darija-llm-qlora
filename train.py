"""Fine-tuning QLoRA."""
import argparse
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

import config
from common import Collator, encode_all, load_model, load_tokenizer, read_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="test de 20 étapes")
    parser.add_argument("--resume", action="store_true", help="reprendre après un arrêt")
    parser.add_argument("--model", default=config.MODEL_NAME)
    parser.add_argument("--data", default=config.DATA_DIR)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    set_seed(config.SEED)
    out = args.out or ("outputs/quick" if args.quick else config.ADAPTER_DIR)
    tok = load_tokenizer(args.model)

    train_rows = read_jsonl(f"{args.data}/train.jsonl")
    val_rows = read_jsonl(f"{args.data}/val.jsonl")
    if args.quick:
        train_rows, val_rows = train_rows[:400], val_rows[:40]
    train_set = encode_all(tok, train_rows)
    val_set = encode_all(tok, val_rows)
    print(f"Exemples : {len(train_set)} train, {len(val_set)} val")

    model = load_model(args.model)
    gpu = torch.cuda.is_available()
    if gpu:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=config.LORA_R, lora_alpha=config.LORA_ALPHA, lora_dropout=config.LORA_DROPOUT,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()

    full_steps = config.TRAIN_SIZE * config.EPOCHS // (config.BATCH_SIZE * config.GRAD_ACCUM)
    training_args = TrainingArguments(
        output_dir=out,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRAD_ACCUM,
        num_train_epochs=config.EPOCHS,
        max_steps=20 if args.quick else -1,
        learning_rate=config.LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_steps=2 if args.quick else 50,
        logging_steps=5 if args.quick else 25,
        eval_strategy="no" if args.quick else "steps",
        eval_steps=200,
        save_strategy="no" if args.quick else "steps",
        save_steps=200,
        save_total_limit=2,
        bf16=gpu,
        use_cpu=not gpu,
        dataloader_num_workers=0,
        report_to="none",
        label_names=["labels"],
        seed=config.SEED,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_set,
        eval_dataset=val_set, data_collator=Collator(tok.pad_token_id),
    )

    checkpoint = None
    if args.resume and Path(out).exists():
        checkpoint = get_last_checkpoint(out)
        print("Reprise depuis :", checkpoint)

    start = time.time()
    trainer.train(resume_from_checkpoint=checkpoint)
    elapsed = time.time() - start

    model.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"\nAdaptateur enregistré dans {out}")
    if gpu:
        print(f"Mémoire GPU maximale : {torch.cuda.max_memory_allocated() / 1e9:.1f} Go")
    if args.quick:
        hours = elapsed / trainer.state.global_step * full_steps / 3600
        print(f"Estimation grossière de l'entraînement complet : {hours:.1f} h ({full_steps} étapes)")


if __name__ == "__main__":
    main()
