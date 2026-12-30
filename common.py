"""Fonctions partagées : données, tokenisation, chargement du modèle."""
import json
import os
from pathlib import Path

# transformers 5.27 télécharge des noyaux optimisés qui exigent triton (absent sous Windows)
os.environ["USE_HUB_KERNELS"] = "NO"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import config


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def prompt_text(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode(tok, messages, max_length=config.MAX_LENGTH):
    """Tokenise une conversation. La perte ne porte que sur la dernière réponse.

    Renvoie None si la réponse ne tient pas dans max_length."""
    full = tok.apply_chat_template(messages, tokenize=False)
    prompt = prompt_text(tok, messages[:-1])
    ids = tok(full, add_special_tokens=False)["input_ids"][:max_length]
    n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
    if n_prompt >= len(ids):
        return None
    return {"input_ids": ids, "labels": [-100] * n_prompt + ids[n_prompt:]}


def encode_all(tok, rows, max_length=config.MAX_LENGTH):
    return [e for e in (encode(tok, r["messages"], max_length) for r in rows) if e]


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        width = max(len(x["input_ids"]) for x in batch)

        def pad(seq, value):
            return seq + [value] * (width - len(seq))

        return {
            "input_ids": torch.tensor([pad(x["input_ids"], self.pad_id) for x in batch]),
            "labels": torch.tensor([pad(x["labels"], -100) for x in batch]),
            "attention_mask": torch.tensor([pad([1] * len(x["input_ids"]), 0) for x in batch]),
        }


def load_model(name):
    """4 bits sur GPU NVIDIA, sinon CPU (pour les tests uniquement)."""
    if torch.cuda.is_available():
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        return AutoModelForCausalLM.from_pretrained(
            name, quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16
        )
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)


@torch.no_grad()
def generate(model, tok, messages, max_new_tokens=config.MAX_NEW_TOKENS):
    enc = tok(prompt_text(tok, messages), return_tensors="pt", add_special_tokens=False)
    enc = {k: v.to(model.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
    out = model.generate(
        **enc, max_new_tokens=max_new_tokens, do_sample=False,
        pad_token_id=tok.pad_token_id, repetition_penalty=1.1,
    )
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
