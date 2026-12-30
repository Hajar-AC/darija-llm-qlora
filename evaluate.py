"""Évalue le modèle de base, ou le modèle avec son adaptateur, sur le jeu de test."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from sacrebleu.metrics import BLEU, CHRF

import config
from common import encode_all, generate, load_model, load_tokenizer, read_jsonl


def arabic_ratio(text):
    letters = [c for c in text if c.isalpha()]
    return sum("\u0600" <= c <= "\u06ff" for c in letters) / len(letters) if letters else 0.0


@torch.no_grad()
def perplexity(model, examples):
    total, count = 0.0, 0
    for ex in examples:
        ids = torch.tensor([ex["input_ids"]], device=model.device)
        labels = torch.tensor([ex["labels"]], device=model.device)
        n = int((labels[0, 1:] != -100).sum())
        if n:
            total += model(input_ids=ids, labels=labels).loss.item() * n
            count += n
    return math.exp(total / count)


def scores(preds, refs):
    return {
        "n": len(preds),
        "chrF": round(CHRF().corpus_score(preds, [refs]).score, 2),
        "BLEU": round(BLEU().corpus_score(preds, [refs]).score, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", help="dossier de l'adaptateur (sinon modèle de base)")
    parser.add_argument("--name", help="nom du fichier de résultats")
    parser.add_argument("--model", default=config.MODEL_NAME)
    parser.add_argument("--data", default=config.DATA_DIR)
    parser.add_argument("--results", default="results")
    parser.add_argument("--limit", type=int, help="nombre d'exemples générés")
    args = parser.parse_args()

    name = args.name or ("after" if args.adapter else "before")
    tok = load_tokenizer(args.model)
    model = load_model(args.model)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    test = read_jsonl(f"{args.data}/test.jsonl")
    ppl = perplexity(model, encode_all(tok, test[:config.EVAL_LOSS_SAMPLES]))

    sample = test[:args.limit or config.EVAL_GEN_SAMPLES]
    outputs, groups = [], defaultdict(lambda: ([], []))
    for i, row in enumerate(sample, 1):
        pred = generate(model, tok, row["messages"][:-1])
        ref = row["messages"][-1]["content"]
        outputs.append({
            "messages": row["messages"][:-1], "reference": ref,
            "prediction": pred, "direction": row["direction"],
        })
        groups[row["direction"]][0].append(pred)
        groups[row["direction"]][1].append(ref)
        if i % 20 == 0:
            print(f"{i}/{len(sample)}")

    preds = [o["prediction"] for o in outputs]
    report = {
        "perplexity": round(ppl, 2),
        "global": scores(preds, [o["reference"] for o in outputs]),
        "arabic_script_ratio": round(sum(map(arabic_ratio, preds)) / len(preds), 3),
        "by_direction": {d: scores(*g) for d, g in sorted(groups.items())},
    }
    Path(args.results).mkdir(exist_ok=True)
    for suffix, content in (("metrics", report), ("outputs", outputs)):
        with open(f"{args.results}/{name}_{suffix}.json", "w", encoding="utf-8") as f:
            json.dump(content, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
