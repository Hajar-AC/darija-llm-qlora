"""Télécharge, nettoie et découpe les données en train / val / test."""
import argparse
import hashlib
import random
from collections import Counter

import config
from common import read_jsonl, write_jsonl


def clean(row):
    """Garde les conversations valides qui finissent par une réponse non vide."""
    msgs = [
        {"role": m["role"], "content": (m["content"] or "").strip()}
        for m in row.get("messages") or []
    ]
    if len(msgs) < 2 or msgs[-1]["role"] != "assistant" or any(not m["content"] for m in msgs):
        return None
    if sum(len(m["content"]) for m in msgs) > config.MAX_CHARS:
        return None
    return {
        "messages": msgs,
        "source": row.get("dataset") or "inconnu",
        "direction": row.get("direction") or "inconnu",
    }


def question_key(row):
    text = " ".join(m["content"] for m in row["messages"] if m["role"] == "user")
    return hashlib.sha1(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def split(rows, train_size, val_size, test_size, seed=config.SEED):
    """Une même question ne peut se trouver que dans un seul des trois jeux."""
    unique = {}
    for row in rows:
        unique.setdefault(question_key(row), row)
    items = list(unique.values())
    random.Random(seed).shuffle(items)
    test = items[:test_size]
    val = items[test_size:test_size + val_size]
    train = items[test_size + val_size:test_size + val_size + train_size]
    return train, val, test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help="fichier .jsonl local au lieu de Hugging Face")
    parser.add_argument("--out", default=config.DATA_DIR)
    args = parser.parse_args()

    if args.input:
        raw = read_jsonl(args.input)
    else:
        from datasets import load_dataset
        raw = load_dataset(config.DATASET_NAME, split="train")

    rows = []
    for row in raw:
        if row.get("dataset") in config.EXCLUDE_SOURCES:
            continue
        item = clean(row)
        if item:
            rows.append(item)

    n = len(rows)
    test_size = min(config.TEST_SIZE, n // 10)
    val_size = min(config.VAL_SIZE, n // 10)
    train, val, test = split(rows, config.TRAIN_SIZE, val_size, test_size)

    for name, part in (("train", train), ("val", val), ("test", test)):
        write_jsonl(f"{args.out}/{name}.jsonl", part)
        print(f"{name:5s}: {len(part)} exemples")
    print("\nSources (train)    :", dict(Counter(r["source"] for r in train).most_common(10)))
    print("Directions (train) :", dict(Counter(r["direction"] for r in train)))


if __name__ == "__main__":
    main()
