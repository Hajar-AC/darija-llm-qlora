"""Tableau avant/après et fiche d'évaluation humaine en aveugle."""
import argparse
import csv
import json
import random

import config


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    r = args.results
    before, after = load(f"{r}/before_metrics.json"), load(f"{r}/after_metrics.json")

    lines = ["| Mesure | Avant | Après |", "|---|---|---|",
             f"| Perplexité (plus bas = mieux) | {before['perplexity']} | {after['perplexity']} |"]
    for key in ("chrF", "BLEU"):
        lines.append(f"| {key} | {before['global'][key]} | {after['global'][key]} |")
    lines.append(f"| Part de lettres arabes | {before['arabic_script_ratio']} | {after['arabic_script_ratio']} |")
    for d, s in after["by_direction"].items():
        b = before["by_direction"].get(d, {}).get("chrF", "-")
        lines.append(f"| chrF `{d}` (n={s['n']}) | {b} | {s['chrF']} |")
    table = "\n".join(lines)
    with open(f"{r}/comparison.md", "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print(table)

    rng = random.Random(config.SEED)
    pairs = list(zip(load(f"{r}/before_outputs.json"), load(f"{r}/after_outputs.json")))
    key = {}
    with open(f"{r}/human_eval.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "question", "reponse_A", "reponse_B", "meilleure (A, B ou =)"])
        for i, (b, a) in enumerate(rng.sample(pairs, min(30, len(pairs))), 1):
            swap = rng.random() < 0.5
            first, second = (a, b) if swap else (b, a)
            key[str(i)] = "A" if swap else "B"      # position du modèle fine-tuné
            question = " / ".join(m["content"] for m in b["messages"])
            writer.writerow([i, question, first["prediction"], second["prediction"], ""])
    with open(f"{r}/human_eval_key.json", "w", encoding="utf-8") as f:
        json.dump(key, f)
    print(f"\nFiche à faire remplir : {r}/human_eval.csv")


if __name__ == "__main__":
    main()
