"""Compte les votes de la fiche d'évaluation humaine remplie."""
import csv
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "results/human_eval.csv"
with open("results/human_eval_key.json", encoding="utf-8") as f:
    key = json.load(f)
with open(path, encoding="utf-8-sig", newline="") as f:
    sample = f.read()
# Excel en français enregistre souvent avec des points-virgules
delimiter = ";" if ";" in sample.splitlines()[0] else ","
rows = list(csv.reader(sample.splitlines(keepends=True), delimiter=delimiter))[1:]

wins = losses = ties = 0
for row in rows:
    vote = row[4].strip().upper() if len(row) > 4 else ""
    if vote == "=":
        ties += 1
    elif vote in ("A", "B"):
        if vote == key[row[0]]:
            wins += 1
        else:
            losses += 1
print(f"Fine-tuné préféré : {wins} | Base préférée : {losses} | Égalité : {ties}")
