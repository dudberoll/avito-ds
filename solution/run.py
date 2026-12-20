"""Сборка ответов и проверка качества. По умолчанию работаем локально."""

import argparse
import csv
from pathlib import Path

from price_parser import extract_candidates

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows):
    result = {x["chat_id"]: x for x in rows}
    if len(result) != len(rows):
        raise ValueError("Повторяющийся chat_id")
    return result


def decide(row, votes):
    base = votes["base"]
    category = row["vertical"]
    if category == "Realty":
        return base
    if category == "Services":
        first = "NONE" if base == "NONE" else votes["roles"]
        second = votes["choice"]
        if first != second and not votes["lora"]:
            raise ValueError("Отсутствует голос LoRA")
        return second if second == votes["lora"] else first
    price = votes["special"] or base
    if price == "NONE":
        return price
    candidates = set(extract_candidates(row["payload"]))
    if price in candidates:
        return price
    matches = [
        x
        for x in candidates
        if x.split() and "".join(x.split()) == "".join(price.split())
    ]
    return matches[0] if len(matches) == 1 else price


def score(rows, answers):
    scores = []
    for group in sorted({r["vertical"] for r in rows.values()}):
        pairs = [
            (r["target"], answers[k]) for k, r in rows.items() if r["vertical"] == group
        ]
        correct = sum(t == a != "NONE" for t, a in pairs)
        total = sum(v != "NONE" for pair in pairs for v in pair)
        scores.append(2 * correct / total)
        print(group, round(scores[-1], 5))
    print("Macro-F1", round(sum(scores) / len(scores), 5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live",
        action="store_true",
        help="Обучить LoRA и запросить новые ответы через Tinker",
    )
    args = parser.parse_args()
    output = ROOT.parent / "output" / ("live" if args.live else "replay")
    output.mkdir(exist_ok=True, parents=True)
    for split in ("val", "test"):
        rows = index(read(DATA / (split + ".csv")))
        if args.live:
            import asyncio

            import live

            votes = asyncio.run(live.predict(rows, split, output))
        else:
            votes = index(read(ROOT / "saved" / (split + ".csv")))
        if rows.keys() != votes.keys():
            raise ValueError("Наборы ID различаются")
        answers = {k: decide(r, votes[k]) for k, r in rows.items()}
        if split == "val":
            score(rows, answers)
            continue
        if len(answers) != 3349 or not all(x.strip() for x in answers.values()):
            raise ValueError("Проверьте размер теста и пустые ответы")
        path = output / "answer.csv"
        with path.open("w", encoding="utf8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["chat_id", "target_price"])
            w.writerows(answers.items())
        print(path)


if __name__ == "__main__":
    main()
