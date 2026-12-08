from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(ROOT / "data" / "legal" / "persona.jsonl"))
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "legal"))
    parser.add_argument("--valid-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    inp = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with inp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    random.seed(args.seed)
    random.shuffle(rows)
    n_valid = max(1, int(len(rows) * args.valid_ratio))
    valid = rows[:n_valid]
    train = rows[n_valid:]

    for name, items in [("train.jsonl", train), ("valid.jsonl", valid)]:
        path = out_dir / name
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                # keep only messages for mlx_lm
                f.write(json.dumps({"messages": item["messages"]}, ensure_ascii=False) + "\n")
        print(f"{name}: {len(items)}")

    print(f"total: {len(rows)}")


if __name__ == "__main__":
    main()
