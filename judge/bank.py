#!/usr/bin/env python3
"""Build a bank of confirmed pictures: one row per crop, a class per folder, centred.

    python judge/bank.py build --crops data/bricks/train/good:good data/bricks/test/defect:defect --out judge/banks/bricks
    python judge/bank.py bench --bank judge/banks/bricks            # leave-one-out, proposes the floors

A bank is a folder: rows.npy (N x 2048, centred and unit-normed), mean.npy (2048), labels.json
(class per row, source file per row), floors.json (confirm, flip, novel, margin), and the crops'
file names, so a row can always be shown. Rows come only from confirmed pictures: the captured
good bricks, the defective ones a person labelled, and later every outcome the ledger confirmed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from judge.embed import Embedder


def load_bank(path: str | Path) -> dict:
    p = Path(path)
    rows = np.load(p / "rows.npy")
    mean = np.load(p / "mean.npy")
    meta = json.loads((p / "labels.json").read_text())
    floors = json.loads((p / "floors.json").read_text()) if (p / "floors.json").exists() else None
    return {"rows": rows, "mean": mean, "labels": meta["labels"], "files": meta["files"], "floors": floors, "path": str(p)}


def centre(e: np.ndarray, mean: np.ndarray) -> np.ndarray:
    c = e - mean
    n = np.linalg.norm(c)
    return c / n if n > 0 else c


def build(crop_dirs: list[str], out: str, device: str = "CPU") -> dict:
    emb = Embedder(device=device)
    vecs, labels, files = [], [], []
    for spec in crop_dirs:
        d, label = spec.rsplit(":", 1)
        for f in sorted(Path(d).glob("*.png")) + sorted(Path(d).glob("*.jpg")):
            img = cv2.imread(str(f))
            if img is None:
                continue
            vecs.append(emb(img)); labels.append(label); files.append(str(f))
    raw = np.stack(vecs)
    mean = raw.mean(0)
    rows = np.stack([centre(v, mean) for v in raw])
    o = Path(out); o.mkdir(parents=True, exist_ok=True)
    np.save(o / "rows.npy", rows.astype(np.float32)); np.save(o / "mean.npy", mean.astype(np.float32))
    (o / "labels.json").write_text(json.dumps({"labels": labels, "files": files}, indent=1))
    print(f"bank {o}: {len(rows)} rows, classes {sorted(set(labels))}")
    return load_bank(o)


def nearest_per_class(q: np.ndarray, bank: dict, exclude: int | None = None):
    """Cosine distance from q (already centred) to the nearest row of each class."""
    d = 1.0 - bank["rows"] @ q
    out = {}
    for i, (dist, lab) in enumerate(zip(d, bank["labels"])):
        if exclude is not None and i == exclude:
            continue
        if lab not in out or dist < out[lab]:
            out[lab] = float(dist)
    return out


def bench(bank_path: str, write: bool = True) -> dict:
    """Leave-one-out: each row against the rest; proposes floors from the distances seen."""
    bank = load_bank(bank_path)
    same, other, wrong = [], [], 0
    for i, (q, lab) in enumerate(zip(bank["rows"], bank["labels"])):
        near = nearest_per_class(q, bank, exclude=i)
        if lab in near:
            same.append(near[lab])
        others = [v for k, v in near.items() if k != lab]
        if others:
            other.append(min(others))
            if min(others) < near.get(lab, 9.0):
                wrong += 1
    same, other = np.array(same), np.array(other)
    print(f"rows {len(bank['rows'])}; same-class nearest: median {np.median(same):.3f} max {same.max():.3f}; "
          f"other-class nearest: median {np.median(other):.3f} min {other.min():.3f}; wrong by nearest row: {wrong}")
    confirm = float(min(0.95, np.percentile(same, 95) * 1.15))
    flip = float(min(confirm, np.percentile(same, 90) * 1.10))
    novel = float(max(confirm + 0.1, np.percentile(other, 50)))
    margin = float(max(0.02, np.percentile(other - same[: len(other)], 10) * 0.5)) if len(other) == len(same) else 0.05
    floors = {"confirm_max_dist": round(confirm, 3), "flip_max_dist": round(flip, 3),
              "novel_min_dist": round(novel, 3), "ambiguous_margin": round(margin, 3),
              "note": "proposed by leave-one-out on %d rows; a person may tune" % len(bank["rows"])}
    print("floors:", floors)
    if write:
        (Path(bank_path) / "floors.json").write_text(json.dumps(floors, indent=1))
    return floors


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--crops", nargs="+", required=True, help="dir:label ..."); b.add_argument("--out", required=True); b.add_argument("--device", default="CPU")
    n = sub.add_parser("bench"); n.add_argument("--bank", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.crops, a.out, a.device); bench(a.out)
    else:
        bench(a.bank)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
