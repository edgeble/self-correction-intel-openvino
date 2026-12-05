"""The ledger: one row per claim, with witnesses, verdict, outcome and milliseconds. CSV plus JSONL.

    ledger = Ledger("runs/2026-12-06-round2")
    ledger.row(step="SEE", claim="good", verdict="FLIP", label="defect", ms=18.2, witnesses=[...])
    ledger.outcome(row_id, "placed")       # the world's answer, written late
    ledger.counts()                         # for the screen

Rows are named by the action they belong to: SEE (the WHAT claim), FIND (WHERE), CLOSE, LIFT, OPEN, DONE.
"""
from __future__ import annotations

import csv
import json
import time
from collections import Counter
from pathlib import Path

FIELDS = ["id", "time", "brick", "step", "claim", "verdict", "label", "distance", "margin", "ms", "witnesses", "outcome", "note"]


class Ledger:
    def __init__(self, run_dir: str | Path, judge_mode: str = "on"):
        self.dir = Path(run_dir); self.dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.dir / "ledger.csv"; self.jsonl_path = self.dir / "ledger.jsonl"
        self.judge_mode = judge_mode
        self.rows: list[dict] = []
        new = not self.csv_path.exists()
        self._csv = open(self.csv_path, "a", newline="")
        self._w = csv.DictWriter(self._csv, fieldnames=FIELDS)
        if new:
            self._w.writeheader()
        self._jsonl = open(self.jsonl_path, "a")

    def row(self, *, step: str, claim: str, verdict: str, label: str, ms: float, brick: str = "",
            distance: float = -1.0, margin: float = -1.0, witnesses=None, note: str = "") -> int:
        r = {"id": len(self.rows) + 1, "time": time.strftime("%H:%M:%S"), "brick": brick, "step": step,
             "claim": claim, "verdict": verdict, "label": label, "distance": round(distance, 3),
             "margin": round(margin, 3), "ms": round(ms, 1),
             "witnesses": "; ".join(f"{w.name}:{w.vote}{(':' + w.says) if w.says else ''}" for w in (witnesses or [])),
             "outcome": "", "note": note}
        self.rows.append(r)
        self._w.writerow(r); self._csv.flush()
        self._jsonl.write(json.dumps({**r, "judge": self.judge_mode}) + "\n"); self._jsonl.flush()
        return r["id"]

    def outcome(self, row_id: int, outcome: str) -> None:
        r = self.rows[row_id - 1]; r["outcome"] = outcome
        self._jsonl.write(json.dumps({"id": row_id, "outcome": outcome, "time": time.strftime("%H:%M:%S")}) + "\n"); self._jsonl.flush()
        # rewrite the CSV so the file always carries the outcome
        with open(self.csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(self.rows)

    def counts(self) -> dict:
        c = Counter()
        for r in self.rows:
            c[f"{r['step']}:{r['verdict']}"] += 1
            if r["outcome"]:
                c[f"{r['step']}:outcome:{r['outcome']}"] += 1
        c["rows"] = len(self.rows)
        return dict(c)

    def close(self) -> None:
        self._csv.close(); self._jsonl.close()
