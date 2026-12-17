"""Exercise the published experiment without downloading weights or photographs."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
import evaluate as ev
import numpy as np


class RetrievalTest(unittest.TestCase):
    def test_balanced_disjoint_splits(self):
        rows = ev.read("manifest")
        self.assertEqual(len(rows), 2550)
        for key in ("id", "sha256"):
            self.assertEqual(len({r[key] for r in rows}), len(rows))
        for role, n in [("gallery", 10), ("validation", 10), ("test", 5)]:
            counts = np.bincount([int(r["label"]) for r in rows if r["split"] == role])
            np.testing.assert_array_equal(counts[1:], np.full(102, n))

    def test_perfect_and_tied_rankings(self):
        # Ten positives at the end. Tied scores must preserve gallery order.
        ev.Y = np.repeat([0, 1], [1010, 10])
        scores = np.zeros((2, 1020))
        scores[0, -10:] = 1
        metrics, idx, *_ = ev.stats(scores, np.ones(2))
        np.testing.assert_array_equal(idx[1], np.arange(1020))
        self.assertEqual(metrics["map"][0], 1)
        self.assertEqual(metrics["p20"][0], 0.5)
        self.assertEqual(metrics["r20"][0], 1)
        self.assertEqual(metrics["p5"][1], 0)

    def test_validation_and_report_examples(self):
        best = max(ev.read("validation"), key=lambda r: float(r["map"]))
        self.assertEqual(float(best["alpha"]), 0.7)
        rows = ev.read("manifest")
        query = [r["id"] for r in rows[2040:]]
        with np.load(ev.r / "rankings.npz") as ranks:
            f = ranks["clean_fusion"]
            self.assertEqual(rows[f[query.index("5458"), 0]]["id"], "5428")
            for photo, rank in [("5095", 1), ("7746", 160), ("6752", 2)]:
                i = query.index(photo)
                first = next(
                    j
                    for j, k in enumerate(f[i], 1)
                    if rows[k]["label"] == rows[2040 + i]["label"]
                )
                self.assertEqual(first, rank)

    def test_demo_and_rankings_agree(self):
        page = (ROOT / "docs/index.html").read_text(encoding="utf8")
        ranks = json.loads(page.split(", ranks=", 1)[1].split(", el=id=>", 1)[0])
        with np.load(ev.r / "rankings.npz") as saved:
            self.assertEqual(len(ranks), 10)
            for key, order in ranks.items():
                np.testing.assert_array_equal(order, saved[key][:, :20])


if __name__ == "__main__":
    unittest.main()
