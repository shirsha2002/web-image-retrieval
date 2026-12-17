"""Exact search, validation selection, ablations and category bootstrap."""

import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import csv
import json
import time
from pathlib import Path

import numpy as np

r = Path(__file__).resolve().parents[1] / "results"


def write(name, rows):
    with (r / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (r / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def stats(s, labels):
    idx = np.argsort(-s, axis=1, kind="stable")
    hit = Y[:1020][idx] == labels[:, None]
    count = hit.cumsum(1)
    prec = count / np.arange(1, 1021)
    ap = (prec * hit).sum(1) / 10
    measures = {"map": ap, "hit1": hit[:, 0] * 1.0}
    for k in (5, 10, 20):
        measures["p" + str(k)] = prec[:, k - 1]
        measures["r" + str(k)] = count[:, k - 1] / 10
    return measures, idx, hit, prec


def ci(x):
    return list(np.percentile(x.reshape(102, 5).mean(1)[boot].mean(1), [2.5, 97.5]))


def main():
    global Y, boot
    rows = read("manifest")
    Y = np.array([int(x["label"]) for x in rows])
    assert len(set(x["sha256"] for x in rows)) == len(rows)
    assert (Y[2040:] == np.repeat(np.arange(1, 103), 5)).all()
    boot = np.random.default_rng(71).integers(0, 102, size=(10000, 102))
    X = {k: np.load(r / (k + ".npy")) for k in ["color", "resnet", "efficient", "vit"]}

    def scores(a, b):
        return {k: z[a:b] @ z[:1020].T for k, z in X.items()}

    sv = scores(1020, 2040)
    grid = []
    for j in range(11):
        a = j / 10
        m = stats(a * sv["efficient"] + (1 - a) * sv["vit"], Y[1020:2040])[0]
        grid.append(dict(alpha=a, map=m["map"].mean(), p5=m["p5"].mean()))
    write("validation", grid)
    a = max(grid, key=lambda z: z["map"])["alpha"]
    print("alpha", a)
    X["fusion"] = np.hstack(
        [np.sqrt(np.float32(a)) * X["efficient"], np.sqrt(np.float32(1 - a)) * X["vit"]]
    )
    summaries = []
    detail = []
    cats = []
    diff = []
    pr = []
    cost = []
    ranks = {}
    for k, z in X.items():
        G = z[:1020]
        ts = []
        for q in z[2040:2550]:
            t = time.perf_counter_ns()
            np.argsort(-(G @ q), kind="stable")
            ts.append((time.perf_counter_ns() - t) / 1e6)

        def tme(key):
            seconds = json.loads((r / (key + ".json")).read_text())["seconds"]
            return seconds * 1000 / len(z)

        cost.append(
            dict(
                model=k,
                dim=G.shape[1],
                mib=G.nbytes / 2**20,
                encode_ms=tme(k) if k != "fusion" else tme("efficient") + tme("vit"),
                median_ms=np.median(ts[10:]),
                p95_ms=np.percentile(ts[10:], 95),
            )
        )
    write("cost", cost)
    for condition, lo in [("clean", 2040), ("warm", 2550)]:
        for k, s in scores(lo, lo + 510).items():
            m, idx, hit, prec = stats(s, Y[2040:])
            ranks[condition + "_" + k] = idx
            low, high = ci(m["map"])
            summaries.append(
                dict(
                    condition=condition,
                    model=k,
                    **{n: v.mean() for n, v in m.items()},
                    low=low,
                    high=high,
                )
            )
            diff.append((condition, k, m["map"]))
            for i in range(510):
                detail.append(
                    dict(
                        condition=condition,
                        model=k,
                        id=rows[2040 + i]["id"],
                        label=Y[2040 + i],
                        first=rows[idx[i, 0]]["id"],
                        **{n: v[i] for n, v in m.items()},
                    )
                )
            for j in range(102):
                cats.append(
                    dict(
                        condition=condition,
                        model=k,
                        label=j + 1,
                        name=rows[2040 + 5 * j]["name"],
                        map=m["map"][5 * j : 5 * j + 5].mean(),
                    )
                )
            for j in range(1, 11):
                pr.append(
                    dict(
                        condition=condition,
                        model=k,
                        recall=j / 10,
                        precision=prec[hit].reshape(510, 10)[:, j - 1].mean(),
                    )
                )
    ds = {(c, k): v for c, k, v in diff}
    cmp = []
    for c, k, v in diff:
        cases = (
            [("clean", k)]
            if c == "warm"
            else [("clean", j) for j in X if j != k and k == "fusion"]
        )
        for b, l in cases:
            d = v - ds[b, l]
            low, high = ci(d)
            cmp.append(
                dict(
                    lhs=c + "_" + k,
                    rhs=b + "_" + l,
                    mean=d.mean(),
                    low=low,
                    high=high,
                    wins=int((d > 0).sum()),
                    ties=int((d == 0).sum()),
                    losses=int((d < 0).sum()),
                )
            )
    for k, v in [
        ("metrics", summaries),
        ("queries", detail),
        ("categories", cats),
        ("comparisons", cmp),
        ("pr", pr),
    ]:
        write(k, v)
    np.savez_compressed(r / "rankings.npz", **ranks)
    print(*summaries, sep="\n")


if __name__ == "__main__":
    main()
