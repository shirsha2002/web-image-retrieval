"""Check all stored permutations and recompute metrics from positive ranks."""

from evaluate import np, r, read

rows = read("manifest")
Y = np.array([int(x["label"]) for x in rows])
rank = np.load(r / "rankings.npz")
for item in read("metrics"):
    key = item["condition"] + "_" + item["model"]
    order = rank[key]
    assert (np.sort(order) == np.arange(1020)).all()
    hit = Y[order] == Y[2040:, None]
    pos = np.nonzero(hit)[1].reshape(510, 10) + 1
    assert abs(np.mean(np.arange(1, 11) / pos) - float(item["map"])) < 1e-12
    for k in [5, 10, 20]:
        h = (pos <= k).sum(1).mean()
        assert abs(h / k - float(item["p" + str(k)])) < 1e-12
        assert abs(h / 10 - float(item["r" + str(k)])) < 1e-12
    assert np.mean(pos[:, 0] == 1) == float(item["hit1"])
print(
    "All 5,100 rankings are valid permutations. AP, top-1, precision and recall verified."
)
a = float(max(read("validation"), key=lambda k: float(k["map"]))["alpha"])
e, v = [np.load(r / (k + ".npy")) for k in ["efficient", "vit"]]
z = np.hstack(
    [np.float32(a) ** np.float32(0.5) * e, np.float32(1 - a) ** np.float32(0.5) * v]
)


def scores(x):
    return x[2040:] @ x[:1020].T


err = np.max(np.abs(scores(z) - (a * scores(e) + (1 - a) * scores(v))))
assert err < 2e-6
print("Maximum fusion score discrepancy", err)
