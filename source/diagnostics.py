"""Additional tests on archived rankings without rerunning the networks."""

from evaluate import np, r, read, write

data = read("manifest")
labels = np.array([int(a["label"]) for a in data])
ranks = np.load(r / "rankings.npz")
results = []
for m in ["color", "resnet", "efficient", "vit", "fusion"]:
    idx = ranks["clean_" + m]
    hits = labels[idx] == labels[2040:, None]
    pos = np.nonzero(hits)[1].reshape(510, 10) + 1
    warm = ranks["warm_" + m]
    change = idx[:, 0] != warm[:, 0]
    overlap = [len(set(a[:5]) & set(b[:5])) for a, b in zip(idx, warm)]
    results.append(
        dict(
            model=m,
            no_top5=int((pos[:, 0] > 5).sum()),
            perfect5=int((pos[:, 4] == 5).sum()),
            none20=int((pos[:, 0] > 20).sum()),
            median_first=np.median(pos[:, 0]),
            median_last=np.median(pos[:, -1]),
            top_changed=int(change.sum()),
            shared5=np.mean(overlap),
        )
    )
    if m == "fusion":
        print("IDs 5095 and 7746", pos[[7, 484]])
write("diagnostics", results)
print(*results, sep="\n")
