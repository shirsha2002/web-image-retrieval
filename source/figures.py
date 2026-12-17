import matplotlib
from evaluate import np, r, read

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

root = r.parent
out = root / "figures"
out.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "text.color": "#172e40",
        "axes.labelcolor": "#172e40",
    }
)
ink = "#17344b"
green = "#126457"
blue = "#3367a0"
orange = "#9d4c26"
pal = ["#757575", blue, green, orange, "#643581"]
keys = ["color", "resnet", "efficient", "vit", "fusion"]
names = ["RGB", "ResNet-50", "EfficientNet-B0", "ViT-B/16", "Hybrid"]


def save(fn):
    plt.savefig(
        out / (fn + ".png"),
        bbox_inches="tight",
        pad_inches=0.06,
        dpi=230,
        facecolor="white",
    )
    plt.close()


def diagram(h):
    fig, ax = plt.subplots(figsize=(9, h))
    ax.set(xlim=(0, 9), ylim=(0, h))
    ax.axis("off")

    def box(x, y, w, t, c=ink):
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - 0.33),
                w,
                0.66,
                boxstyle="round,pad=.025,rounding_size=.07",
                facecolor=c + "0F",
                edgecolor=c,
                linewidth=1.25,
            )
        )
        ax.text(
            x, y, t, ha="center", va="center", fontsize=12, color=c, fontweight="medium"
        )

    def arrow(x, y, u, v, d=False):
        ax.annotate(
            "",
            (u, v),
            (x, y),
            arrowprops=dict(
                arrowstyle="-|>", color=ink, linestyle="--" if d else "-", lw=1.3
            ),
        )

    return box, arrow


box, arrow = diagram(4.55)
for y, t, desc, c in [
    (4, "1,020 gallery images", "Gallery index", green),
    (2.71, "Query photograph", "Query vector", blue),
]:
    box(1.26, y, 2.38, t, c)
    box(4.35, y, 2.68, "Crop → encode\n→ normalize", c)
    box(7.67, y, 2.34, desc, c)
    arrow(2.47, y, 2.98, y)
    arrow(5.72, y, 6.44, y)
plt.gca().plot([8.87, 8.98, 8.98], [4, 4, 1.9], color=ink, lw=1.3)
arrow(8.98, 1.9, 8.73, 1.78)
box(7.67, 1.43, 2.34, "Cosine scores", ink)
arrow(7.67, 2.34, 7.67, 1.81)
box(4.35, 1.43, 2.68, "Sort all 1,020 scores")
arrow(6.46, 1.43, 5.74, 1.43)
box(1.26, 1.43, 2.38, "Ranked gallery")
arrow(2.99, 1.43, 2.47, 1.43)
box(1.26, 0.4, 2.38, "Test metrics")
arrow(1.26, 1.07, 1.26, 0.76)
box(5.16, 0.4, 4.28, "Validation labels → choose fusion α", orange)
arrow(7.32, 0.4, 7.67, 1.05, True)
save("framework")
box, arrow = diagram(3.32)
for j, (a, b, t, c) in enumerate(
    [
        ("ResNet-50", "Residual blocks + pooling", "2,048 values", blue),
        ("EfficientNet-B0", "Convolutions + pooling", "1,280 values", green),
        ("ViT-B/16", "196 patches + class token", "768 values", orange),
    ]
):
    y = 2.75 - j * 1.1
    box(1.16, y, 2.14, a, c)
    box(4.58, y, 3.36, b, c)
    box(7.98, y, 1.88, t, c)
    arrow(2.26, y, 2.87, y)
    arrow(6.29, y, 7.01, y)
save("encoders")
rows = read("manifest")
Y = np.array([int(a["label"]) for a in rows])


def photo(i, warm=False):
    with Image.open(
        root / "data" / "jpg" / ("image_%05d.jpg" % int(rows[i]["id"]))
    ) as im:
        w, h = im.size
        a = int(256 * w / min(w, h))
        b = int(256 * h / min(w, h))
        x = round((a - 224) / 2)
        y = round((b - 224) / 2)
        v = np.array(
            im.convert("RGB")
            .resize((a, b), Image.Resampling.BILINEAR)
            .crop((x, y, x + 224, y + 224))
        )
        if warm:
            v = np.clip(v * [1.25, 1.0, 0.75], 0, 255).astype("uint8")
        return v


fig, axs = plt.subplots(3, 6, figsize=(8.5, 3.65))
for j, c in enumerate([1, 8, 65]):
    for h, i in enumerate([2040 + 5 * (c - 1)] + list(np.where(Y[:1020] == c)[0][:5])):
        ax = axs[j, h]
        ax.imshow(photo(i))
        ax.set_xticks([])
        ax.set_yticks([])
        if not j:
            ax.set_title("Query" if not h else "Gallery " + str(h), fontsize=11)
        if not h:
            ax.set_ylabel("Class " + str(c), fontsize=10)
fig.subplots_adjust(wspace=0.03, hspace=0.05)
save("sample")
fig, axs = plt.subplots(2, 6, figsize=(8.4, 2.8))
for j in range(2):
    for h, i in enumerate([2040, 2050, 2060, 2075, 2190, 2400]):
        ax = axs[j, h]
        ax.imshow(photo(i, j))
        ax.set_xticks([])
        ax.set_yticks([])
        if not j:
            ax.set_title("ID " + rows[i]["id"], fontsize=10)
        if not h:
            ax.set_ylabel(["Original", "Warm"][j])
fig.subplots_adjust(wspace=0.04, hspace=0.06)
save("warm")
if not (r / "metrics.csv").exists():
    quit()
ms = read("metrics")


def vals(field, cond="clean"):
    return np.array([float(x[field]) for x in ms if x["condition"] == cond])


fig, ax = plt.subplots(figsize=(8.3, 3.15))
v = vals("map")
ax.barh(np.arange(5), v, color=pal, height=0.55)
ax.set_yticks(range(5), names)
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.25)
for j, k in enumerate(v):
    ax.text(k + 0.012, j, f"{k:.3f}", va="center")
ax.set_xlim(0, min(1, v.max() + 0.15))
ax.set_xlabel("Mean average precision")
save("main")
fig, ax = plt.subplots(figsize=(8, 3.55))
for j, k in enumerate(keys):
    y = [
        float(x["precision"])
        for x in read("pr")
        if x["condition"] == "clean" and x["model"] == k
    ]
    ax.plot(
        np.arange(1, 11),
        y,
        label=names[j],
        lw=2,
        color=pal[j],
        marker=["o", "x", "s", "^", "d"][j],
        ms=5,
        ls="--" if j == 4 else "-",
    )
ax.set_xticks(range(1, 11))
ax.set_xlabel("Number of relevant images recovered (out of 10)")
ax.set_ylabel("Mean precision at that rank")
ax.grid(alpha=0.25)
ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False, fontsize=10)
save("pr")
g = read("validation")
y = [float(x["map"]) for x in g]
fig, ax = plt.subplots(figsize=(8, 3.1))
ax.plot([float(x["alpha"]) for x in g], y, color=green, marker="o", lw=2)
ax.scatter([np.argmax(y) / 10], [max(y)], s=75, color=orange, zorder=4)
ax.set_xticks(np.arange(11) / 10)
ax.set_xlabel("EfficientNet weight α     (remaining weight on ViT)")
ax.set_ylabel("Validation mAP")
ax.grid(alpha=0.25)
save("alpha")
fig, ax = plt.subplots(figsize=(8.1, 3.1))
for j, cond in enumerate(["clean", "warm"]):
    ax.barh(
        np.arange(5) + j * 0.36,
        vals("map", cond),
        height=0.32,
        color=[ink, "#bd6338"][j],
        label=["Original", "Warm"][j],
    )
ax.set_yticks(np.arange(5) + 0.18, names)
ax.invert_yaxis()
ax.set_xlabel("Mean average precision")
ax.grid(axis="x", alpha=0.2)
ax.legend(frameon=False, loc="upper right", ncol=2)
save("shift")
cats = read("categories")


def cat(k):
    return np.array(
        [float(x["map"]) for x in cats if x["condition"] == "clean" and x["model"] == k]
    )


fig, ax = plt.subplots(figsize=(6, 4.25))
ax.plot([0, 1], [0, 1], ls="--", color="#657178", lw=1)
ax.scatter(
    cat("efficient"), cat("vit"), c=green, s=29, alpha=0.75, edgecolor="white", lw=0.45
)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("EfficientNet-B0 category mAP")
ax.set_ylabel("ViT-B/16 category mAP")
ax.grid(alpha=0.2)
save("cats")
rk = np.load(r / "rankings.npz")
ap = np.array(
    [
        float(x["map"])
        for x in read("queries")
        if x["model"] == "fusion" and x["condition"] == "clean"
    ]
)
for label, i in [("best", np.argmax(ap)), ("worst", np.argmin(ap))]:
    print(label, i, rows[2040 + i])
    fig, axs = plt.subplots(5, 6, figsize=(9, 6.05))
    for j, k in enumerate(keys):
        for h, u in enumerate([2040 + i] + list(rk["clean_" + k][i, :5])):
            ax = axs[j, h]
            ax.imshow(photo(u))
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_title("Query" if h == 0 else "Rank " + str(h), fontsize=12)
            if h == 0:
                ax.set_ylabel(
                    names[j],
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=9,
                    fontsize=11,
                )
            ax.text(
                0.03,
                0.04,
                str(Y[u]),
                transform=ax.transAxes,
                fontsize=9,
                color="white",
                bbox={
                    "facecolor": ink
                    if not h
                    else green
                    if Y[u] == Y[2040 + i]
                    else "#a33521",
                    "edgecolor": "none",
                    "pad": 2,
                },
            )
    fig.subplots_adjust(wspace=0.02, hspace=0.07)
    save(label)
z = np.load(r / "vit.npy")[:1020].astype(float)
z -= z.mean(0)
U, S, _ = np.linalg.svd(z, full_matrices=False)
fig, ax = plt.subplots(figsize=(7, 3.6))
for j, k in enumerate([1, 8, 10, 33, 65, 99]):
    mask = Y[:1020] == k
    ax.scatter(
        U[mask, 0] * S[0],
        U[mask, 1] * S[1],
        label=rows[np.flatnonzero(mask)[0]]["name"],
        color=(pal + [ink])[j],
        s=34,
        marker=["o", "s", "D", "^", "v", "P"][j],
    )
for ix, f in enumerate([ax.set_xlabel, ax.set_ylabel]):
    f("PC %d (%.1f%%)" % (ix + 1, S[ix] ** 2 / (S**2).sum() * 100))
ax.grid(alpha=0.2)
ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
save("pca")
