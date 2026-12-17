"""Example: python source/search.py my_flower.jpg --model fusion"""

import argparse

import matplotlib.pyplot as plt
from evaluate import r, read
from extract import Image, hist, net, np, path, prep, tensor, torch, unit


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("photo")
    p.add_argument(
        "--model",
        choices=["fusion", "color", "resnet", "efficient", "vit"],
        default="fusion",
    )
    args = p.parse_args()
    img = prep(Image.open(args.photo))
    x = np.asarray(img)[None].copy()
    a = float(max(read("validation"), key=lambda v: float(v["map"]))["alpha"])

    def score(key):
        if key == "fusion":
            return a * score("efficient") + (1 - a) * score("vit")
        q = hist(x) if key == "color" else unit(net(key)(tensor(x)).numpy())
        return np.load(r / (key + ".npy"))[:1020] @ q[0]

    s = score(args.model)
    fig, axes = plt.subplots(2, 3, figsize=(11, 8), layout="constrained")
    axes.flat[0].imshow(img)
    axes.flat[0].set_title("Query")
    data = read("manifest")
    for j, i in enumerate(np.argsort(-s, kind="stable")[:5], 1):
        hit = data[i]
        print(j, hit["id"], hit["name"], s[i])
        ax = axes.flat[j]
        ax.imshow(prep(Image.open(path(int(hit["id"])))))
        ax.set_title(f"{j}. {hit['name']} ({s[i]:.3f})")
    for ax in axes.flat:
        ax.axis("off")
    fig.savefig(r / "custom_search.png", dpi=150)


if __name__ == "__main__":
    main()
