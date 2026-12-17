"""Create the balanced manifest and cache normalized embeddings."""

import csv
import gc
import hashlib
import json
import sys
import tarfile
import time

import numpy as np
import torch
import torchvision
from download import ROOT, files
from PIL import Image
from scipy.io import loadmat
from torchvision import models
from torchvision.transforms import functional as F

DATA = ROOT / "data"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
torch.set_num_threads(8)


def path(i):
    return DATA / "jpg" / f"image_{i:05d}.jpg"


def prep(im):
    return F.center_crop(F.resize(im.convert("RGB"), 256, antialias=True), 224)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def hist(x):
    z = x.astype("int32") // 32
    return unit(
        np.array(
            [
                np.bincount(v.ravel(), minlength=512)
                for v in (z[..., 0] * 64 + z[..., 1] * 8 + z[..., 2])
            ],
            np.float32,
        )
    )


def net(name):
    ix = ["resnet", "efficient", "vit"].index(name)
    m = [models.resnet50, models.efficientnet_b0, models.vit_b_16][ix](weights=None)
    checkpoint = next(k for k in files if k.startswith(name) and k.endswith(".pth"))
    m.load_state_dict(
        torch.load(
            ROOT / "weights" / checkpoint,
            map_location="cpu",
            weights_only=True,
        )
    )
    setattr(m, ["fc", "classifier", "heads"][ix], torch.nn.Identity())
    return m.eval().to(memory_format=torch.channels_last)


def tensor(x):
    return (
        (torch.from_numpy(x).float() / 255 - torch.tensor([0.485, 0.456, 0.406]))
        / torch.tensor([0.229, 0.224, 0.225])
    ).permute(0, 3, 1, 2)


def build():
    names = (ROOT / "source" / "classes.txt").read_text(encoding="utf8").splitlines()
    y = loadmat(DATA / "imagelabels.mat")["labels"].ravel().astype(int)
    ids = loadmat(DATA / "setid.mat")
    g, v, t = [ids[k].ravel().astype(int) for k in ("trnid", "valid", "tstid")]
    rng = np.random.default_rng(17)
    test = np.concatenate(
        [rng.choice(t[y[t - 1] == k], 5, replace=False) for k in range(1, 103)]
    )
    chosen = np.r_[g, v, test]
    assert len(np.unique(chosen)) == 2550
    for a, n in [(g, 10), (v, 10), (test, 5)]:
        assert np.all(np.bincount(y[a - 1])[1:] == n)
    need = {
        str(path(i).relative_to(DATA).as_posix())
        for i in chosen
        if not path(i).exists()
    }
    if need:
        with tarfile.open(DATA / "102flowers.tgz", "r:gz") as tf:
            for member in tf:
                if member.name in need and member.isfile():
                    tf.extract(member, DATA, filter="data")
    x = np.empty((3060, 224, 224, 3), dtype=np.uint8)
    with (RES / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "label", "name", "sha256"])
        for j, i in enumerate(chosen):
            with Image.open(path(i)) as im:
                x[j] = np.asarray(prep(im))
            w.writerow(
                [
                    i,
                    "gallery" if j < 1020 else "validation" if j < 2040 else "test",
                    y[i - 1],
                    names[y[i - 1] - 1],
                    hashlib.sha256(path(i).read_bytes()).hexdigest(),
                ]
            )
    x[2550:] = np.clip(x[2040:2550] * [1.25, 1, 0.75], 0, 255).astype("uint8")
    return x


@torch.inference_mode()
def run():
    print(
        "versions", sys.version, torch.__version__, torchvision.__version__, flush=True
    )
    x = build()
    print("Images prepared", flush=True)
    for name in ["color", "efficient", "resnet", "vit"]:
        m = None if name == "color" else net(name)
        params = 0 if m is None else sum(p.numel() for p in m.parameters())

        def encode(b, model=m):
            return hist(b) if model is None else unit(model(tensor(b)).numpy())

        encode(x[:16])
        times = []
        out = []
        for j in range(0, len(x), 16):
            start = time.perf_counter()
            out.append(encode(x[j : j + 16]))
            times.append(time.perf_counter() - start)
            if j % 512 == 0:
                print(name, j, round(sum(times), 2), flush=True)
        z = np.vstack(out)
        assert np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5)
        np.save(RES / (name + ".npy"), z)
        (RES / (name + ".json")).write_text(
            json.dumps(
                dict(
                    params=params, dim=z.shape[1], seconds=sum(times), batch_times=times
                )
            )
        )
        print(name, z.shape, params, sum(times), flush=True)
        del encode, m
        gc.collect()


if __name__ == "__main__":
    run()
