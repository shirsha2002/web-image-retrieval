"""Fetch public Oxford files and torchvision checkpoints. Verify before use."""

import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
files = {
    "102flowers.tgz": "52808999861908f626f3c1f4e79d11fa",
    "imagelabels.mat": "e0620be6f572b9609742df49c70aed4d",
    "setid.mat": "a5357ecc9cb78c4bef273ce3793fc85c",
    "resnet50-0676ba61.pth": "0676ba61",
    "efficientnet_b0_rwightman-7f5810bc.pth": "7f5810bc",
    "vit_b_16-c867db91.pth": "c867db91",
}


def get(name):
    model = name.endswith(".pth")
    url = (
        "https://download.pytorch.org/models/"
        if model
        else "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/"
    ) + name
    path = ROOT / ("weights" if model else "data") / name
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".part")
    if not path.exists():
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "3",
                "--connect-timeout",
                "25",
                "-o",
                str(tmp),
                url,
            ],
            check=True,
        )
    with (path if path.exists() else tmp).open("rb") as f:
        digest = hashlib.file_digest(f, "sha256" if model else "md5").hexdigest()
    if not digest.startswith(files[name]):
        raise ValueError((name, digest))
    if not path.exists():
        tmp.replace(path)
    print(name, digest, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(get, files))
