"""Build the self-contained offline test explorer. No network or server needed."""

import base64
import json
from io import BytesIO

import numpy as np
from evaluate import r, read
from PIL import Image

root = r.parent


def thumb(i):
    with Image.open(root / "data" / "jpg" / f"image_{int(i):05d}.jpg") as im:
        im = im.convert("RGB")
        w, h = im.size
        a = int(256 * w / min(w, h))
        b = int(256 * h / min(w, h))
        x = round((a - 224) / 2)
        y = round((b - 224) / 2)
        im = im.resize((a, b), Image.Resampling.BILINEAR).crop((x, y, x + 224, y + 224))
        buf = BytesIO()
        im.resize((156, 156)).save(buf, format="JPEG", quality=80)
        return base64.b64encode(buf.getvalue()).decode()


if __name__ == "__main__":
    (root / "docs").mkdir(exist_ok=True)
    rows = read("manifest")
    db = [[v["id"], v["name"], thumb(v["id"])] for v in rows[:1020] + rows[2040:]]
    with np.load(r / "rankings.npz") as ranks:
        top = {k: v[:, :20].tolist() for k, v in ranks.items()}
    page = (root / "source" / "explorer.html").read_text(encoding="utf8")
    (root / "docs" / "index.html").write_text(
        page.replace("/*RECORDS*/", json.dumps(db)).replace("/*TOP*/", json.dumps(top)),
        encoding="utf8",
    )
