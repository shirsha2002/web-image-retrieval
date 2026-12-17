# Reproduce the image search experiment

[Shirsha Mitra](https://github.com/shirsha2002) · [Project overview](README.md) · [Results guide](results/README.md)

## Verify the published run

Use Python 3.12 or 3.13. Only NumPy is required to verify the stored 5,100 rankings and the demo. No GPU or model download is needed for these checks.

```bash
git clone https://github.com/shirsha2002/web-image-retrieval.git
cd web-image-retrieval
python -m pip install numpy
python source/verify.py
python -m unittest discover -s tests -v
```

Running `python source/evaluate.py` repeats validation, evaluation, confidence intervals and search timing from saved vectors. It replaces results in the working tree. Use a separate clone to preserve the original timings.

## Full experiment

The original run used Windows, Python 3.13.9, an Intel Core Ultra 7 255H and eight PyTorch CPU threads. See [the recorded package versions](requirements-run.txt). The ordinary installation allows compatible releases. Use a matching PyTorch and Torchvision pair. The downloader needs curl and network access. Allow several gigabytes for dependencies, original images and weights.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# On Linux or macOS, use source .venv/bin/activate instead
python -m pip install -r requirements.txt
```

In PowerShell, run `.\reproduce.ps1`. Alternatively, run these steps in order from the repository root.

```bash
python source/download.py
python source/extract.py
python source/evaluate.py
python source/verify.py
python source/diagnostics.py
python source/figures.py
python source/demo.py
```

1. Download the official archive, labels, split IDs and three pretrained checkpoints. The downloader checks the Oxford MD5 values and the published weight hash prefixes. The original archive and weights stay local.
2. Extract only the selected images. Use the official training split as gallery and validation split for weight selection. Draw five test queries per class with NumPy seed 17. Keep original labels one-based. The class names follow Torchvision Flowers102.
3. Resize the shorter side to 256, take a 224-pixel square center crop, encode each image and normalize the result. For the warm test, multiply red by 1.25 and blue by 0.75 with clipping and integer truncation. No network is trained.
4. Search by cosine similarity. Preserve gallery order for ties. Select the highest validation mAP on the eleven-point grid, taking the smaller weight in a tie. The hybrid concatenates unit vectors scaled by the square roots of the two weights.
5. Evaluate both conditions against the unchanged gallery. The bootstrap samples 102 categories with replacement 10,000 times using seed 71. Timing and floating-point ties can vary by machine.
6. Rebuild the analysis charts in figures and the browser demo in docs/index.html. The PDF is a fixed record of the original experiment. Its typeset diagrams and figure numbering are independent of the analysis chart files.

## Search with your own photograph

After the full pipeline, replace the example path with any local image. Results are printed and written to results/custom_search.png.

```bash
python source/search.py data/jpg/image_05095.jpg --model fusion
```

Available model names are `color`, `resnet`, `efficient`, `vit` and `fusion`. Each request always returns five nearest photographs. Submitting a gallery image can retrieve itself. The browser version only explores the fixed held-out queries.

