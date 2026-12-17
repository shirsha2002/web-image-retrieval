# Reading the experiment files

[Project home](../README.md) · [Report by Shirsha Mitra](../report/Web-Image-Retrieval.pdf)

## Start with a question

| Question | File | Interpretation |
| --- | --- | --- |
| Which method won? | [metrics.csv](metrics.csv) | One row for each model and condition. The map field averages all 510 query AP values. |
| Why 70% EfficientNet? | [validation.csv](validation.csv) | Eleven candidates on 1,020 separate validation queries. |
| Is the gap consistent? | [comparisons.csv](comparisons.csv) | Differences are lhs minus rhs. Bounds use 10,000 paired category resamples. |
| Which searches failed? | [queries.csv](queries.csv) | The `map` column gives AP for one query. The `first` column identifies the highest-ranked gallery image. |
| Which flowers were difficult? | [categories.csv](categories.csv) | Each category mean uses five queries. |
| Did the same pictures stay near the top? | [diagnostics.csv](diagnostics.csv) | Counts, final positive ranks and the mean intersection of the two top-five lists. |
| How fast was search? | [cost.csv](cost.csv) | Encoding time per image in a batch and separate single-query search timings, both in ms. Hybrid encoding adds the two component times. |
| Where do the curves come from? | [pr.csv](pr.csv) | Mean precision at the ranks of the first through tenth matches. |

## Reconstruct a ranking

The [manifest](manifest.csv) lists gallery, validation and original test images in order. Its id field is the Oxford image number. Row positions below use Python’s zero-based indices and exclude the CSV header.

- Rows 0–1019 are the gallery.
- Rows 1020–2039 are validation queries.
- Rows 2040–2549 are the held-out queries.
- Each of the four feature arrays also has rows 2550–3059 for warm copies in the same query order. The JSON files record encoder size and timings.
- Each array in rankings.npz is a 510 × 1,020 matrix of gallery row positions. The first row is the ranking for test query 6752. The ten keys pair clean or warm with color, resnet, efficient, vit or fusion.

From the repository root, this prints the positions of all ten primroses in that first query.

```python
import csv
import numpy as np

with open("results/manifest.csv") as f:
    labels = np.array([row["label"] for row in csv.DictReader(f)])
with np.load("results/rankings.npz") as saved:
    order = saved["clean_fusion"][0]
print(np.flatnonzero(labels[order] == labels[2040]) + 1)
# [  2   5   6   7   8  10  17  23  36 133]
```

