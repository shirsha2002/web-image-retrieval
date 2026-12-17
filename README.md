# Web image retrieval with CNNs and Vision Transformers

**Shirsha Mitra** · [@shirsha2002](https://github.com/shirsha2002) · Web Mining, College of Software Engineering, Sichuan University

[Download the interactive demo](https://github.com/shirsha2002/web-image-retrieval/raw/refs/heads/main/docs/index.html) · [Read the 27-page report](report/Web-Image-Retrieval.pdf) · [Inspect the measurements](results/metrics.csv) · [Reproduce the experiment](REPRODUCE.md)

How would you find more pictures of a flower if you didn't know its name? This project uses the pixels of a photograph to search a gallery of 1,020 images. It compares five ways to rank the results, including a combination of EfficientNet-B0 and ViT-B/16.

**The hybrid returned a correct first image for 412 of 510 searches.** EfficientNet alone got 399 right and took about one twelfth as much time to encode a photograph in CPU batches.

[![Shirsha Mitra’s flower search demo showing the sunflower query and five ranked results](figures/explorer.png)](https://github.com/shirsha2002/web-image-retrieval/raw/refs/heads/main/docs/index.html)

## Try three searches

Save [the single HTML file](docs/index.html) using **Download raw file**, then open it in your browser. It includes all 510 query photographs and the top 20 results for each combination of model and color setting. The rankings were computed offline. To search with a new photograph, use [the Python search tool](REPRODUCE.md#search-with-your-own-photograph).

| Example | What to try | What happened |
| --- | --- | --- |
| Sunflower 5458 | Switch between EfficientNet, ViT and the hybrid | Image 5428 ranked third and second in the two branches, then first in their combination. |
| Orchid 5095 | Show ten results and compare RGB with the hybrid | The histogram found one orchid. The hybrid found all ten. |
| Mallow 7746 | Choose the hybrid, then RGB | The hybrid missed the category until rank 160. The histogram found a match at rank two. |

## Project contributions

This is my Web Mining course project at Sichuan University. I chose to investigate whether combining a CNN with a transformer could improve search by photograph. The links below connect each part of the project to the implementation and the evidence behind the report.

| Area | Contribution | Where to look |
| --- | --- | --- |
| Benchmark design | Separate the index, validation queries and test queries. Give all 102 categories equal weight. | [Split code](source/extract.py) · [Image manifest](results/manifest.csv) |
| Visual representation | Compare a 512-bin RGB histogram with three frozen ImageNet encoders using the same crop. | [Feature extraction](source/extract.py) · [Architecture figure](figures/encoders.png) |
| Ranking | Select a mixing weight on validation data and test both single-branch alternatives. | [Scoring code](source/evaluate.py) · [Weight sweep](results/validation.csv) |
| Color robustness | Change the query colors while keeping the gallery fixed. Measure changes in both category accuracy and individual matches. | [Diagnostics](source/diagnostics.py) · [Stability results](results/diagnostics.csv) |
| Evaluation | Check every ranking, compute paired bootstrap intervals and examine both successful and failed searches. | [Verification](source/verify.py) · [Comparisons](results/comparisons.csv) · [Tests](tests/test_retrieval.py) |
| Demonstration and writing | Make the results explorable in a browser and explain the findings with worked examples. | [Demo source](source/explorer.html) · [Report](report/Web-Image-Retrieval.pdf) |

## What worked

Each query has ten relevant gallery photographs. The table uses the original 510 queries. Mean average precision (mAP) rewards methods that put all ten matches near the top. First-place accuracy asks only whether the very first image matches.

| Representation | mAP | First correct | Precision at 5 | Recall at 20 |
| --- | ---: | ---: | ---: | ---: |
| RGB histogram | 0.103 | 19.0% | 13.6% | 15.2% |
| ResNet-50 | 0.452 | 73.5% | 55.9% | 54.1% |
| EfficientNet-B0 | 0.508 | 78.2% | 61.6% | 59.7% |
| ViT-B/16 | 0.416 | 70.2% | 52.4% | 49.7% |
| **70% EfficientNet + 30% ViT** | **0.533** | **80.8%** | **64.7%** | **61.7%** |

The best validation weight gave 70% of the cosine score to EfficientNet. On the held-out queries, adding ViT corrected 28 first-place errors but introduced 15 new ones. The paired mAP gain was 0.0248, with a 95% category bootstrap interval of 0.0169 to 0.0329.

| Choosing the weight | Testing the color shift |
| --- | --- |
| ![Validation mAP peaks near a weight of 0.7](figures/alpha.png) | ![Scores before and after changing query color balance](figures/shift.png) |

The warm shift reduced hybrid mAP from 0.533 to 0.515. The same photograph stayed in first place for 369 queries. These are results for a balanced sample and a fixed gallery with known matches. An unrelated photograph will still receive results.

## Check the numbers

With Python and NumPy installed, run these commands from a clone. The saved embeddings and rankings are included.

```bash
python source/verify.py
python -m unittest discover -s tests -v
```

[Reproduction instructions](REPRODUCE.md) cover downloading inputs, running the full pipeline and using a new query. [The results guide](results/README.md) explains each file and its indexing.

## Credits

**Project owner and author** · [Shirsha Mitra](https://github.com/shirsha2002). Developed with OpenAI Codex assistance for implementation, experiment execution, verification and report preparation.

**Data** · [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) by Maria-Elena Nilsback and Andrew Zisserman. The photographs and previews belong to their respective rights holders.

**Models** · [Torchvision pretrained weights](https://docs.pytorch.org/vision/stable/models.html). The project uses the existing ImageNet-1K checkpoints with their classification heads removed. The [report](report/Web-Image-Retrieval.pdf) cites the original model and retrieval papers.

