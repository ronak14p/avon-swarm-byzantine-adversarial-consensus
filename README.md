# Training from Zero under Byzantine Faults

**Honest Averages and Robust Gossip**
Ronak Patel, Avon Labs

The [paper](paper/main.pdf) studies stationarity at the average of the honest models when the evaluator knows membership and the training protocol does not. The [source](paper/main.tex) contains the proofs and linked references.

## How to read the results

* With at most f unknown faults the lower-bound coefficient for unrestricted honest averages is f(N−f)/(8N²). For exactly f ≥ 2 known faults a separate four-world proof gives floor(f/2)/(32(N−f)). Multiply both by gradient heterogeneity squared. These are lower bounds. The exact common-answer and one-shot mean coefficient f/(N−2f) concerns a different observation model.
* Trimming k from each tail protects a row containing at most k faulty slots if m > 2k, counting self. The half-relaxed trimmed consensus iteration additionally requires (k+1)-robustness of the honest graph. Optimization uses a sufficient absolute spectral gap test on a regular graph. Section 12 gives the tuning rule.
* The clipping experiments project onto a ball about the coordinatewise trimmed mean with radius the (m−2k)th smallest distance. Geometric median is an approximate baseline. Farthest-point deletion and geometric-median-centered clipping are analyzed separately.
* Momentum filters the martingale component. At β = 0.85 the limiting variance multiplier is 3/37. Filtering cannot remove the deterministic lower bound.

## Offline rebuild

Tested with Python 3.14.8, NumPy 2.5.5, SymPy 1.14.0, Matplotlib 3.11.2 and Tectonic 0.17.0 with a populated offline bundle. The complete build also uses Poppler tools, qpdf and sha256sum. Set the TECTONIC environment variable if the executable is outside the search path. Run from the repository root with the dependencies active.

```sh
sha256sum -c SHA256SUMS.txt
mkdir -p .cache
cp SHA256SUMS.txt .cache/before.txt
python scripts/verify_and_run.py --build
cmp .cache/before.txt SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
```

The no-option command runs the assertions and training sweep, regenerates the figures and updates the manifest when the paper exists. Use `--paper-only` to compile and check against existing figures or `--manifest-only` to refresh checksums. Compare to the saved manifest to detect changes. PDF timestamps, random seeds and numerical thread counts are fixed. Byte identity depends on the toolchain, fonts and numerical libraries. The script keeps its working files in the ignored cache and uses the fonts bundled in TeX and the figures.

## Numerical supplement

[The experiment script](scripts/verify_and_run.py) generates all samples locally. No weights, downloaded datasets or hosted services are required. It checks symbolic constants, exact scalar cases, failures above the trim budget, reflected graph variance inequalities, an obstruction to consensus and a noise simulation before training.

[The results](data/results.json) give settings, graph certificates, verification statistics and 255 records covering three paired seeds each. The fault-free cases appear once with attack name `none`. Each record contains per-seed stationarity every four steps including initialization, the average squared population gradient over updates 201 through 240 in `tail`, and mean squared disagreement over that same window. The paper reports medians across those three tail averages. The step ceiling in each graph record uses β = 0.85 conservatively for both rules. A zero ceiling indicates a failed sufficient test.

The [training paths](figures/paths.pdf) compare five methods. The [heterogeneity sweep](figures/spread.pdf) shows robust methods under drift. Only the zero- and one-fault configurations satisfy both spectral and step tests for both certified rules at the chosen step. Other runs are stress tests. The synthetic four-output loss permits exact population evaluation. Results do not establish neural-network performance, novelty priority or independent peer review.
