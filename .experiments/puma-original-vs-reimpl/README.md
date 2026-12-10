# Sandbox: original GitHub PUMA vs `lwa_catalog.analyze.puma_bayes`

Compares the positional Budavári–Szalay core of [JLBLine/PUMA](https://github.com/JLBLine/PUMA)
to the Approach B reimplementation in this repo. No STILTS/Java required.

## Setup

```bash
# already done once; re-clone if missing:
git clone --depth 1 https://github.com/JLBLine/PUMA.git \
  .experiments/puma-original-vs-reimpl/original_puma
```

## Run

```bash
cd /path/to/lwa-catalog
PYTHONPATH=src python .experiments/puma-original-vs-reimpl/run_compare.py
```

Writes `results/compare_summary.json` (regenerable; not needed for the markdown report).

## What is compared

| Approach | Source |
| -------- | ------ |
| `original` | Faithful port of `calculate_bayes.py::do_bayesian` (including prior precedence) |
| `original_fixed_prior` | Same B/weights; prior uses paper `(Ω/(4π))^(1−n)` |
| `library` | `lwa_catalog.analyze.puma_bayes` |

Full CLI (`cross_match.py` + STILTS) is out of scope — candidate generation already differs (`associate_catalogs` vs fixed-arcsec STILTS).
