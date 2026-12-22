# AquaCity

AquaCity is a synthetic flood benchmark that can be reseeded. From one seed day it builds a
coastal city on a 256 × 256 grid of 100 m cells, grows 41 years of hourly weather, and routes
rain and sea level through the city with a mass-conserving shallow-water solver. Floods are
not scripted: an event is recorded when the simulated water depth passes 0.15 m. New seeds
give a different city and a different climate, so the same model comparison can be repeated
on independent realisations.

This repository holds the code for the paper below, which compares 11 forecasting approaches
on ten realisations (70 to 96 flood events each) and asks whether the ranking found on one
city holds on the others.

> Bakkour, I., El Khattabi, Z., Abdoun, O. (2026). *AquaCity: A Reseedable Synthetic Flood Benchmark for Testing the Replicability of Model Rankings Across Environmental Realisations*. Manuscript under review.

The ten realisations and all result files are archived on Zenodo:
https://doi.org/10.5281/zenodo.25524929

## Contents

| Path | What it does |
|---|---|
| `run/stage_a_generate.py` | Builds one realisation: terrain, land use, 41 years of hourly weather and the flood events |
| `run/stage_b_models.py` | Builds the forecasting datasets, then trains and evaluates the 11 approaches |
| `run/stage_g_extrapolation.py` | Measures how far each test set goes beyond the range seen in training |
| `run/stage_h_replication.py` | Compares the results across realisations: rankings, rank correlations, resampling by event, transfer from one realisation to another |
| `run/check_xgb_repeatability.py` | Shows how the XGBoost results depend on the number of threads |
| `run/stage_d_figures.py` | Figures from the results of realisation 0 |
| `run/run_all.sh`, `run/run_seeds.sh` | Run stages A and B for several realisations in bash, skipping finished work |
| `plotting/make_schematics.py` | Figures 1, 2 and 4 of the paper and the graphical abstract |
| `plotting/make_replication_figures.py` | Figures 6 and 7 of the paper |
| `plotting/replication_stats.py` | The statistics across the ten realisations; run it to print them |

Realisation 0 is written to `run/data` and `run/results`, realisation N to `run/data_rN` and
`run/results_rN`. Figures are written to `figures/`.

## Installation

The code needs Python 3.12 and the packages in `requirements.txt`, pinned to the versions that
produced the results in the paper:

```
pip install -r requirements.txt
```

Every result in the paper was computed on a 16-core CPU without a GPU.

## Using the archived results

The Zenodo record has one archive per realisation, `aquacity_realisation_00.zip` to
`aquacity_realisation_09.zip`. Extract each of them inside `run/`, for example:

```
python -m zipfile -e aquacity_realisation_00.zip run/
```

You should end up with `run/data`, `run/results`, `run/data_r1`, `run/results_r1` and so on up
to `run/results_r9`. The figures and statistics then take a few minutes:

```
python plotting/make_schematics.py
python plotting/make_replication_figures.py
python run/stage_d_figures.py
python plotting/replication_stats.py
```

`run/stage_d_figures.py` draws at 160 dpi unless the environment variable `FIG_DPI` is set
(the paper uses 600). Set `FIG_PDF=1` to write vector PDF copies as well.

## Running everything from scratch

Realisation 0 gets the full study, with the hyperparameter search and the ablations.
Realisations 1 to 9 get the main comparison only (`--light`).

```
python run/stage_a_generate.py 0
python run/stage_b_models.py 0
python run/stage_a_generate.py 1
python run/stage_b_models.py 1 --light
```

and so on up to realisation 9, then:

```
python run/stage_g_extrapolation.py all
python run/stage_h_replication.py
```

On our machine stage A took 10 to 22 minutes per realisation, and stage B between under an
hour and several hours. In bash, `run/run_all.sh` (realisations 0 to 2) followed by
`run/run_seeds.sh 3 9` does the same and skips every realisation that is already finished,
so an interrupted run can simply be started again.

## Figures in the paper

| Paper | File in `figures/` | Script |
|---|---|---|
| Figure 1 | `fig01_pipeline` | `plotting/make_schematics.py` |
| Figure 2 | `fig02_terrain` | `plotting/make_schematics.py` |
| Figure 3 | `fig13_event_characteristics` | `run/stage_d_figures.py` |
| Figure 4 | `fig11_architecture` | `plotting/make_schematics.py` |
| Figure 5 | `fig15_main_comparison` | `run/stage_d_figures.py` |
| Figure 6 | `fig21_replication_10` | `plotting/make_replication_figures.py` |
| Figure 7 | `fig22_ranking_stability_10` | `plotting/make_replication_figures.py` |
| Graphical abstract | `graphical_abstract` | `plotting/make_schematics.py` |

The scripts also draw a few figures that are not in the paper.

## Seeds and repeatability

Realisation N uses the seeds 42 + N for the terrain, 7 + N for land use and 2024 + N for the
climate, so any realisation can be rebuilt on its own. The tree models use fixed random
states. The multi-output XGBoost fit changes with the number of threads, so stage B fixes it
at 16 threads; `run/check_xgb_repeatability.py` shows the effect. On other hardware or with
other library versions, small differences in the last digits are possible.

## Licence

The code is released under the MIT licence (see `LICENSE`). The generated data on Zenodo are
released under the Creative Commons Attribution 4.0 licence (CC BY 4.0).

## How to cite

If you use the code or the data, please cite the Zenodo archive and, once it is published,
the paper.

```bibtex
@misc{bakkour2026aquacity,
  author    = {Bakkour, Issam and El Khattabi, Zaynab and Abdoun, Otman},
  title     = {{AquaCity}: code, generated corpora and model results for a reseedable synthetic flood benchmark},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.25524929},
  url       = {https://doi.org/10.5281/zenodo.25524929}
}
```

`CITATION.cff` holds the same information for the "Cite this repository" button on GitHub.

## Contact

Issam Bakkour, ISISA Team, Faculty of Sciences, Abdelmalek Essaadi University, Tetouan,
Morocco (issam.bakkour@etu.uae.ac.ma).
