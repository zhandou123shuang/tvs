# Trustworthy Time-Varying Seasonal Decomposition

Code and data for the manuscript *Trustworthy Time-Varying Seasonal
Decomposition: A Leak-Free Evaluation Framework and an Interpretable Reference*
(submitted to the *International Journal of Forecasting*).

The repository contains a strictly causal state-space reference estimator for
time-varying seasonal decomposition (TVS-KF), a future-perturbation invariance
test for detecting look-ahead leakage at the level of the whole pipeline, and
the scripts that regenerate every table and figure in the paper.

**Version of record:** tag `v1.0-submission` (commit `32ab744`). The repository
may continue to evolve after publication; the tagged version is the one that
reproduces the numbers in the manuscript.

---

## Quick start

```bash
git clone https://github.com/zhandou123shuang/tvs.git
cd tvs
python -m pip install -r requirements.txt   # core experiments, no deep learning
python code/run_main_synthetic.py           # main synthetic benchmark (~10 min, 10 seeds)
python code/run_real.py                     # 11 real datasets (~40 s)
python code/make_tables.py                  # regenerate Tables 1-11
python code/make_figures.py                 # regenerate Figures 1-12
```

All commands are run **from the repository root**, not from inside `code/`.
Results are written to `results/` (JSON) and `figures/` (PNG).

Optional deep-learning stack (PatchTST, N-BEATS, Chronos-T5-Tiny):

```bash
python -m pip install -r requirements-deep.txt
python code/run_deep_synthetic.py
python code/run_deep_real.py
python code/make_deep_tables.py             # Tables 12-14
```

Chronos-T5-Tiny weights are **not** distributed with this repository. Download
them to `models/chronos-t5-tiny`:

```bash
huggingface-cli download amazon/chronos-t5-tiny --local-dir models/chronos-t5-tiny
```

Chronos numbers in the paper were produced from this local copy in zero-shot
mode (no fine-tuning).

---

## Repository layout

```
.
├── README.md
├── LICENSE                      # MIT
├── requirements.txt             # core: numpy, scipy, pandas, statsmodels, pillow
├── requirements-deep.txt        # optional: torch, transformers, chronos
├── code/
│   ├── tvs_core.py              # TVS-KF: state-space model, Kalman filter, RTS smoother,
│   │                            # hyper-parameter fitting, component metrics
│   ├── baselines_extra.py       # ETS-HW, DLinear, MLP, DM test, period estimation
│   ├── synth.py                 # synthetic data generators (5 regimes, band-limited processes)
│   ├── plot_utils.py            # plotting helpers (Pillow)
│   ├── run_main_synthetic.py    # main synthetic benchmark, 10 seeds, extended baselines
│   ├── run_identifiability.py   # separation-ratio scan and the kappa_T diagnostic
│   ├── run_sensitivity.py       # missing values / outliers / K / SNR sensitivity
│   ├── run_nonharmonic.py       # non-harmonic seasonal shapes (5 harmonics)
│   ├── run_multiseason.py       # daily + weekly multi-seasonal extension
│   ├── run_large_scale.py       # hourly ElecDemand multi-seasonal benchmark
│   ├── run_large_scale_ar.py    # AR(1) residual extension on ElecDemand
│   ├── run_real.py              # 11 public real datasets
│   ├── run_mlp_extra.py         # merges MLP records into the result JSONs
│   ├── run_dm_tests.py          # Diebold-Mariano tests
│   ├── run_holm.py              # Holm-corrected DM tests (Tables 4 and 11)
│   ├── run_decision_eval.py     # asymmetric-loss decision-oriented evaluation
│   ├── run_leakage.py           # causal vs smoother/full-sample leakage diagnostic
│   ├── run_leakage_all.py       # future-perturbation test for all 11 methods (Table A1)
│   ├── run_leakage_multi.py     # multi-origin pass rates, 3 series x 10 origins (Table A3)
│   ├── deep_baselines.py        # compact PatchTST / N-BEATS (PyTorch)
│   ├── run_deep_synthetic.py    # deep baselines on synthetic data
│   ├── run_deep_real.py         # deep baselines on real data
│   ├── chronos_baseline.py      # zero-shot Chronos-T5-Tiny wrapper
│   ├── run_chronos_real.py      # Chronos zero-shot on the 11 real datasets
│   ├── run_chronos_large.py     # Chronos multi-step evaluation on ElecDemand
│   ├── make_tables.py           # Tables 1-11
│   ├── make_deep_tables.py      # Tables 12-14
│   ├── make_figures.py          # Figures 1-12
│   └── paper_build/             # manuscript tooling only, not needed to reproduce results
└── data/                        # 11 real series + auxiliary data
```

`code/paper_build/` groups the scripts that assemble the manuscript itself
(`md_to_docx.py`, `revise_paper*.py`, `add_more_figures.py`). They are included
for transparency and are not part of the reproduction path.

---

## Reproducing the tables and figures

| Output | Script | Runtime | Needs |
|---|---|---|---|
| Tables 1-4 (synthetic benchmark) | `run_main_synthetic.py` | ~10 min | core |
| Table 5 (identifiability scan) | `run_identifiability.py` | ~3-4 min | core |
| Tables 6-7 (K / SNR sensitivity) | `run_sensitivity.py` | ~5 min | core |
| Table 8 (leakage diagnostic) | `run_leakage.py` | ~30 s | core |
| Tables 9-10 (real data) | `run_real.py` | ~40 s | core |
| Table 11 (Holm-corrected DM) | `run_holm.py` | ~1 min | core |
| Tables 12-14 (deep / foundation) | `run_deep_synthetic.py`, `run_deep_real.py`, `make_deep_tables.py` | ~10 min | deep |
| Table A1 (single-origin perturbation) | `run_leakage_all.py` | ~5 min | deep |
| Table A2 (trust checklist) | static, assembled by `make_tables.py` | - | core |
| Table A3 (multi-origin pass rates) | `run_leakage_multi.py` | ~10 min | deep |
| Figures 1-12 | `make_figures.py` | ~1 min | core |

Order matters for two steps: run `run_main_synthetic.py` and `run_real.py`
**before** `run_mlp_extra.py`, which appends MLP records to
`results/main_synthetic_v2.json` and `results/real_results_v2.json`.

Every experiment uses fixed seeds (0-9 for synthetic regimes, 0-4 for the
identifiability scan); no result in the paper depends on an unseeded run.

---

## Data

All eleven real series are public. Ten are distributed with R data packages
(Rdatasets; the `fpp2` series) and the bike-sharing series comes from the UCI
repository. `ElecDemand` is obtained by aggregating half-hourly electricity
demand to daily observations; the aggregation is part of `run_large_scale.py`.
No new data were collected for this study.

| Series | T | Period | Source |
|---|---|---|---|
| Airline | 144 | 12 | R `forecast` |
| Car sales | 108 | 12 | R datasets |
| A10 | 204 | 12 | R `fpp2` |
| US electricity (usmelec) | 486 | 12 | R `fpp2` |
| AusBeer | 218 | 4 | R `fpp2` |
| Qcement | 233 | 4 | R `fpp2` |
| Nottem | 240 | 12 | R datasets |
| Bike sharing | 731 | 7 | UCI |
| ElecDemand | 365 | 7 | aggregated, see above |
| UKgas | 108 | 4 | R datasets |
| USAccDeaths | 72 | 12 | R datasets |

---

## Notes

- Plotting uses **Pillow** rather than matplotlib; this is why figure scripts
  look unusual. The generated PNGs are the ones used in the manuscript.
- `requirements.txt` and `requirements-deep.txt` are kept separate on purpose:
  the core experiments run on CPU without PyTorch, and reviewers should be able
  to reproduce Tables 1-11 without installing a deep-learning stack.
- PatchTST and N-BEATS are **compact** implementations (small `d_model`,
  few layers) used to probe whether decomposition still helps under a neural
  backbone. They are not the original-scale models, and the README does not
  claim otherwise.
- The future-perturbation invariance test can be run as a unit test on any
  pipeline: perturb `y_{t+1:T}`, rerun everything, and assert the output at
  time `t` is unchanged.

## License

MIT. See `LICENSE`.

## Citation

If you use this code, please cite the manuscript; a `CITATION.cff` will be
added once the paper is accepted.

```bibtex
@software{tvs_kf_2026,
  author       = {<Author One>},
  title        = {Trustworthy Time-Varying Seasonal Decomposition},
  year         = {2026},
  version      = {v1.0-submission},
  url          = {https://github.com/zhandou123shuang/tvs}
}
```
