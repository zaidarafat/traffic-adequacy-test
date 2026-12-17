# Calibrated adequacy testing of synthetic aggregated traffic volume series

Code for the paper

> Z. Arafat and M. Ronkin, "Calibrated Assessment of the Suitability of Synthetic Network Traffic Series under Long-Range Dependence and Limited Real Data"
> (manuscript, 2026).

The repository contains the adequacy criteria, the calibrated test, the defect-injection benchmark,
the evaluation-horizon check, all generators (classical, neural and the published DoppelGANger and
Diffusion-TS implementations), the comparison with published evaluation metrics, and the scripts
that export the six public datasets, and the analyses added in the revision (strong baselines, downstream
queueing experiment over many sources, estimator sensitivity, Proposition 1 on non-stationary series, and
DoppelGANger with the settings of its paper).

## Contents

| Path | Purpose | Paper |
|---|---|---|
| `trafficfid/series_criteria.py` | eight adequacy criteria (KS, W1, ACF, H, VT, alpha, MMD, PROF) and the fluid queue | Sec. 3.2, 4.4 |
| `trafficfid/estimators.py` | Hurst (DFA, wavelet) and Hill estimators | Sec. 3.2 |
| `trafficfid/twin.py` | statistical twin and the eight defects | Sec. 3.5 |
| `trafficfid/classical.py`, `trafficfid/neural.py` | IID, SEAS-IID, SEAS-AR1, SEAS-fGn; RGAN, TVAE, DDPM, DeepAR | Sec. 4.2 |
| `trafficfid/published_generators.py` | DoppelGANger (gretel-synthetics) and Diffusion-TS (official code) | Sec. 4.2 |
| `trafficfid/published_metrics.py` | discriminative/predictive score, Context-FID, precision/recall, authenticity | Sec. 4.3 |
| `trafficfid/baselines.py` | baselines: H alone (local Whittle, wavelet, DFA), Hill index, multi-scale MMD, classifier two-sample tests | Sec. 4.3 |
| `00_check_env.py` | checks packages and GPU | |
| `01_get_data.py` | CESNET-TimeSeries24 institutions (development data and pool) | Sec. 4.1 |
| `14_get_confirmation.py` | CESNET subnets, GEANT, Abilene, Telecom Italia (confirmation data) | Sec. 4.1 |
| `22_get_ilager.py` | network traffic of data-center hosts (Ilager et al., UCC 2023; confirmation data) | Sec. 4.1, Suppl. S1.4 |
| `02_generate.py`, `15_published_generators.py` | train all generators, 3 synthetic series per source | Sec. 4.2 |
| `20_dgan_long.py` | DoppelGANger with the settings of its paper and whole-horizon generation (DGAN-long) | Sec. 4.2, Table 8 |
| `06_defect_benchmark.py` | defect-injection benchmark (Table 5, Fig. 3) | Sec. 5.1 |
| `16_benchmark_baselines.py` | baselines on the benchmark with the same null and candidates (Table 6) | Sec. 5.1 |
| `21_published_equal_null.py` | published metrics on the benchmark with the null size of the proposed test | Sec. 5.1 |
| `12_real_test.py` | calibrated test on real data with the pooled null (Tables 7 and 8, Supplementary Tables S3 and S7) | Sec. 5.2, 5.3 |
| `17_real_baselines.py` | baselines, estimator variants and fluid-queue (QoS) statistics on real data | Sec. 5.3, 5.5, 5.6 |
| `18_revision_analysis.py` | balanced accuracy of all tests, exchangeability diagnostics, downstream experiment (Table 9), estimator sensitivity (Supplementary Table S5) | Sec. 5.3, 5.5, 5.6 |
| `23_limited_real_data.py` | the test with pools of 10-500 real sources, full and reduced (H + alpha) criterion sets (Table S8) | Sec. 5.8 |
| `24_tstr.py` | train on synthetic, test on real: forecasting utility of every generator and its link to the test (Table 10) | Sec. 5.7 |
| `13_horizon_check.py` | empirical check of Proposition 1 (Fig. 4) | Sec. 5.4 |
| `19_horizon_nonstationary.py` | Proposition 1 on non-stationary series, simulation and real data (Supplementary Table S4) | Sec. 5.4 |
| `03_evaluate.py`, `04_followup.py`, `05_published_metrics.py` | first development run (overlapping-window tolerances), kept for transparency | Sec. 4.5, App. A |
| `results_summary/` | summary tables of every run reported in the paper | |

Every script starts with a header that states what it does and, where relevant, the date on which the
analysis was fixed and what was changed after seeing development results.

## Installation

Python 3.10 or newer; a CUDA GPU is recommended for the neural generators (the experiments used an
NVIDIA Quadro P2000, 5 GB).

    pip install -r requirements.txt
    pip install gretel-synthetics --no-deps      # DoppelGANger (only for 15_published_generators.py)
    python 00_check_env.py

Diffusion-TS is downloaded from its official repository into `third_party/` on first use.

## Reproducing the paper

Pipeline test on a synthetic stand-in (minutes, CPU):

    python 01_get_data.py --demo
    python 02_generate.py --data data/demo.npz --mode quick
    python 15_published_generators.py --data data/demo.npz --mode quick
    python 12_real_test.py --data data/demo.npz --published 0

Development data (CESNET institutions):

    python 01_get_data.py
    python 01_get_data.py --n 1000 --out data/cesnet_institutions_pool.npz
    python 02_generate.py --data data/cesnet_institutions.npz --mode full
    python 15_published_generators.py --data data/cesnet_institutions.npz --mode full
    python 06_defect_benchmark.py --data data/cesnet_institutions.npz --mode full --published 10
    python 12_real_test.py --data data/cesnet_institutions.npz
    python 13_horizon_check.py data/cesnet_institutions.npz

Confirmation data (methods frozen; `DATASET` = `cesnet_subnets`, `geant`, `abilene`, `telecom_italia`):

    python 14_get_confirmation.py --dataset DATASET
    python 02_generate.py --data data/DATASET.npz --mode full
    python 15_published_generators.py --data data/DATASET.npz --mode full
    python 12_real_test.py --data data/DATASET.npz
    python 06_defect_benchmark.py --data data/DATASET.npz --mode full --published 5
    python 13_horizon_check.py data/DATASET.npz

Data-center hosts (added 15 Dec 2026, same frozen pipeline; `run_ilager_hosts.bat`; needs
`dataset1_combined.csv` from Zenodo, doi 10.5281/zenodo.10069401):

    python 22_get_ilager.py --csv path/to/dataset1_combined.csv
    then the confirmation and revision steps above with DATASET = ilager_hosts

Analyses for the limited-data and training experiments (17 Dec 2026; `run_tstr.bat`):

    python 23_limited_real_data.py
    python 24_tstr.py --data data/DATASET.npz --workers 3
    python 24_tstr.py --all

Revision analyses (every dataset; `run_revision.bat`, `run_revision_2.bat`):

    python 20_dgan_long.py --data data/DATASET.npz
    python 12_real_test.py --data data/DATASET.npz
    python 16_benchmark_baselines.py --data data/DATASET.npz
    python 17_real_baselines.py --data data/DATASET.npz
    python 18_revision_analysis.py --data data/DATASET.npz
    python 18_revision_analysis.py --all
    python 19_horizon_nonstationary.py --part A
    python 19_horizon_nonstationary.py --part B --data data/DATASET.npz
    python 21_published_equal_null.py --data data/cesnet_institutions.npz

On Windows the same sequences are in the `run_*.bat` files. Results are written to
`results/<dataset>/`, logs to `logs/`. Every script can be stopped and restarted; finished parts are
skipped.

## Data

All datasets are public and are downloaded with the [CESNET TS-Zoo](https://github.com/CESNET/cesnet-tszoo)
library: CESNET-TimeSeries24 (Koumar et al., *Sci. Data*, 2025), GEANT (Uhlig et al., *CCR*, 2006),
Abilene (Zhang et al., *SIGMETRICS*, 2003) and the Telecom Italia Big Data Challenge, Milan
(Barlacchi et al., *Sci. Data*, 2015). The data-center host records (Ilager et al., *UCC*, 2023) are
downloaded from Zenodo (doi 10.5281/zenodo.10069401). The data are not redistributed here.

## Licence

MIT (see `LICENSE`). Diffusion-TS is MIT-licensed by its authors and is downloaded, not included;
gretel-synthetics is installed from PyPI under its own licence.

## Citation

See `CITATION.cff`. Contact: Zaid Arafat, zaid.q@uokerbala.edu.iq.
