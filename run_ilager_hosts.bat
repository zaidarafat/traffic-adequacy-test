@echo off
REM Paper 1, additional confirmation dataset (pre-specified 15 Dec 2026): network traffic of 20 data-center hosts
REM (Ilager et al., UCC 2023; 10 min, 36 weeks; null pool of 57 hosts). Same pipeline, generators and frozen test as
REM the four confirmation datasets. Every step can be restarted: finished parts are skipped.
REM Needs ..\paper2_experiments\data\ilager\dataset1_combined.csv
pip install scikit-learn PyWavelets gretel-synthetics --no-deps >nul 2>&1
python 22_get_ilager.py
if errorlevel 1 exit /b 1
python 02_generate.py --data data/ilager_hosts.npz --mode full
python 15_published_generators.py --data data/ilager_hosts.npz --mode full --only DGAN
python 20_dgan_long.py --data data/ilager_hosts.npz
python 12_real_test.py --data data/ilager_hosts.npz
python 06_defect_benchmark.py --data data/ilager_hosts.npz --mode full --published 5
python 16_benchmark_baselines.py --data data/ilager_hosts.npz --workers 3
python 13_horizon_check.py data/ilager_hosts.npz
python 17_real_baselines.py --data data/ilager_hosts.npz --workers 3
python 18_revision_analysis.py --data data/ilager_hosts.npz
echo.
echo ILAGER HOSTS DONE (send the folder results\ilager_hosts without synthetic, and logs\*ilager_hosts*)
echo.
pause
