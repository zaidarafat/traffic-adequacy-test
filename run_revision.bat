@echo off
REM Paper 1, major revision (supervisor's review, 9 Dec 2026).
REM   20_dgan_long.py      DoppelGANger with the settings of the original paper, whole horizon as one sequence (GPU)
REM   12_real_test.py      evaluates the new generator with the frozen test and the published metrics (GPU)
REM   17_real_baselines.py new baselines, estimator variants and queueing (QoS) statistics on real data (CPU)
REM Every step can be restarted: finished parts are skipped.
pip install scikit-learn PyWavelets gretel-synthetics --no-deps >nul 2>&1
for %%d in (cesnet_institutions cesnet_subnets geant abilene) do (
  python 20_dgan_long.py --data data/%%d.npz
  python 12_real_test.py --data data/%%d.npz
  python 17_real_baselines.py --data data/%%d.npz --workers 3
  echo REVISION %%d DONE
)
python 20_dgan_long.py --data data/telecom_italia.npz
python 12_real_test.py --data data/telecom_italia.npz
python 17_real_baselines.py --data data/telecom_italia.npz --workers 2
echo REVISION telecom_italia DONE
echo.
echo ALL REVISION RUNS DONE
pause
