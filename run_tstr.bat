@echo off
REM Paper 1, revision for the dissertation topic (pre-specified 17 Dec 2026): train on synthetic, test on real.
REM CPU only (scikit-learn), about 1 hour in total. Every step can be restarted: finished sources are skipped.
pip install scikit-learn >nul 2>&1
for %%d in (cesnet_institutions cesnet_subnets geant abilene telecom_italia ilager_hosts) do (
  python 24_tstr.py --data data/%%d.npz --workers 3
  echo TSTR %%d DONE
)
python 24_tstr.py --all
echo.
echo ALL TSTR RUNS DONE (send results\tstr_combined\summary_tstr_all.txt)
echo.
pause
