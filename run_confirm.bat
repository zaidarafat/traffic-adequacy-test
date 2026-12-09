@echo off
REM usage: run_confirm.bat geant   (or cesnet_subnets, abilene, telecom_italia)
if "%1"=="" (echo usage: run_confirm.bat DATASET & exit /b 1)
python 14_get_confirmation.py --dataset %1
if errorlevel 1 exit /b 1
python 02_generate.py --data data/%1.npz --mode full
python 12_real_test.py --data data/%1.npz
python 06_defect_benchmark.py --data data/%1.npz --mode full --published 5
python 13_horizon_check.py data/%1.npz
echo.
echo CONFIRMATION %1 DONE
