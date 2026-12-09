@echo off
python 01_get_data.py --n 1000 --out data/cesnet_institutions_pool.npz
python 12_real_test.py --data data/cesnet_institutions.npz
echo.
echo REAL TEST V3 DONE
pause
