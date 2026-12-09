@echo off
python 00_check_env.py
python 01_get_data.py --demo
python 02_generate.py --data data/demo.npz --mode quick
python 03_evaluate.py --data data/demo.npz --mode quick
echo.
echo TEST FINISHED - send the logs folder
pause
