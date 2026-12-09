@echo off
REM Published generators (DoppelGANger via gretel-synthetics, Diffusion-TS official code) on all five datasets
pip install gretel-synthetics --no-deps
pip install category_encoders einops
if not exist data\demo.npz python 01_get_data.py --demo
python 15_published_generators.py --data data/demo.npz --mode quick
if errorlevel 1 (echo QUICK TEST FAILED - send logs\15_published_generators_demo_quick.log & pause & exit /b 1)
for %%d in (cesnet_institutions cesnet_subnets geant abilene telecom_italia) do (
  python 15_published_generators.py --data data/%%d.npz --mode full
  python 12_real_test.py --data data/%%d.npz
  echo PUBLISHED GENERATORS %%d DONE
)
echo.
echo ALL PUBLISHED GENERATORS DONE
pause
