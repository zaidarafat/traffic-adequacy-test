@echo off
REM Paper 1, major revision, part 2 (9 Dec 2026): published metrics on the benchmark with the same null size as the
REM proposed test (199 twin samples), development data (CESNET), 10 twins x 3 replicates as in the original benchmark.
REM About 3-4 hours on the GPU. Can be restarted: finished twins are skipped.
python 21_published_equal_null.py --data data/cesnet_institutions.npz
echo.
echo REVISION PART 2 DONE
pause
