@echo off
setlocal
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONNOUSERSITE=1"
set "PROJ_LIB="
set "GDAL_DATA="
set "PROJ_DATA="
set "NVIDIA_TF32_OVERRIDE="
set "CUBLAS_WORKSPACE_CONFIG=:4096:8"
for %%K in (OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS) do set "%%K=1"
if not exist "%~dp0.venv\Scripts\python.exe" (
 echo Run setup_windows.cmd first.
 exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -I -B -u -X utf8 "%~dp0application.py" %*
exit /b %errorlevel%
