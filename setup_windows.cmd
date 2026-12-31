@echo off
setlocal
cd /d "%~dp0"
if errorlevel 1 goto failed
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONNOUSERSITE=1"
set "GDAL_DATA="
set "PROJ_LIB="
set "PROJ_DATA="
set "VIRTUAL_ENV="
set "CONDA_PREFIX="
set "BASE=_runtime\python\python.exe"
set "URL=https://releases.astral.sh/github/python-build-standalone/releases/download/20251031/cpython-3.9.25%%2B20251031-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
set "HASH=6898722ab4242e304daf1490e2545bee7e7befacef82a9362f9496c0ee616ece"
if not exist "sar\assets\circlenet-b4.npz" (
 echo Missing CircleNet model. See docs\models.md for the release status.
 goto failed
)
if not exist "_runtime" mkdir "_runtime"
if exist "_runtime\ready-%HASH%" if exist "%BASE%" goto runtime
echo Retrieving the local Python 3.9.25 runtime for Windows x64.
"%SystemRoot%\System32\curl.exe" -fsSL --proto "=https" --proto-redir "=https" --retry 4 -o "_runtime\python.tar.gz" "%URL%"
if errorlevel 1 goto failed
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command "if ((Get-FileHash -Algorithm SHA256 -LiteralPath '_runtime\python.tar.gz' -ErrorAction Stop).Hash -ne $env:HASH) { exit 1 }"
if errorlevel 1 goto failed
"%SystemRoot%\System32\tar.exe" -xzf "_runtime\python.tar.gz" -C "_runtime"
if errorlevel 1 goto failed
if not exist "%BASE%" goto failed
echo verified>"_runtime\ready-%HASH%"
del "_runtime\python.tar.gz"
:runtime
"%BASE%" -I -B -u -X utf8 tools\install.py
if errorlevel 1 goto failed
echo Ready. Run sar.cmd doctor to exercise all twelve networks on your GPU.
if /i not "%~1"=="--no-pause" pause
exit /b 0
:failed
echo Setup stopped. See the message above. Rerun this file to retry.
if /i not "%~1"=="--no-pause" pause
exit /b 1
