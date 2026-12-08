@echo off
REM A-Lab objects page (GARField split): click an object for its size in metres, measure, export.
REM Opens http://localhost:8791/ in the browser. Ctrl+C in this window to stop.

set "VIAL_PYTHON="
for %%P in (
  "%USERPROFILE%\anaconda3\python.exe"
  "C:\Users\Ceder-ALAB\anaconda3\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
  "%USERPROFILE%\miniconda3\python.exe"
  "C:\ProgramData\anaconda3\python.exe"
) do if not defined VIAL_PYTHON if exist %%~P set "VIAL_PYTHON=%%~P"
if not defined VIAL_PYTHON set "VIAL_PYTHON=python"

cd /d "%~dp0"
"%VIAL_PYTHON%" view_groups.py %*
echo.
pause
