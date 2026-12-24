@echo off
setlocal

pushd "%~dp0" || goto :directory_error
python --version >nul 2>&1
if not errorlevel 1 goto :run_python
py -3 --version >nul 2>&1
if not errorlevel 1 goto :run_launcher

echo Python 3 was not found. Install Python or add it to PATH.
set "result=1"
goto :finish

:run_python
python -B champions.py --auto %*
set "result=%errorlevel%"
goto :finish

:run_launcher
py -3 -B champions.py --auto %*
set "result=%errorlevel%"

:finish
popd
if not "%result%"=="0" (
    echo.
    echo Champions auto play exited with code %result%.
    pause
)
exit /b %result%

:directory_error
echo Could not open the Champions project folder.
pause
exit /b 1
