@echo off
setlocal
cd /d "%~dp0"
if errorlevel 1 goto project_dir_error

set "PYTHON_EXE=C:\Users\21895\miniconda3\python.exe"
if not exist "%PYTHON_EXE%" goto python_missing

"%PYTHON_EXE%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if errorlevel 1 goto python_incompatible
"%PYTHON_EXE%" -c "import tkinter, numpy, scipy, skimage, matplotlib, PIL" >nul 2>nul
if errorlevel 1 goto dependencies_missing

"%PYTHON_EXE%" -B "%~dp0ui.py" %*
set "APP_EXIT=%ERRORLEVEL%"
if not "%APP_EXIT%"=="0" goto app_error
exit /b 0

:project_dir_error
echo Could not change to the Assignment 2 directory: "%~dp0"
goto show_error

:python_missing
echo The verified course Python was not found: "%PYTHON_EXE%"
echo Install the course environment at that path before launching the UI.
goto show_error

:python_incompatible
echo Python 3.11 or newer is required. The selected interpreter is: "%PYTHON_EXE%"
goto show_error

:dependencies_missing
echo The selected Python is missing a required UI/model dependency.
echo Check tkinter, numpy, scipy, scikit-image, matplotlib, and Pillow against requirements.txt.
echo Interpreter: "%PYTHON_EXE%"
goto show_error

:app_error
echo The UI exited with error code %APP_EXIT%.

:show_error
echo.
pause
exit /b 1
