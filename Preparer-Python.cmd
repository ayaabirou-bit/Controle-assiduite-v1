@echo off
setlocal
if exist ".venv\Scripts\python.exe" exit /b 0

rem Interpreteur portable installe dans ce projet.
for /d %%P in (".python\cpython-3.12-windows-*") do (
  if exist "%%~P\python.exe" (
    "%%~P\python.exe" -m venv .venv
    exit /b
  )
)

rem Emplacements par defaut de l'installation officielle.
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
  "%LocalAppData%\Programs\Python\Python312\python.exe" -m venv .venv
  exit /b
)
if exist "%ProgramFiles%\Python312\python.exe" (
  "%ProgramFiles%\Python312\python.exe" -m venv .venv
  exit /b
)
where py.exe >nul 2>&1
if not errorlevel 1 (
  py -3.12 -c "import struct; assert struct.calcsize('P') == 8" >nul 2>&1
  if not errorlevel 1 (
    py -3.12 -m venv .venv
    exit /b
  )
)
for /f "delims=" %%P in ('where python.exe 2^>nul') do (
  if /i not "%%P"=="%LocalAppData%\Microsoft\WindowsApps\python.exe" (
    "%%P" -c "import sys,struct; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8" >nul 2>&1
    if not errorlevel 1 (
      "%%P" -m venv .venv
      exit /b
    )
  )
)
echo Python 3.12 64 bits est introuvable.
echo Installez "Windows installer (64-bit)" depuis cette page :
echo https://www.python.org/downloads/release/python-31210/
echo Gardez l'option Tcl/Tk et relancez ce script apres l'installation.
exit /b 2
