@echo off
setlocal
cd /d "%~dp0"
call Preparer-Python.cmd
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -c "from importlib.util import find_spec; raise SystemExit(not all(find_spec(name) for name in ('numpy', 'PIL', 'facenet_pytorch', 'cv2')))" >nul 2>&1
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto failed
)
rem Chemins relatifs pour Tcl/Tk lorsque Python est installe dans le projet.
for /d %%P in (".python\cpython-3.12-windows-*") do (
  if exist "%%~P\tcl\tcl8.6\init.tcl" (
    set "TCL_LIBRARY=.python/%%~nxP/tcl/tcl8.6"
    set "TK_LIBRARY=.python/%%~nxP/tcl/tk8.6"
  )
)
set "TORCH_HOME=%~dp0.modeles"
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Echec du lancement. Verifiez Python 3.12 64 bits et la connexion Internet.
pause
exit /b 1
