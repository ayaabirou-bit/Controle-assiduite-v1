@echo off
cd /d "%~dp0"
call Preparer-Python.cmd
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo Installation terminee. Ouvrez Demarrer.cmd.
pause
exit /b 0
:failed
echo Echec de l'installation. Verifiez Python 3.12 64 bits et la connexion Internet.
pause
exit /b 1
