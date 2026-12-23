@echo off
REM Lance l'application web LecturePlaque puis ouvre le navigateur.
cd /d "%~dp0"
echo Demarrage de LecturePlaque (chargement des modeles, quelques secondes)...
start "" /b cmd /c "timeout /t 6 >nul & start http://localhost:8000"
".venv\Scripts\python.exe" -m uvicorn app.main:app --port 8000
pause
