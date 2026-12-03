@echo off
REM Runs the whole project. Double-click, or run from PowerShell.
cd /d "%~dp0"
echo.
echo   Project: Do Tokenized Markets Lead?
echo   The stages run one after another. Do not close this window.
echo.
python run_all.py %*
echo.
echo   Finished. Results are in the resultats\ folder.
pause
