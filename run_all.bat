@echo off
REM Daily RLCS pipeline for Windows Task Scheduler. Runs from this file's folder.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m src.run_all %*
exit /b %ERRORLEVEL%
