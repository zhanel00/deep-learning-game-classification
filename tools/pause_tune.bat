@echo off
rem Folders are found from this file's location (repo\tools), so the project can live anywhere.
set "ROOT=%~dp0..\.."
rem Pause tuning after the CURRENT run finishes (up to ~10 min). Resume with resume_tune.bat.
type nul > "%ROOT%\outputs\tuning\PAUSE"
echo Tuning will pause after the current run. Watch outputs\tuning\tune_log.txt for "PAUSE".
timeout /t 5
