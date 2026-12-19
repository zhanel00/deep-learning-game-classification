@echo off
rem Folders are found from this file's location (repo\tools), so the project can live anywhere.
set "ROOT=%~dp0..\.."
rem Pause the model comparison after the CURRENT run finishes (a run is never cut in the middle).
rem The GPU is free once outputs\models\run_log.txt shows "PAUSE". Resume with resume_cmp.bat.
type nul > "%ROOT%\outputs\models\PAUSE"
echo Pause requested: training stops after the current run (up to ~10 min; scratch runs up to ~30 min).
timeout /t 5
