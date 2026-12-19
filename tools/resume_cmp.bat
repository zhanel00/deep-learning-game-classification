@echo off
rem Folders are found from this file's location (repo\tools), so the project can live anywhere.
set "ROOT=%~dp0..\.."
rem Resume the model comparison: remove the pause flag and restart the driver.
rem Finished runs are skipped automatically. Progress: outputs\models\run_log.txt and Trackio.
rem A minimised window "run_cmp" appears - do NOT close it while training runs (closing it stops the driver).
if exist "%ROOT%\outputs\models\PAUSE" del "%ROOT%\outputs\models\PAUSE"
start "run_cmp" /min cmd /c ""%ROOT%\.venv\Scripts\python.exe" -u "%ROOT%\repo\scripts\3_train\run_cmp.py" >> "%ROOT%\outputs\models\driver_stdout.txt" 2>&1"
echo Model comparison resumed. Progress: outputs\models\run_log.txt
timeout /t 5
