@echo off
rem Folders are found from this file's location (repo\tools), so the project can live anywhere.
set "ROOT=%~dp0..\.."
rem Starts JupyterLab from the project venv (torch cu132). Choose kernel "Python (dssc, torch cu132)".
rem The demo notebook is repo\notebooks\experiment_demo.ipynb.
"%ROOT%\.venv\Scripts\jupyter-lab.exe" --notebook-dir "%ROOT%"
