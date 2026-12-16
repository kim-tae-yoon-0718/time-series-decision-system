@rem #@title Time series ML - reproduce the portfolio
@rem #@markdown Install the local environment, run the simulation and open the HTML report.
@echo off
rem Keep the current folder independent of the shortcut location.
cd /d "%~dp0"
rem Use the Python launcher if an eligible interpreter is installed.
for %%V in (3.10 3.11 3.12) do (
  rem Test the requested Python version without changing the default.
  py -%%V -V >nul 2>&1
  rem Keep the first compatible version.
  if not errorlevel 1 (
    rem Remember the launcher and version for the next command.
    set "TS_PYTHON=py -%%V"
    rem Skip further detection.
    goto run
  )
)
rem Fall back to a standalone Python installation.
set "TS_PYTHON=python"
rem Check the interpreter on PATH.
python -V >nul 2>&1
rem Explain the installation prerequisite.
if errorlevel 1 (
  echo Install Python 3.10 - 3.12 from https://www.python.org/downloads/ and retry.
  pause
  exit /b 1
)
:run
rem The Python launcher creates only a project-local environment.
%TS_PYTHON% -B -X utf8 start.py
rem Keep troubleshooting details visible if anything fails.
if errorlevel 1 pause
