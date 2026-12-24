@echo off
call "%~dp0start_champions.cmd" --vs-ama %*
exit /b %errorlevel%
