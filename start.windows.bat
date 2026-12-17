@echo off
setlocal

rem Some dependency paths exceed MAX_PATH even with a short install directory.
call :check_long_paths
if "%LONG_PATHS_STATE%"=="enabled" goto initialize
if "%LONG_PATHS_STATE%"=="disabled" goto offer_fix
if "%LONG_PATHS_STATE%"=="missing" goto offer_fix
if "%LONG_PATHS_STATE%"=="unexpected" (
    echo LongPathsEnabled has an unexpected type or value. Please ask your administrator to check it.
    goto preflight_exit
)

echo Could not determine whether Windows long paths are enabled.
choice /C YN /M "Continue with installation anyway"
if errorlevel 2 goto preflight_exit
if errorlevel 1 goto initialize
goto preflight_exit

:offer_fix
echo Windows long paths are not enabled. They are required to install Learn2RAG dependencies.
rem Let Windows request administrator approval for the HKLM change after consent.
choice /C YN /M "Open enable-long-paths.reg to enable them"
if errorlevel 2 goto preflight_exit
if not errorlevel 1 goto preflight_exit
if not exist "%~dp0enable-long-paths.reg" (
    echo enable-long-paths.reg is missing from the Learn2RAG folder.
    goto preflight_exit
)
rem start may retain choice's ERRORLEVEL, so verify the registry instead of its return code.
start "" "%~dp0enable-long-paths.reg"
echo After completing or cancelling the Windows registry prompts, press any key here.
pause >nul
call :check_long_paths
if "%LONG_PATHS_STATE%"=="enabled" (
    rem Windows caches this setting per process, so install from a fresh launch.
    echo Windows long paths are enabled. Please run start.bat again.
    pause
    exit /b 0
)
echo Windows long paths could not be verified as enabled. Please ask your administrator for help.
goto preflight_exit

:preflight_exit
echo Press any key to close this window.
pause >nul
exit /b 1

:initialize
echo Initializing, please wait...
.\configurator learn2rag.noop
if %ERRORLEVEL% neq 0 goto cleanup

echo Downloading the embedding model, the first time this takes a while...
.\configurator learn2rag.download_models
if %ERRORLEVEL% neq 0 echo Downloading the embedding model failed, imports will try again

echo Starting Learn2RAG...
.\configurator

goto :eof

:cleanup
echo ========================================
echo Initialization failed. Cleaning up, please try to run it again
.\configurator self remove
exit /b 1

:check_long_paths
rem Only a successful key listing without the value proves it is missing.
set "LONG_PATHS_STATE=missing"
for /f "tokens=1,2,3" %%A in ('reg query "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" 2^>nul ^& if errorlevel 1 echo __L2R_QUERY_FAILED__') do (
    if "%%A"=="__L2R_QUERY_FAILED__" set "LONG_PATHS_STATE=unknown"
    if /i "%%A"=="LongPathsEnabled" (
        set "LONG_PATHS_STATE=unexpected"
        if /i "%%B"=="REG_DWORD" (
            if /i "%%C"=="0x1" set "LONG_PATHS_STATE=enabled"
            if /i "%%C"=="0x0" set "LONG_PATHS_STATE=disabled"
        )
    )
)
exit /b 0
