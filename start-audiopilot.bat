@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if exist "%USERPROFILE%\.cargo\bin" (
  set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
)

set "WINGET_MINGW=%LOCALAPPDATA%\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.MSVCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin"

if exist "%WINGET_MINGW%\gcc.exe" (
  set "PATH=%WINGET_MINGW%;%PATH%"
  echo Starting AudioPilot in hot-reload dev mode [MinGW GNU] ^(Vite :1420 + Desktop Window^)...
  npm run tauri dev -- --target x86_64-pc-windows-gnu
) else (
  echo Starting AudioPilot in hot-reload dev mode ^(Vite :1420 + Desktop Window^)...
  npm run tauri dev
)

if errorlevel 1 (
  echo.
  echo AudioPilot dev exited with an error.
  pause
)
endlocal
