@echo off
rem build.bat - build the Windows demo -> windows\build\blackhole.exe
rem Needs: CUDA 12.x (CUDA_PATH set by the installer) and Visual Studio 2022 C++ tools (MSVC 14.3x/14.4x).
rem VS 2026 (MSVC 14.5x) is newer than CUDA 12.9 supports, so we pick the VS 2022 toolset on purpose.
setlocal
cd /d "%~dp0"

set ARCH=sm_61
set SRC=..\src
set OUT=build

if not defined CUDA_PATH (
    echo CUDA_PATH is not set - install the CUDA Toolkit first
    exit /b 1
)

rem ---- find Visual Studio 2022 (version 17.x) with the x64 C++ compiler, then load its environment
set VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe
set VSPATH=
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -products * -version [17.0^,18.0^) -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -latest -property installationPath`) do set VSPATH=%%i
if not defined VSPATH (
    echo Visual Studio 2022 C++ build tools not found
    exit /b 1
)
rem vcvars64.bat runs vswhere.exe by name, so put the installer folder on PATH
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
call "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
echo using MSVC %VCToolsVersion% from %VSPATH%

if not exist %OUT% mkdir %OUT%

rem ---- same flag split as the Linux Makefile
rem   CPU renderer: fast math + AVX2 + OpenMP   (g++: -O3 -march=native -ffast-math -fopenmp)
rem   reference   : strict IEEE, no contraction (g++: -fno-fast-math -ffp-contract=off)
set CLFLAGS=/nologo /std:c++17 /EHsc /utf-8 /W3 /D_CRT_SECURE_NO_WARNINGS /I%SRC%
set CL_FAST=%CLFLAGS% /O2 /arch:AVX2 /fp:fast /openmp
set CL_REF=%CLFLAGS% /O2 /fp:strict /openmp
set NVFLAGS=-std=c++17 -O3 -arch=%ARCH% -I%SRC% -Xcompiler "/utf-8 /EHsc" -Xptxas -v -Wno-deprecated-gpu-targets

echo [1/6] render_ref.cpp (strict reference)
cl %CL_REF% /c %SRC%\render_ref.cpp /Fo%OUT%\render_ref.obj || goto :fail
echo [2/6] render_cpu.cpp
cl %CL_FAST% /c %SRC%\render_cpu.cpp /Fo%OUT%\render_cpu.obj || goto :fail
echo [3/6] main_win32.cpp
cl %CL_FAST% /c main_win32.cpp /Fo%OUT%\main_win32.obj || goto :fail
echo [4/6] kernel_baseline.cu (IEEE math)
"%CUDA_PATH%\bin\nvcc" %NVFLAGS% -c %SRC%\kernel_baseline.cu -o %OUT%\kernel_baseline.obj 2> %OUT%\ptxas_baseline.log || (type %OUT%\ptxas_baseline.log & goto :fail)
findstr /c:"registers" %OUT%\ptxas_baseline.log
echo [5/6] kernel_optimized.cu (--use_fast_math)
"%CUDA_PATH%\bin\nvcc" %NVFLAGS% --use_fast_math -c %SRC%\kernel_optimized.cu -o %OUT%\kernel_optimized.obj 2> %OUT%\ptxas_optimized.log || (type %OUT%\ptxas_optimized.log & goto :fail)
findstr /c:"registers" %OUT%\ptxas_optimized.log
echo [6/6] render_cuda.cu + link
"%CUDA_PATH%\bin\nvcc" %NVFLAGS% -c %SRC%\render_cuda.cu -o %OUT%\render_cuda.obj 2> %OUT%\ptxas_host.log || (type %OUT%\ptxas_host.log & goto :fail)

link /nologo /OUT:%OUT%\blackhole.exe %OUT%\main_win32.obj %OUT%\render_cpu.obj %OUT%\render_ref.obj ^
    %OUT%\render_cuda.obj %OUT%\kernel_baseline.obj %OUT%\kernel_optimized.obj ^
    /LIBPATH:"%CUDA_PATH%\lib\x64" cudart_static.lib opengl32.lib user32.lib gdi32.lib || goto :fail

echo.
echo OK: %~dp0%OUT%\blackhole.exe
exit /b 0

:fail
echo BUILD FAILED
exit /b 1
