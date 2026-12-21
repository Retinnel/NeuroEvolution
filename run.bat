@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title NeuroGame

rem --- найти cargo: PATH, затем CARGO_HOME, затем стандартная папка rustup ---
where cargo >nul 2>nul
if not errorlevel 1 goto have_cargo
if defined CARGO_HOME if exist "%CARGO_HOME%\bin\cargo.exe" set "PATH=%CARGO_HOME%\bin;%PATH%"
where cargo >nul 2>nul
if not errorlevel 1 goto have_cargo
if exist "%USERPROFILE%\.cargo\bin\cargo.exe" set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
where cargo >nul 2>nul
if not errorlevel 1 goto have_cargo
echo Не найден Rust (cargo). Установи его: https://rustup.rs  (подробности в README.md)
pause
exit /b 1

:have_cargo
if not exist target\release\neurogame.exe (
    echo Первая сборка игры займёт 5-15 минут, дальше запуск будет быстрым.
)

:menu
if not defined empty set empty=0
echo.
echo  ==========  NeuroGame  ==========
echo   1  Новый мир
echo   2  Продолжить автосейв          (saves\autosave.world)
echo   3  Продолжить быстрое сохранение (saves\quick.world)
echo   4  Эволюция без графики на ночь  (saves\long.world, 1 000 000 тиков)
echo   5  Открыть мир ночной эволюции   (saves\long.world)
echo   0  Выход
echo.
set "choice="
set /p "choice=Выбор: "
rem Пустой ввод три раза подряд (или закрытый ввод) — выход, чтобы меню не крутилось вечно.
if not defined choice (set /a empty+=1) else (set empty=0)
if %empty% GEQ 3 exit /b 0
if "%choice%"=="1" goto new_world
if "%choice%"=="2" goto autosave
if "%choice%"=="3" goto quick
if "%choice%"=="4" goto evolve
if "%choice%"=="5" goto open_long
if "%choice%"=="0" exit /b 0
goto menu

:new_world
cargo run --release -p neurogame
goto done

:autosave
if not exist saves\autosave.world goto no_save
cargo run --release -p neurogame -- saves\autosave.world
goto done

:quick
if not exist saves\quick.world goto no_save
cargo run --release -p neurogame -- saves\quick.world
goto done

:evolve
echo Эволюция идёт в этом окне, мир сохраняется каждые 50 000 тиков.
echo Остановить: Ctrl+C. Потом открыть результат пунктом 5.
if exist saves\long.world goto evolve_continue
cargo run --release -p sim --bin evolve -- --seed random --ticks 1000000 --report 10000 --save saves\long.world
goto done
:evolve_continue
echo Продолжаю saves\long.world
cargo run --release -p sim --bin evolve -- --load saves\long.world --ticks 1000000 --report 10000 --save saves\long.world
goto done

:open_long
if not exist saves\long.world goto no_save
cargo run --release -p neurogame -- saves\long.world
goto done

:no_save
echo Такого сохранения пока нет.
goto menu

:done
if errorlevel 1 (
    echo.
    echo Что-то пошло не так, сообщение об ошибке выше.
    pause
)
goto menu
