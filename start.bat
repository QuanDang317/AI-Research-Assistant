@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ============================================================
echo   AI Research Assistant - Quick Launcher
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [LOI] Khong tim thay moi truong ao .venv\Scripts\python.exe
    echo Hay chay lenh sau de cai dat:
    echo   python -m venv .venv
    echo   .\.venv\Scripts\pip install -r backend\requirements.txt
    echo.
    pause
    exit /b 1
)

set "PYTHONPATH=%~dp0backend"
set "APP_URL=http://127.0.0.1:8000/app"
set "HEALTH_URL=http://127.0.0.1:8000/health"

if not exist ".env" (
    echo [CANH BAO] Chua tim thay file .env. Sao chep .env.example thanh .env va dien GEMINI_API_KEY de bat Gemini LLM ^(he thong van chay duoc o che do fallback^).
    echo.
) else (
    powershell -NoProfile -Command "$lines = Get-Content '.env' -ErrorAction SilentlyContinue; $hasKey = $false; foreach($l in $lines){ if($l -match '^\s*GEMINI_API_KEY\s*=\s*(\S+)'){ $val = $Matches[1].Trim(); if($val -and $val -ne 'your_gemini_api_key_here'){ $hasKey = $true } } }; if(-not $hasKey){ Write-Host '[CANH BAO] GEMINI_API_KEY trong .env dang de trong hoac chua cau hinh. Ung dung van khoi dong nhung se dung che do trich xuat cuc bo.' -ForegroundColor Yellow; Write-Host '' }"
)

echo [*] Kiem tra cong 8000...
powershell -NoProfile -Command "$pids = @(Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | Where-Object { $_ -gt 0 }); foreach($p in $pids){ $proc = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $p) -ErrorAction SilentlyContinue; if($proc -and $proc.CommandLine -match '(?i)(uvicorn|python)'){ Write-Host ('[!] Phat hien tien trinh Python/Uvicorn cu tren cong 8000 (PID: ' + $p + '). Dang dung...'); Stop-Process -Id $p -Force -ErrorAction SilentlyContinue; Start-Sleep -Milliseconds 300 } elseif($proc) { Write-Host ('[CANH BAO] Cong 8000 dang duoc su dung boi tien trinh khac (' + $proc.Name + ', PID: ' + $p + '). Khong tu dong tat.') -ForegroundColor Yellow } }"

echo [*] Dang khoi dong server (cho vai giay de tai ket noi/fallback)...
echo [*] Ung dung web:              %APP_URL%
echo [*] Tai lieu API (Swagger):    http://127.0.0.1:8000/docs
echo [*] Tai khoan demo (local):    demo@research.local / DemoResearch#2026
echo [*] Nhan Ctrl+C trong cua so nay de dung server.
echo.

REM Doi den khi /health san sang (200 OK) roi moi tu dong mo trinh duyet
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 90;$i++){try{$r=Invoke-WebRequest -UseBasicParsing '%HEALTH_URL%' -TimeoutSec 2;if($r.StatusCode -eq 200){Start-Process '%APP_URL%';break}}catch{};Start-Sleep -Milliseconds 500}"

".venv\Scripts\python.exe" -m uvicorn app.main:app --app-dir "%~dp0backend" --host 127.0.0.1 --port 8000 --reload
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [LOI] Server dung dot ngot voi ma loi %EXIT_CODE%.
    pause
)

endlocal
