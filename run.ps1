$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pythonExecutable = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonExecutable)) {
    throw 'Chưa có .venv. Chạy python -m venv .venv rồi cài requirements.txt.'
}
$threadCount = if ($env:VN_ALPR_THREADS) { $env:VN_ALPR_THREADS } else { '1' }
$env:OPENBLAS_NUM_THREADS = $threadCount
$env:OMP_NUM_THREADS = $threadCount
$env:MKL_NUM_THREADS = $threadCount
$serverPort = if ($env:VN_ALPR_PORT) { [int]$env:VN_ALPR_PORT } else { 8502 }
if ($serverPort -lt 1 -or $serverPort -gt 65535) {
    throw 'VN_ALPR_PORT phải nằm trong khoảng 1–65535.'
}
Push-Location -LiteralPath $projectRoot
try {
    & $pythonExecutable -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port $serverPort --server.headless true --server.maxUploadSize 20 --browser.gatherUsageStats false
} finally {
    Pop-Location
}
