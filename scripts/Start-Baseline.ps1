[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int] $Port = 8000
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $repoRoot 'models/baseline-runtime/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Baseline virtual environment not found at $python"
}
$toolsRoot = (Resolve-Path -LiteralPath (Join-Path $repoRoot 'models')).Path

$server = @'
import os
import sys
from pathlib import Path

os.environ['HF_HUB_CACHE'] = str(Path('models').resolve())
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['ANONYMIZED_TELEMETRY'] = 'False'
os.environ['LECTURE_RAG_MODE'] = 'baseline'

import uvicorn

from api_server import app
from utils import rag

rag.VECTORDB_DIR = sys.argv[1]
uvicorn.run(app, host='127.0.0.1', port=int(sys.argv[2]))
'@

# Keep Chroma writes isolated from the versioned index.
$runDir = (New-Item -ItemType Directory -Path (Join-Path $toolsRoot ('chroma-' + [guid]::NewGuid().ToString('N')))).FullName
Push-Location -LiteralPath $repoRoot
try {
    $indexCopy = Join-Path $runDir 'vectordb'
    Copy-Item -LiteralPath (Join-Path $repoRoot 'rag_output/vectordb') -Destination $indexCopy -Recurse
    & $python -B -u -X utf8 -c $server $indexCopy $Port
    if ($LASTEXITCODE -ne 0) {
        throw "Baseline server exited with code $LASTEXITCODE."
    }
} finally {
    Pop-Location
    $resolvedRunDir = (Resolve-Path -LiteralPath $runDir -ErrorAction SilentlyContinue).Path
    if ($resolvedRunDir -and [IO.Path]::GetDirectoryName($resolvedRunDir) -eq $toolsRoot -and [IO.Path]::GetFileName($resolvedRunDir) -match '^chroma-[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $resolvedRunDir -Recurse -Force
    }
}
