# Installer for jailbreak-ai (https://github.com/51bodila/jailbreak-ai)
# Requires Windows PowerShell 5.1+, git, and Python 3.9+.

$ErrorActionPreference = 'Stop'

$repoUrl = 'https://github.com/51bodila/jailbreak-ai.git'
$targetDir = Join-Path $HOME 'jailbreak-ai'

# 1. Check git
$gitCmd = Get-Command git -ErrorAction SilentlyContinue
if (-not $gitCmd) {
    Write-Host 'ERROR: git was not found on your PATH.' -ForegroundColor Red
    Write-Host 'Install git first, then re-run this script:'
    Write-Host '  winget install -e --id Git.Git' -ForegroundColor Yellow
    exit 1
}

# 2. Check Python 3.9+
$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
$pythonOk = $false
$pythonVersion = ''

if ($pythonCmd) {
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $pyOut = & python -c "import sys; print('{0}.{1}'.format(sys.version_info[0], sys.version_info[1]))" 2>$null
    $pyExit = $LASTEXITCODE
    $ErrorActionPreference = $prevPref

    if ($pyExit -eq 0 -and $pyOut -match '^(\d+)\.(\d+)$') {
        $major = [int]$Matches[1]
        $minor = [int]$Matches[2]
        $pythonVersion = $pyOut.Trim()
        if ($major -gt 3 -or ($major -eq 3 -and $minor -ge 9)) {
            $pythonOk = $true
        }
    }
}

if (-not $pythonOk) {
    if ($pythonVersion) {
        Write-Host "ERROR: Python 3.9 or newer is required (found $pythonVersion)." -ForegroundColor Red
    } else {
        Write-Host 'ERROR: Python 3.9 or newer was not found on your PATH.' -ForegroundColor Red
    }
    Write-Host 'Install Python first, then re-run this script:'
    Write-Host '  winget install -e --id Python.Python.3.12' -ForegroundColor Yellow
    exit 1
}

# 3. Clone or update repository
if (Test-Path $targetDir) {
    if (Test-Path (Join-Path $targetDir '.git')) {
        Write-Host "Updating existing repository in $targetDir ..."
        & git -C $targetDir pull --ff-only
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ERROR: git pull failed in $targetDir." -ForegroundColor Red
            exit $LASTEXITCODE
        }
    } else {
        Write-Host "ERROR: $targetDir already exists and is not a git repository." -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "Cloning $repoUrl into $targetDir ..."
    & git clone $repoUrl $targetDir
    if ($LASTEXITCODE -ne 0) {
        Write-Host 'ERROR: git clone failed.' -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

# 4. Print next steps
Write-Host ''
Write-Host '+--------------------------------------------------------------+' -ForegroundColor Cyan
Write-Host '| jailbreak-ai is ready!                                       |' -ForegroundColor Cyan
Write-Host '+--------------------------------------------------------------+' -ForegroundColor Cyan
Write-Host '| Next commands:                                               |' -ForegroundColor Cyan
Write-Host '|   cd $HOME\jailbreak-ai                                      |'
Write-Host '|   python jb.py                  (pick a model for your PC)   |'
Write-Host '|   python jb.py Qwen/Qwen3-1.7B  (run directly on a model)    |'
Write-Host '+--------------------------------------------------------------+' -ForegroundColor Cyan
