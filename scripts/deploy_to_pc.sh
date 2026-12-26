#!/usr/bin/env bash
set -euo pipefail

# Git-based deploy script: push from Mac and trigger safe pull + verify on WARIT-PC over SSH.
# Secrets (.env), streams_data/, and logs/ remain untouched on WARIT-PC via .gitignore.
#
# Examples:
#   PC_HOST=warit@warit-pc ./scripts/deploy_to_pc.sh
#   ./scripts/deploy_to_pc.sh --host warit-pc --dir 'C:\Users\warit\short-highlight-agent'
#   ./scripts/deploy_to_pc.sh --host warit-pc --dry-run
#   ./scripts/deploy_to_pc.sh --host warit-pc --install-deps --sync-hermes

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PC_HOST="${PC_HOST:-}"
PC_REPO_DIR="${PC_REPO_DIR:-C:\\Users\\warit\\Documents\\Development\\short-highlight-agent}"
PC_PYTHON="${PC_PYTHON:-}"
BRANCH="${BRANCH:-}"
SKIP_PUSH="${DEPLOY_SKIP_PUSH:-0}"
SKIP_LOCAL_CHECK="${DEPLOY_SKIP_LOCAL_CHECK:-0}"
LOCAL_PYTEST="${DEPLOY_LOCAL_PYTEST:-0}"
SKIP_REMOTE_CHECK="${DEPLOY_SKIP_REMOTE_CHECK:-0}"
INSTALL_DEPS="${DEPLOY_INSTALL_DEPS:-0}"
INSTALL_EXTRAS="${DEPLOY_INSTALL_EXTRAS:-0}"
SKIP_EXTRAS="${DEPLOY_SKIP_EXTRAS:-0}"
SYNC_HERMES="${DEPLOY_SYNC_HERMES:-0}"
SETUP_REPLY_TASK="${DEPLOY_SETUP_REPLY_TASK:-0}"
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: ./scripts/deploy_to_pc.sh [options]

Options:
  --host <user@host|alias>  SSH host or alias for WARIT-PC (or env PC_HOST)
  --dir <windows-path>      Repo path on WARIT-PC (default: C:\Users\warit\Documents\Development\short-highlight-agent)
  --python <windows-path>   Explicit Python path on WARIT-PC (auto-detects .venv\Scripts\python.exe)
  --branch <name>           Git branch to deploy (default: current local branch)
  --no-push                 Skip `git push origin <branch>` on Mac
  --skip-local-check        Skip local py_compile check on Mac
  --local-pytest            Also run `pytest` locally on Mac before pushing
  --skip-remote-check       Skip remote py_compile / pytest verification on WARIT-PC
  --install-deps            Force `pip install -r requirements.txt` on WARIT-PC
  --install-extras          Force install/update Remotion (`npm install`) & `stable-ts` on WARIT-PC
  --skip-extras             Skip auto-install of Remotion (`node_modules`) & `stable-ts`
  --sync-hermes             Run scripts\setup_hermes_agents.ps1 on WARIT-PC after pull
  --setup-reply-task        Register/update Phase 2 Telegram reply Scheduled Task on WARIT-PC
  --dry-run                 Show plan and remote PowerShell script without pushing or SSHing
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --host)
            [[ $# -ge 2 ]] || { echo "Error: --host requires a value" >&2; exit 1; }
            PC_HOST="$2"
            shift 2
            ;;
        --dir)
            [[ $# -ge 2 ]] || { echo "Error: --dir requires a value" >&2; exit 1; }
            PC_REPO_DIR="$2"
            shift 2
            ;;
        --python)
            [[ $# -ge 2 ]] || { echo "Error: --python requires a value" >&2; exit 1; }
            PC_PYTHON="$2"
            shift 2
            ;;
        --branch)
            [[ $# -ge 2 ]] || { echo "Error: --branch requires a value" >&2; exit 1; }
            BRANCH="$2"
            shift 2
            ;;
        --no-push)
            SKIP_PUSH=1
            shift
            ;;
        --skip-local-check)
            SKIP_LOCAL_CHECK=1
            shift
            ;;
        --local-pytest)
            LOCAL_PYTEST=1
            shift
            ;;
        --skip-remote-check)
            SKIP_REMOTE_CHECK=1
            shift
            ;;
        --install-deps)
            INSTALL_DEPS=1
            shift
            ;;
        --install-extras)
            INSTALL_EXTRAS=1
            shift
            ;;
        --skip-extras)
            SKIP_EXTRAS=1
            shift
            ;;
        --sync-hermes)
            SYNC_HERMES=1
            shift
            ;;
        --setup-reply-task)
            SETUP_REPLY_TASK=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

ps_quote() {
    local value="$1"
    local escaped
    escaped="$(printf '%s' "${value}" | sed "s/'/''/g")"
    printf "'%s'" "${escaped}"
}

cd "${PROJECT_DIR}"

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "Error: ${PROJECT_DIR} is not a git repository." >&2
    exit 1
fi

if [[ -z "${PC_HOST}" ]]; then
    echo "Error: PC_HOST is required. Pass --host <user@host|alias> or set PC_HOST." >&2
    exit 1
fi

if [[ -z "${BRANCH}" ]]; then
    BRANCH="$(git rev-parse --abbrev-ref HEAD)"
fi
if [[ "${BRANCH}" == "HEAD" ]]; then
    echo "Error: Detached HEAD detected. Pass --branch <name> or checkout a branch." >&2
    exit 1
fi

if [[ "${SKIP_PUSH}" != "1" && "${DRY_RUN}" != "1" ]]; then
    if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
        echo "Error: Local tracked files have uncommitted changes. Commit them first or pass --no-push." >&2
        git status --short --untracked-files=no >&2
        exit 1
    fi
fi

LOCAL_PYTHON="${PYTHON_BIN:-$(command -v python3 || command -v python || true)}"
if [[ -z "${LOCAL_PYTHON}" ]]; then
    echo "Error: python3/python not found on PATH." >&2
    exit 1
fi

if [[ "${SKIP_LOCAL_CHECK}" != "1" ]]; then
    echo "==> [Mac] Running py_compile check..."
    PY_FILES=()
    while IFS= read -r -d '' file; do
        PY_FILES+=("${file}")
    done < <(find "${PROJECT_DIR}" -maxdepth 1 -name '*.py' -print0)
    if [[ -d "${PROJECT_DIR}/tests" ]]; then
        while IFS= read -r -d '' file; do
            PY_FILES+=("${file}")
        done < <(find "${PROJECT_DIR}/tests" -maxdepth 1 -name '*.py' -print0)
    fi
    if [[ ${#PY_FILES[@]} -gt 0 ]]; then
        "${LOCAL_PYTHON}" -m py_compile "${PY_FILES[@]}"
    fi
fi

if [[ "${LOCAL_PYTEST}" == "1" ]]; then
    echo "==> [Mac] Running local pytest..."
    "${LOCAL_PYTHON}" -m pytest -q
fi

PS_REPO_DIR="$(ps_quote "${PC_REPO_DIR}")"
PS_BRANCH="$(ps_quote "${BRANCH}")"
PS_PYTHON="$(ps_quote "${PC_PYTHON}")"
PS_INSTALL_DEPS=$([[ "${INSTALL_DEPS}" == "1" ]] && echo '$true' || echo '$false')
PS_INSTALL_EXTRAS=$([[ "${INSTALL_EXTRAS}" == "1" ]] && echo '$true' || echo '$false')
PS_SKIP_EXTRAS=$([[ "${SKIP_EXTRAS}" == "1" ]] && echo '$true' || echo '$false')
PS_SYNC_HERMES=$([[ "${SYNC_HERMES}" == "1" ]] && echo '$true' || echo '$false')
PS_SETUP_REPLY_TASK=$([[ "${SETUP_REPLY_TASK}" == "1" ]] && echo '$true' || echo '$false')
PS_SKIP_REMOTE_CHECK=$([[ "${SKIP_REMOTE_CHECK}" == "1" ]] && echo '$true' || echo '$false')

REMOTE_PS="$(cat <<EOF
\$ErrorActionPreference = 'Stop'
\$ProgressPreference = 'SilentlyContinue'
try {
\$RepoDir = ${PS_REPO_DIR}
\$Branch = ${PS_BRANCH}
\$PythonOverride = ${PS_PYTHON}
\$ForceInstallDeps = ${PS_INSTALL_DEPS}
\$ForceInstallExtras = ${PS_INSTALL_EXTRAS}
\$SkipExtras = ${PS_SKIP_EXTRAS}
\$SyncHermes = ${PS_SYNC_HERMES}
\$SetupReplyTask = ${PS_SETUP_REPLY_TASK}
\$SkipRemoteCheck = ${PS_SKIP_REMOTE_CHECK}

function Assert-LastExit {
    param([string]\$Label)
    if (\$LASTEXITCODE -ne 0) {
        throw "\$Label failed with exit code \$LASTEXITCODE"
    }
}

Write-Host "==> [PC] Checking repository: \$RepoDir"
if (-not (Test-Path -LiteralPath \$RepoDir)) {
    throw "Repo directory not found on PC: \$RepoDir"
}
Set-Location -LiteralPath \$RepoDir

if (-not (Test-Path -LiteralPath (Join-Path \$RepoDir '.git'))) {
    throw "Directory is not a git repository: \$RepoDir"
}

\$Dirty = git status --porcelain --untracked-files=no
Assert-LastExit 'git status'
if (\$Dirty) {
    Write-Host (\$Dirty -join [Environment]::NewLine)
    throw 'PC repo has uncommitted tracked changes; aborting to avoid overwriting local work.'
}

\$BeforeSha = (git rev-parse HEAD).Trim()
Assert-LastExit 'git rev-parse HEAD (before)'

Write-Host "==> [PC] Fetching origin and fast-forwarding branch '\$Branch'..."
git fetch --prune origin
Assert-LastExit 'git fetch'

\$CurrentBranch = (git rev-parse --abbrev-ref HEAD).Trim()
Assert-LastExit 'git rev-parse --abbrev-ref HEAD'

if (\$CurrentBranch -ne \$Branch) {
    git show-ref --verify --quiet "refs/heads/\$Branch"
    if (\$LASTEXITCODE -eq 0) {
        git checkout \$Branch
        Assert-LastExit "git checkout \$Branch"
    } else {
        git checkout --track "origin/\$Branch"
        Assert-LastExit "git checkout --track origin/\$Branch"
    }
}

git pull --ff-only origin \$Branch
Assert-LastExit 'git pull --ff-only'

\$AfterSha = (git rev-parse HEAD).Trim()
Assert-LastExit 'git rev-parse HEAD (after)'
\$HeadSummary = (git log -1 --oneline).Trim()
Write-Host "==> [PC] Deployed: \$BeforeSha -> \$AfterSha (\$HeadSummary)"

\$ChangedFiles = @()
if (\$BeforeSha -ne \$AfterSha) {
    \$ChangedFiles = @(git diff --name-only \$BeforeSha \$AfterSha)
    Assert-LastExit 'git diff --name-only'
}

if (-not [string]::IsNullOrWhiteSpace(\$PythonOverride)) {
    \$PythonExe = \$PythonOverride
} else {
    \$VenvCandidates = @(
        (Join-Path \$RepoDir '.venv\Scripts\python.exe'),
        (Join-Path \$RepoDir 'venv\Scripts\python.exe')
    )
    \$PythonExe = (\$VenvCandidates | Where-Object { Test-Path -LiteralPath \$_ } | Select-Object -First 1)
    if (-not \$PythonExe) {
        \$PythonExe = 'python'
    }
}
Write-Host "==> [PC] Using Python: \$PythonExe"

\$ReqChanged = \$ChangedFiles -contains 'requirements.txt'
if (\$ForceInstallDeps -or \$ReqChanged) {
    Write-Host '==> [PC] Installing Python dependencies (requirements.txt)...'
    & \$PythonExe -m pip install -r (Join-Path \$RepoDir 'requirements.txt')
    Assert-LastExit 'pip install -r requirements.txt'
}

if (-not \$SkipExtras) {
    # Remotion overlay dependencies (remotion\node_modules)
    \$RemotionDir = Join-Path \$RepoDir 'remotion'
    \$RemotionPkg = Join-Path \$RemotionDir 'package.json'
    \$RemotionNodeModules = Join-Path \$RemotionDir 'node_modules'
    \$RemotionChanged = \$ChangedFiles | Where-Object { \$_ -eq 'remotion/package.json' -or \$_ -eq 'remotion/package-lock.json' }
    if ((Test-Path -LiteralPath \$RemotionPkg) -and (\$ForceInstallExtras -or (-not (Test-Path -LiteralPath \$RemotionNodeModules)) -or \$RemotionChanged)) {
        \$NpmCmd = Get-Command npm -ErrorAction SilentlyContinue
        if (\$NpmCmd) {
            Write-Host '==> [PC] Installing Remotion dependencies (remotion\npm install)...'
            Push-Location -LiteralPath \$RemotionDir
            try {
                & \$NpmCmd.Source install
                Assert-LastExit 'remotion npm install'
            } finally {
                Pop-Location
            }
        } else {
            Write-Host 'WARNING: npm not found on PATH; install Node.js 20+ LTS on PC to enable Remotion overlays (falling back to pure-FFmpeg VFX).'
        }
    }

    # Forced Alignment dependency (stable-ts) in selected Python venv (preserving existing CUDA torch)
    & \$PythonExe -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('stable_whisper') else 1)"
    \$HasStableTs = (\$LASTEXITCODE -eq 0)
    if (\$ForceInstallExtras -or (-not \$HasStableTs)) {
        Write-Host '==> [PC] Installing stable-ts for Forced Alignment (preserving existing CUDA torch)...'
        \$HadCuda = \$false
        & \$PythonExe -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('torch') and __import__('torch').cuda.is_available() else 1)"
        if (\$LASTEXITCODE -eq 0) { \$HadCuda = \$true }
        & \$PythonExe -m pip install --upgrade-strategy only-if-needed stable-ts
        Assert-LastExit 'pip install stable-ts'
        & \$PythonExe -c "import stable_whisper, importlib.util; has_torch = importlib.util.find_spec('torch') is not None; t = __import__('torch') if has_torch else None; print('stable-ts ready' + (' | torch=' + t.__version__ + ' cuda=' + str(t.cuda.is_available()) if t else ''))"
        if (\$LASTEXITCODE -eq 0 -and \$HadCuda) {
            & \$PythonExe -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
            if (\$LASTEXITCODE -ne 0) {
                Write-Host 'WARNING: CUDA PyTorch became unavailable after installing stable-ts! Reinstall CUDA torch wheel in .venv.'
            }
        }
    }
}

\$HermesChanged = \$ChangedFiles | Where-Object { \$_ -like 'hermes/*' }
\$HermesScript = Join-Path \$RepoDir 'scripts\setup_hermes_agents.ps1'
if (\$SyncHermes -and (Test-Path -LiteralPath \$HermesScript)) {
    Write-Host '==> [PC] Syncing Hermes SKILL.md and sub-agents...'
    & \$HermesScript
    Assert-LastExit 'setup_hermes_agents.ps1'
} elseif (\$HermesChanged) {
    Write-Host 'NOTE: hermes/ changed in this deploy. Re-run with --sync-hermes if you want to update installed Hermes agents.'
}

\$ReplyTaskScript = Join-Path \$RepoDir 'scripts\setup_subtitle_reply_task.ps1'
if (\$SetupReplyTask -and (Test-Path -LiteralPath \$ReplyTaskScript)) {
    Write-Host '==> [PC] Registering Phase 2 Telegram subtitle reply Scheduled Task...'
    & \$ReplyTaskScript -StartNow
    Assert-LastExit 'setup_subtitle_reply_task.ps1'
}

if (-not \$SkipRemoteCheck) {
    Write-Host '==> [PC] Running py_compile check...'
    \$PyFiles = @()
    \$PyFiles += Get-ChildItem -LiteralPath \$RepoDir -Filter '*.py' -File | ForEach-Object { \$_.FullName }
    \$TestsDir = Join-Path \$RepoDir 'tests'
    if (Test-Path -LiteralPath \$TestsDir) {
        \$PyFiles += Get-ChildItem -LiteralPath \$TestsDir -Filter '*.py' -File | ForEach-Object { \$_.FullName }
    }
    if (\$PyFiles.Count -gt 0) {
        & \$PythonExe -m py_compile @PyFiles
        Assert-LastExit 'py_compile'
    }

    & \$PythonExe -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('pytest') else 1)"
    if (\$LASTEXITCODE -eq 0) {
        Write-Host '==> [PC] Running pytest...'
        & \$PythonExe -m pytest -q
        Assert-LastExit 'pytest'
    } else {
        Write-Host 'NOTE: pytest not installed in selected Python environment; skipping remote pytest.'
    }
}

if (-not (Test-Path -LiteralPath (Join-Path \$RepoDir '.env'))) {
    Write-Host 'WARNING: .env not found in PC repo directory (kept untouched by deploy).'
}

Write-Host '==> [PC] Deploy complete.'
} catch {
    [Console]::Error.WriteLine("ERROR: \$(\$_.Exception.Message)")
    exit 1
}
EOF
)"

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "==> [DRY RUN] Plan:"
    echo "    Branch:     ${BRANCH}"
    echo "    Push:       $([[ "${SKIP_PUSH}" == "1" ]] && echo "skip" || echo "git push origin ${BRANCH}")"
    echo "    Target:     ${PC_HOST}"
    echo "    PC Dir:     ${PC_REPO_DIR}"
    echo "    PC Python:  ${PC_PYTHON:-<auto-detect .venv>}"
    echo "    Extras:     $([[ "${SKIP_EXTRAS}" == "1" ]] && echo "skip" || ([[ "${INSTALL_EXTRAS}" == "1" ]] && echo "force install" || echo "auto-install if missing"))"
    echo ""
    echo "==> [DRY RUN] Remote PowerShell script:"
    printf '%s\n' "${REMOTE_PS}"
    exit 0
fi

if [[ "${SKIP_PUSH}" != "1" ]]; then
    echo "==> [Mac] Pushing '${BRANCH}' to origin..."
    git push origin "${BRANCH}"
fi

# Tiny encoded bootstrap avoids cmd.exe's 8191-char limit and works on both cmd.exe and PowerShell SSH shells.
BOOTSTRAP_B64="$(printf '%s' 'Invoke-Expression ([Console]::In.ReadToEnd())' | "${LOCAL_PYTHON}" -c 'import base64, sys; print(base64.b64encode(sys.stdin.read().encode("utf-16-le")).decode("ascii"))')"

echo "==> [Mac] Connecting to ${PC_HOST} via SSH..."
printf '%s\n' "${REMOTE_PS}" | ssh -o ConnectTimeout=10 "${PC_HOST}" \
    "powershell -NoProfile -NonInteractive -OutputFormat Text -ExecutionPolicy Bypass -EncodedCommand ${BOOTSTRAP_B64}"
