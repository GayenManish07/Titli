<#
.SYNOPSIS
    All-in-one Zero-GPU launcher for Titli (तितली) — Pan-Indian Sarvam AI Voice OS Agent:
      1. Optional Hermes Agent Gateway + API Server (http://127.0.0.1:8642) when -AgentMode hermes_runs
      2. Titli Voice Hub (FastAPI + all 7 Sarvam AI products on http://127.0.0.1:8085:
         Saaras v4, Bulbul v4 Flash, Instant Voice Cloning, Sarvam 105B Conversations,
         Sarvam Prism /v2/systemone, Sarvam Vision, Mayura / Sarvam Translate)
      3. Floating Electron 35 + WebGL2 Titli Butterfly Desktop Overlay

    Reuses already-running servers if detected, and cleanly tears down only the
    processes started by this launcher when you quit the overlay or press Ctrl+C.

.PARAMETER Show
    Pop up the floating Titli butterfly visible and listening immediately instead of starting hidden in the tray.

.PARAMETER ServerOnly
    Start only the Titli Voice Hub (and Hermes Gateway if -AgentMode hermes_runs) without launching the overlay.

.PARAMETER AgentMode
    Select the agent backend for this session:
      - sarvam_chat  (default: standalone Sarvam 105B Conversations with built-in Translate & Vision tools, only needs SARVAM_API_KEY)
      - hermes_runs  (full Hermes OS Agent with shell/tool execution & voice-gated approvals)

.PARAMETER NoHermes
    Skip starting the local Hermes Gateway even when -AgentMode hermes_runs is selected.

.PARAMETER Browser
    Open the overlay renderer in a browser tab (Vite dev server) instead of Electron.

.PARAMETER Python
    Optional path to the Python 3.11+ executable. Auto-detects .venv, venv, or system python if omitted.
#>
param(
    [switch]$Show,
    [switch]$ServerOnly,
    [ValidateSet("sarvam_chat", "hermes_runs")]
    [string]$AgentMode = "",
    [switch]$NoHermes,
    [switch]$Browser,
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

function Test-PlaceholderValue {
    param([string]$Value)
    if ([string]::IsNullOrWhiteSpace($Value)) { return $true }
    $v = $Value.Trim().ToLowerInvariant()
    if ($v.StartsWith("your_") -or $v.EndsWith("_here") -or $v -in @("changeme", "replace_me", "placeholder", "none")) {
        return $true
    }
    return $false
}

function Test-HttpHealth {
    param([string]$Url)
    try {
        $resp = Invoke-RestMethod -Uri $Url -TimeoutSec 2
        return $resp
    } catch {
        return $null
    }
}

function Stop-ProcessTree {
    param([int]$ProcessId)
    if ($ProcessId -le 0) { return }
    try {
        $null = & taskkill /PID $ProcessId /T /F 2>$null
    } catch {
        Stop-Process -Id $ProcessId -Force -ErrorAction SilentlyContinue
    }
}

function Resolve-PythonExecutable {
    param([string]$Requested, [string]$Root)
    if ($Requested) {
        if (-not (Test-Path $Requested)) {
            throw "Specified Python executable not found: $Requested"
        }
        return $Requested
    }
    $candidates = @(
        (Join-Path $Root ".venv\Scripts\python.exe"),
        (Join-Path $Root "venv\Scripts\python.exe"),
        (Join-Path $Root "server\.venv\Scripts\python.exe")
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $cmd3 = Get-Command python3 -ErrorAction SilentlyContinue
    if ($cmd3) { return $cmd3.Source }
    throw "Could not find Python 3.11+. Create a venv (`python -m venv .venv`) or pass -Python <path>."
}

$PythonExe = Resolve-PythonExecutable -Requested $Python -Root $RepoRoot

# ------------------------------------------------------------------
# Ensure .env exists (copy .env.example -> .env on first run)
# ------------------------------------------------------------------
$DotEnvPath = Join-Path $RepoRoot ".env"
$DotEnvExamplePath = Join-Path $RepoRoot ".env.example"
if (-not (Test-Path $DotEnvPath)) {
    if (Test-Path $DotEnvExamplePath) {
        Copy-Item -Path $DotEnvExamplePath -Destination $DotEnvPath
        Write-Host "[Titli setup] Created .env from .env.example at $DotEnvPath" -ForegroundColor Yellow
        Write-Host "              Edit .env and replace SARVAM_API_KEY=your_sarvam_api_key_here with your Sarvam AI key." -ForegroundColor Yellow
    } else {
        Write-Warning ".env and .env.example not found in $RepoRoot. Continuing with process environment."
    }
}

# Load .env into this launcher process without overwriting explicit shell env vars
if (Test-Path $DotEnvPath) {
    Get-Content $DotEnvPath | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $idx = $line.IndexOf("=")
            $k = $line.Substring(0, $idx).Trim()
            $v = $line.Substring($idx + 1).Trim().Trim('"').Trim("'")
            if ($k -and -not (Get-Item "Env:$k" -ErrorAction SilentlyContinue)) {
                Set-Item "Env:$k" $v
            }
        }
    }
}

# Warn clearly if SARVAM_API_KEY is missing or still placeholder (never print real keys)
if (Test-PlaceholderValue $env:SARVAM_API_KEY) {
    Write-Host ""
    Write-Host "========================================================================" -ForegroundColor Yellow
    Write-Host "  [WARNING] SARVAM_API_KEY is not configured (still placeholder/unset)  " -ForegroundColor Yellow
    Write-Host "  Edit .env and set: SARVAM_API_KEY=<your key from dashboard.sarvam.ai> " -ForegroundColor Yellow
    Write-Host "  Titli server & overlay will still boot in setup-preview mode.         " -ForegroundColor Yellow
    Write-Host "========================================================================" -ForegroundColor Yellow
    Write-Host ""
}

# Auto-mint an ephemeral per-launch VOICE_HUB_API_KEY if unset or still placeholder
if (Test-PlaceholderValue $env:VOICE_HUB_API_KEY) {
    $bytes = New-Object byte[] 24
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    $rng.GetBytes($bytes)
    $rng.Dispose()
    $env:VOICE_HUB_API_KEY = ([System.BitConverter]::ToString($bytes) -replace "-", "").ToLowerInvariant()
    Write-Host "[auth] Minted ephemeral VOICE_HUB_API_KEY for this local Titli session." -ForegroundColor DarkGray
}
if ($Browser -and $env:VOICE_HUB_API_KEY) {
    $env:VITE_VOICE_HUB_TOKEN = $env:VOICE_HUB_API_KEY
}

# Determine effective agent mode
$EffectiveAgentMode = if ($AgentMode) {
    $AgentMode
} elseif ($env:AGENT_ENGINE) {
    $env:AGENT_ENGINE
} else {
    "sarvam_chat"
}
if ($AgentMode) {
    $env:AGENT_ENGINE = $AgentMode
    $env:HERMES_SARVAM_AGENT = $AgentMode
}

$ServerDir = Join-Path $RepoRoot "server"
if ($env:PYTHONPATH) {
    $env:PYTHONPATH = "$ServerDir;$env:PYTHONPATH"
} else {
    $env:PYTHONPATH = $ServerDir
}

$HermesProc = $null
$ServerProc = $null
$StartedHermes = $false
$StartedHub = $false

try {
    # ------------------------------------------------------------------
    # [1/4] Optional Hermes Agent Gateway + API Server (:8642)
    # ------------------------------------------------------------------
    if ($EffectiveAgentMode -eq "hermes_runs" -and -not $NoHermes) {
        if (Test-PlaceholderValue $env:HERMES_API_KEY) {
            Write-Warning "[1/4] HERMES_API_KEY is still a placeholder in .env; Hermes runs will require a matching key."
        }
        $hermesHealth = Test-HttpHealth "http://127.0.0.1:8642/health"
        if ($hermesHealth) {
            Write-Host "[1/4] Hermes API Server already running on http://127.0.0.1:8642 (reusing)" -ForegroundColor Green
        } else {
            $hermesCmd = Get-Command hermes -ErrorAction SilentlyContinue
            $hermesExe = if ($hermesCmd) { $hermesCmd.Source } else { Join-Path $env:LOCALAPPDATA "hermes\bin\hermes.exe" }
            if (-not (Test-Path $hermesExe)) {
                Write-Warning "[1/4] Could not find 'hermes' CLI ($hermesExe). Continuing without starting Hermes Gateway."
            } else {
                Write-Host "[1/4] Starting Hermes Gateway + API Server on http://127.0.0.1:8642 ..." -ForegroundColor Cyan
                $HermesProc = Start-Process -FilePath $hermesExe `
                    -ArgumentList "gateway", "run" `
                    -PassThru -NoNewWindow
                $StartedHermes = $true
            }
        }
    } else {
        Write-Host "[1/4] Titli Agent mode: $EffectiveAgentMode (Hermes Gateway not required)" -ForegroundColor DarkGray
    }

    # ------------------------------------------------------------------
    # [2/4] Titli Voice Hub (:8085) — Zero-GPU FastAPI Server
    # ------------------------------------------------------------------
    $hubHealth = Test-HttpHealth "http://127.0.0.1:8085/health"
    if ($hubHealth -and $hubHealth.ok -eq $true) {
        Write-Host "[2/4] Titli Voice Hub already running on http://127.0.0.1:8085 (voice: $($hubHealth.active_voice), agent: $($hubHealth.active_agent))" -ForegroundColor Green
    } else {
        Write-Host "[2/4] Starting Titli Voice Hub on http://127.0.0.1:8085 ($PythonExe) ..." -ForegroundColor Cyan
        $ServerProc = Start-Process -FilePath $PythonExe `
            -ArgumentList "-m", "hermes_sarvam.app", "--config", (Join-Path $RepoRoot "config.yaml") `
            -WorkingDirectory $ServerDir `
            -PassThru -NoNewWindow
        $StartedHub = $true
    }

    # ------------------------------------------------------------------
    # [3/4] Wait for server(s) to report healthy
    # ------------------------------------------------------------------
    Write-Host "[3/4] Waiting for Titli Voice Hub to report healthy ..." -ForegroundColor Cyan
    $HermesReady = (-not $StartedHermes)
    $HubReady = (-not $StartedHub)

    for ($i = 0; $i -lt 45; $i++) {
        if (-not $HermesReady) {
            if ($HermesProc -and $HermesProc.HasExited) {
                throw "Hermes Gateway exited unexpectedly with code $($HermesProc.ExitCode)"
            }
            $hr = Test-HttpHealth "http://127.0.0.1:8642/health"
            if ($hr) {
                $HermesReady = $true
                Write-Host "      Hermes API Server ready! (v$($hr.version))" -ForegroundColor Green
            }
        }

        if (-not $HubReady) {
            if ($ServerProc -and $ServerProc.HasExited) {
                throw "Titli Voice Hub exited unexpectedly with code $($ServerProc.ExitCode)"
            }
            $vr = Test-HttpHealth "http://127.0.0.1:8085/health"
            if ($vr -and $vr.ok -eq $true) {
                $HubReady = $true
                Write-Host "      Titli Voice Hub ready! Voice: $($vr.active_voice) | Agent: $($vr.active_agent)" -ForegroundColor Green
            }
        }

        if ($HermesReady -and $HubReady) { break }
        Start-Sleep -Seconds 1
    }

    if (-not $HermesReady) {
        Write-Warning "Timed out waiting for Hermes API Server on http://127.0.0.1:8642/health (continuing anyway)."
    }
    if (-not $HubReady) {
        throw "Timed out waiting for Titli Voice Hub on http://127.0.0.1:8085/health"
    }

    # Apply explicit -AgentMode via /v1/engines/select if active agent differs
    if ($AgentMode) {
        $latestHealth = Test-HttpHealth "http://127.0.0.1:8085/health"
        if ($latestHealth -and $latestHealth.active_agent -ne $AgentMode) {
            try {
                $headers = @{ "Content-Type" = "application/json" }
                if ($env:VOICE_HUB_API_KEY) {
                    $headers["Authorization"] = "Bearer $($env:VOICE_HUB_API_KEY)"
                }
                $body = (@{ agent = $AgentMode } | ConvertTo-Json -Compress)
                $null = Invoke-RestMethod -Uri "http://127.0.0.1:8085/v1/engines/select" -Method Post -Headers $headers -Body $body -TimeoutSec 5
                Write-Host "      Switched active agent engine to: $AgentMode" -ForegroundColor Green
            } catch {
                Write-Warning "Could not switch active agent via /v1/engines/select: $($_.Exception.Message)"
            }
        }
    }

    # ------------------------------------------------------------------
    # [4/4] Launch Floating Titli Butterfly Overlay (or stay alive in -ServerOnly)
    # ------------------------------------------------------------------
    if ($ServerOnly) {
        Write-Host "[4/4] Running Titli in -ServerOnly mode on http://127.0.0.1:8085 (agent: $EffectiveAgentMode). Press Ctrl+C to stop." -ForegroundColor Yellow
        Write-Host "      Tip: Test chat, voice cloning, translate & doc-parse with: python scripts\demo_cli.py" -ForegroundColor Cyan
        if ($ServerProc) {
            Wait-Process -Id $ServerProc.Id
        } elseif ($HermesProc) {
            Wait-Process -Id $HermesProc.Id
        } else {
            Write-Host "      Server was already running externally." -ForegroundColor DarkGray
        }
        exit 0
    }

    $OverlayDir = Join-Path $RepoRoot "overlay"
    if (-not (Test-Path (Join-Path $OverlayDir "node_modules"))) {
        Write-Warning "overlay\node_modules not found. Installing dependencies with 'npm --prefix overlay install' ..."
        & npm --prefix $OverlayDir install
    }

    if ($Browser) {
        Write-Host "[4/4] Opening Titli browser preview on http://127.0.0.1:5175 ..." -ForegroundColor Cyan
        Start-Process "http://127.0.0.1:5175"
        & npm --prefix $OverlayDir run dev:renderer
    } else {
        Write-Host "[4/4] Launching Titli Floating Butterfly Overlay (press Alt+Space or click tray icon) ..." -ForegroundColor Cyan
        # Clear ELECTRON_RUN_AS_NODE in case launched from VS Code / Electron IDE terminals
        Remove-Item Env:ELECTRON_RUN_AS_NODE -ErrorAction SilentlyContinue
        if ($Show) {
            $env:HERMES_VOICE_SHOW = "1"
        }
        if (-not (Test-Path (Join-Path $OverlayDir "dist-electron\main.cjs")) -or -not (Test-Path (Join-Path $OverlayDir "dist\index.html"))) {
            Write-Host "      Building Titli Electron overlay bundle..." -ForegroundColor Cyan
            & npm --prefix $OverlayDir run build
        }
        $ElectronBin = Join-Path $OverlayDir "node_modules\.bin\electron.cmd"
        $ElectronArgs = @($OverlayDir)
        if ($Show) { $ElectronArgs += "--show" }
        if (Test-Path $ElectronBin) {
            & $ElectronBin @ElectronArgs
        } else {
            & npx --prefix $OverlayDir electron @ElectronArgs
        }
    }
} finally {
    if ($StartedHub -and $ServerProc -and -not $ServerProc.HasExited) {
        Write-Host "Stopping Titli Voice Hub (PID $($ServerProc.Id))..." -ForegroundColor Yellow
        Stop-ProcessTree -ProcessId $ServerProc.Id
    }
    if ($StartedHermes -and $HermesProc -and -not $HermesProc.HasExited) {
        Write-Host "Stopping Hermes Gateway (PID $($HermesProc.Id))..." -ForegroundColor Yellow
        Stop-ProcessTree -ProcessId $HermesProc.Id
    }
}
