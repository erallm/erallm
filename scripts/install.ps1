# Verified one-line installer for EraLLM (`erallm.exe`) on Windows x64 (CUDA 12 or nocuda).
#
# Usage:
#   irm https://raw.githubusercontent.com/erallm/erallm/main/scripts/install.ps1 | iex
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/erallm/erallm/main/scripts/install.ps1))) -Version v0.3.0 -Cuda
#
# Guarantees:
# - Exact case-sensitive filename + SHA-256 verification against SHA256SUMS.txt before unpacking.
# - Stages all replacement files before mutating any live file and rolls back on swap failure
#   so interrupted upgrades never leave mixed binary/DLL versions.
param(
    [string]$Version = "",
    [string]$InstallDir = "",
    [switch]$Cuda,
    [switch]$NoCuda,
    [switch]$NoModifyPath,
    [string]$BaseUrl = "",
    [string]$LocalDir = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

if ($Cuda -and $NoCuda) {
    throw "Cannot specify both -Cuda and -NoCuda."
}
if ($BaseUrl -and $LocalDir) {
    throw "Cannot specify both -BaseUrl and -LocalDir."
}

if (-not $InstallDir) {
    $localAppData = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { Join-Path $HOME "AppData\Local" }
    $InstallDir = Join-Path $localAppData "erallm\bin"
}

$arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
if ($arch -notin @("X64", "AMD64")) {
    throw "Prebuilt Windows binaries currently require x64 (AMD64); detected '$arch'."
}

function Resolve-LatestTag {
    $api = "https://api.github.com/repos/erallm/erallm/releases/latest"
    $resp = Invoke-RestMethod -Uri $api -Headers @{ "Accept" = "application/vnd.github+json"; "User-Agent" = "erallm-installer" }
    if (-not $resp.tag_name) {
        throw "Failed to resolve latest release tag from $api"
    }
    return [string]$resp.tag_name
}

function Get-ExpectedSha256 {
    param([string]$SumsPath, [string]$FileName)
    $matchedHashes = [System.Collections.Generic.List[string]]::new()
    foreach ($raw in Get-Content -LiteralPath $SumsPath) {
        $line = $raw.TrimEnd("`r", "`n")
        if ($line -match '^([0-9a-fA-F]{64})[ ][ \*](.+)$') {
            if ($Matches[2] -ceq $FileName) {
                $matchedHashes.Add($Matches[1].ToLowerInvariant())
            }
        }
    }
    if ($matchedHashes.Count -ne 1) {
        throw "Expected exactly one SHA-256 entry for '$FileName' in SHA256SUMS.txt (found $($matchedHashes.Count))."
    }
    return $matchedHashes[0]
}

function Assert-Sha256 {
    param([string]$SumsPath, [string]$FilePath, [string]$FileName)
    $expected = Get-ExpectedSha256 -SumsPath $SumsPath -FileName $FileName
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $FilePath).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        throw "SHA-256 mismatch for ${FileName}: expected $expected, actual $actual"
    }
}

function Fetch-Asset {
    param([string]$FileName, [string]$Dest)
    if ($LocalDir) {
        $localPath = Join-Path $LocalDir $FileName
        if (-not (Test-Path -LiteralPath $localPath)) {
            throw "Local source file not found: $localPath"
        }
        Copy-Item -LiteralPath $localPath -Destination $Dest -Force
    } else {
        Invoke-WebRequest -Uri "$BaseUrl/$FileName" -OutFile $Dest -UseBasicParsing
    }
}

if (-not $Version) {
    if ($BaseUrl -or $LocalDir) {
        throw "-Version is required when -BaseUrl or -LocalDir is set."
    }
    $Version = Resolve-LatestTag
}

$Tag = if ($Version.StartsWith("v")) { $Version } else { "v$Version" }
$Ver = $Tag.Substring(1)
if ($Ver -notmatch '^[0-9]+\.[0-9]+\.[0-9]+$') {
    throw "Invalid version '$Version' (expected vX.Y.Z)."
}

$UseCuda = $false
if ($Cuda) {
    $UseCuda = $true
} elseif ($NoCuda) {
    $UseCuda = $false
} else {
    $UseCuda = [bool](Get-Command "nvidia-smi" -ErrorAction SilentlyContinue)
}

$Target = if ($UseCuda) { "x86_64-pc-windows-msvc-cuda12" } else { "x86_64-pc-windows-msvc-nocuda" }
$PkgName = "erallm-v$Ver-$Target"
$ArchiveName = "$PkgName.zip"
$RuntimeArchive = if ($UseCuda) { "$PkgName-runtime.zip" } else { "" }

if (-not $BaseUrl) {
    $BaseUrl = "https://github.com/erallm/erallm/releases/download/$Tag"
}
$BaseUrl = $BaseUrl.TrimEnd("/")

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$AbsInstallDir = (Resolve-Path -LiteralPath $InstallDir).Path
$StageDir = Join-Path $AbsInstallDir ".erallm-stage-$PID"
if (Test-Path -LiteralPath $StageDir) {
    Remove-Item -LiteralPath $StageDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

$stagedNew = [System.Collections.Generic.List[string]]::new()
$swapped = [System.Collections.Generic.List[hashtable]]::new()
$commitDone = $false

try {
    Write-Host "[erallm-install] version=$Tag target=$Target dest=$AbsInstallDir"
    $sumsPath = Join-Path $StageDir "SHA256SUMS.txt"
    $archivePath = Join-Path $StageDir $ArchiveName
    Fetch-Asset -FileName "SHA256SUMS.txt" -Dest $sumsPath
    Fetch-Asset -FileName $ArchiveName -Dest $archivePath
    Assert-Sha256 -SumsPath $sumsPath -FilePath $archivePath -FileName $ArchiveName

    if ($RuntimeArchive) {
        $rtPath = Join-Path $StageDir $RuntimeArchive
        Fetch-Asset -FileName $RuntimeArchive -Dest $rtPath
        Assert-Sha256 -SumsPath $sumsPath -FilePath $rtPath -FileName $RuntimeArchive
    }

    $unpackedDir = Join-Path $StageDir "unpacked"
    Expand-Archive -LiteralPath $archivePath -DestinationPath $unpackedDir -Force
    $exeSrc = Join-Path $unpackedDir "$PkgName\erallm.exe"
    if (-not (Test-Path -LiteralPath $exeSrc)) {
        throw "Expected '$PkgName\erallm.exe' missing inside $ArchiveName"
    }

    $installPlan = [System.Collections.Generic.List[hashtable]]::new()
    if ($RuntimeArchive) {
        $rtUnpacked = Join-Path $StageDir "runtime"
        Expand-Archive -LiteralPath (Join-Path $StageDir $RuntimeArchive) -DestinationPath $rtUnpacked -Force
        foreach ($req in @("cublas64_12.dll", "cublasLt64_12.dll", "NVIDIA_CUDA_EULA.txt")) {
            $src = Join-Path $rtUnpacked $req
            if (-not (Test-Path -LiteralPath $src)) {
                throw "Expected '$req' missing inside $RuntimeArchive"
            }
            $installPlan.Add(@{
                Src  = $src
                Dest = (Join-Path $AbsInstallDir $req)
                New  = (Join-Path $AbsInstallDir ".$req.new.$PID")
                Bak  = (Join-Path $AbsInstallDir ".$req.bak.$PID")
            })
        }
    }
    $installPlan.Add(@{
        Src  = $exeSrc
        Dest = (Join-Path $AbsInstallDir "erallm.exe")
        New  = (Join-Path $AbsInstallDir ".erallm.exe.new.$PID")
        Bak  = (Join-Path $AbsInstallDir ".erallm.exe.bak.$PID")
    })

    # Phase 1: stage ALL replacement files before touching any live file.
    foreach ($item in $installPlan) {
        $stagedNew.Add($item.New)
        Copy-Item -LiteralPath $item.Src -Destination $item.New -Force
    }

    # Phase 2: transactional swap with automatic rollback in finally if any move fails.
    foreach ($item in $installPlan) {
        $hadBak = $false
        if (Test-Path -LiteralPath $item.Dest) {
            Move-Item -LiteralPath $item.Dest -Destination $item.Bak -Force
            $hadBak = $true
        }
        $swapped.Add(@{ Dest = $item.Dest; Bak = $item.Bak; HadBak = $hadBak })
        Move-Item -LiteralPath $item.New -Destination $item.Dest -Force
    }
    $commitDone = $true
    foreach ($rec in $swapped) {
        if (Test-Path -LiteralPath $rec.Bak) {
            Remove-Item -LiteralPath $rec.Bak -Force -ErrorAction SilentlyContinue
        }
    }

    if (-not $NoModifyPath) {
        $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
        $parts = @($userPath -split ';' | Where-Object { $_ })
        if ($parts -notcontains $AbsInstallDir) {
            $newPath = if ($userPath) { "$userPath;$AbsInstallDir" } else { $AbsInstallDir }
            [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
            Write-Host "[erallm-install] Added $AbsInstallDir to User PATH (restart shell to pick up)."
        }
    }

    Write-Host "[erallm-install] Installed $(Join-Path $AbsInstallDir 'erallm.exe') ($Tag, $Target)"
    if (-not $UseCuda) {
        Write-Host "[erallm-install] Note: '-nocuda' builds support 'erallm check' and '--backend mock' only (no GPU inference)."
    } else {
        Write-Host "[erallm-install] Companion CUDA 12 cuBLAS DLLs installed beside erallm.exe."
    }
} finally {
    if (-not $commitDone -and $swapped.Count -gt 0) {
        for ($i = $swapped.Count - 1; $i -ge 0; $i--) {
            $rec = $swapped[$i]
            if ($rec.HadBak -and (Test-Path -LiteralPath $rec.Bak)) {
                Move-Item -LiteralPath $rec.Bak -Destination $rec.Dest -Force -ErrorAction SilentlyContinue
            } elseif (-not $rec.HadBak -and (Test-Path -LiteralPath $rec.Dest)) {
                Remove-Item -LiteralPath $rec.Dest -Force -ErrorAction SilentlyContinue
            }
        }
    }
    foreach ($p in $stagedNew) {
        if (Test-Path -LiteralPath $p) {
            Remove-Item -LiteralPath $p -Force -ErrorAction SilentlyContinue
        }
    }
    foreach ($rec in $swapped) {
        if (Test-Path -LiteralPath $rec.Bak) {
            Remove-Item -LiteralPath $rec.Bak -Force -ErrorAction SilentlyContinue
        }
    }
    if (Test-Path -LiteralPath $StageDir) {
        Remove-Item -LiteralPath $StageDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
