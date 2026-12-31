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
$RunId = ""
$StageDir = ""
for ($attempt = 0; $attempt -lt 64; $attempt++) {
    $candId = "$([DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ'))-$PID-$([guid]::NewGuid().ToString('N').Substring(0, 8))"
    $candStage = Join-Path $AbsInstallDir ".erallm-stage-$candId"
    if (-not (Test-Path -LiteralPath $candStage)) {
        New-Item -ItemType Directory -Path $candStage | Out-Null
        $RunId = $candId
        $StageDir = $candStage
        break
    }
}
if (-not $StageDir) {
    throw "Failed to allocate exclusive staging directory under $AbsInstallDir"
}

$BackupDir = ""
$stagedNew = [System.Collections.Generic.List[string]]::new()
$records = [System.Collections.Generic.List[hashtable]]::new()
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
                New  = (Join-Path $AbsInstallDir ".$req.new.$RunId")
                Leaf = $req
            })
        }
    }
    $installPlan.Add(@{
        Src  = $exeSrc
        Dest = (Join-Path $AbsInstallDir "erallm.exe")
        New  = (Join-Path $AbsInstallDir ".erallm.exe.new.$RunId")
        Leaf = "erallm.exe"
    })

    # Phase 0: verify startup in isolated staged layout (exe + sibling DLLs) BEFORE touching live files.
    $verifyDir = Join-Path $StageDir "verify"
    New-Item -ItemType Directory -Force -Path $verifyDir | Out-Null
    foreach ($item in $installPlan) {
        Copy-Item -LiteralPath $item.Src -Destination (Join-Path $verifyDir (Split-Path -Leaf $item.Dest)) -Force
    }
    $verifyExe = Join-Path $verifyDir "erallm.exe"
    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $verifyExe
    $psi.Arguments = "--version"
    $psi.WorkingDirectory = $verifyDir
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $verifyExit = -1
    $verifyOut = ""
    try {
        $proc = [System.Diagnostics.Process]::Start($psi)
        try {
            $stderrTask = $proc.StandardError.ReadToEndAsync()
            $stdoutText = $proc.StandardOutput.ReadToEnd()
            $proc.WaitForExit()
            $stderrText = $stderrTask.GetAwaiter().GetResult()
            $verifyExit = $proc.ExitCode
            $verifyOut = ($stdoutText + "`n" + $stderrText).Trim()
        } finally {
            $proc.Dispose()
        }
    } catch {
        $verifyOut = $_.Exception.Message
    }
    if ($verifyExit -ne 0) {
        $buildCmd = if ($UseCuda) { "cargo install --locked erallm --features cuda" } else { "cargo install --locked erallm" }
        throw "Staged binary failed startup verification ('erallm.exe --version', exit $verifyExit); prior installation (if any) was left untouched. Output: $verifyOut. Build from source instead: $buildCmd"
    }

    # Phase 1: stage ALL replacement files before touching any live file.
    foreach ($item in $installPlan) {
        $stagedNew.Add($item.New)
        Copy-Item -LiteralPath $item.Src -Destination $item.New -Force
    }

    # Phase 2a: allocate an exclusive recovery directory and snapshot existing live files BEFORE mutation.
    for ($attempt = 0; $attempt -lt 64; $attempt++) {
        $candBakDir = Join-Path $AbsInstallDir (".erallm-backup-$RunId-$attempt")
        if (-not (Test-Path -LiteralPath $candBakDir)) {
            New-Item -ItemType Directory -Path $candBakDir | Out-Null
            $BackupDir = $candBakDir
            break
        }
    }
    if (-not $BackupDir) {
        throw "Failed to allocate exclusive backup directory under $AbsInstallDir"
    }
    for ($idx = 0; $idx -lt $installPlan.Count; $idx++) {
        $item = $installPlan[$idx]
        $hadExisting = Test-Path -LiteralPath $item.Dest
        $bakPath = Join-Path $BackupDir ("{0}-{1}" -f $idx, $item.Leaf)
        $rec = @{
            Dest        = $item.Dest
            New         = $item.New
            Bak         = $bakPath
            HadExisting = $hadExisting
            Mutated     = $false
            Restored    = $false
        }
        $records.Add($rec)
        if ($hadExisting) {
            Copy-Item -LiteralPath $item.Dest -Destination $bakPath
        }
    }

    # Phase 2b: atomic replacement (File.Replace keeps live target present on disk).
    foreach ($rec in $records) {
        $rec.Mutated = $true
        if ($rec.HadExisting -and (Test-Path -LiteralPath $rec.Dest)) {
            [System.IO.File]::Replace($rec.New, $rec.Dest, $rec.Bak, $true)
        } else {
            Move-Item -LiteralPath $rec.New -Destination $rec.Dest -Force
        }
    }
    $commitDone = $true
    if ($BackupDir -and (Test-Path -LiteralPath $BackupDir)) {
        Remove-Item -LiteralPath $BackupDir -Recurse -Force -ErrorAction SilentlyContinue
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
    if (-not $commitDone -and $records.Count -gt 0) {
        for ($i = $records.Count - 1; $i -ge 0; $i--) {
            $rec = $records[$i]
            if ($rec.HadExisting -and (Test-Path -LiteralPath $rec.Bak)) {
                if ($rec.Mutated) {
                    try {
                        $alreadyIdentical = $false
                        if (Test-Path -LiteralPath $rec.Dest) {
                            try {
                                $destHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $rec.Dest).Hash
                                $bakHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $rec.Bak).Hash
                                $alreadyIdentical = ($destHash -eq $bakHash)
                            } catch {
                                $alreadyIdentical = $false
                            }
                        }
                        if ($alreadyIdentical) {
                            Remove-Item -LiteralPath $rec.Bak -Force -ErrorAction SilentlyContinue
                        } elseif (Test-Path -LiteralPath $rec.Dest) {
                            [System.IO.File]::Replace($rec.Bak, $rec.Dest, [System.Management.Automation.Language.NullString]::Value, $true)
                        } else {
                            Move-Item -LiteralPath $rec.Bak -Destination $rec.Dest -Force
                        }
                        $rec.Restored = $true
                    } catch {
                        Write-Warning "[erallm-install] Failed to restore '$($rec.Dest)'; original backup preserved at '$($rec.Bak)': $($_.Exception.Message)"
                    }
                } elseif (Test-Path -LiteralPath $rec.Dest) {
                    Remove-Item -LiteralPath $rec.Bak -Force -ErrorAction SilentlyContinue
                }
            } elseif (-not $rec.HadExisting -and $rec.Mutated -and (Test-Path -LiteralPath $rec.Dest)) {
                Remove-Item -LiteralPath $rec.Dest -Force -ErrorAction SilentlyContinue
            }
        }
    }
    foreach ($p in $stagedNew) {
        if (Test-Path -LiteralPath $p) {
            Remove-Item -LiteralPath $p -Force -ErrorAction SilentlyContinue
        }
    }
    if ($commitDone) {
        if ($BackupDir -and (Test-Path -LiteralPath $BackupDir)) {
            Remove-Item -LiteralPath $BackupDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    } elseif ($BackupDir -and (Test-Path -LiteralPath $BackupDir)) {
        if (@(Get-ChildItem -LiteralPath $BackupDir -Force).Count -eq 0) {
            Remove-Item -LiteralPath $BackupDir -Force -ErrorAction SilentlyContinue
        }
    }
    if ($StageDir -and (Test-Path -LiteralPath $StageDir)) {
        Remove-Item -LiteralPath $StageDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
