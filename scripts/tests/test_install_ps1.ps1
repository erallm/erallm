# Offline 0-GPU verification suite for `scripts/install.ps1` on Windows x64.
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Installer = Join-Path $RepoRoot "scripts\install.ps1"
$WorkBase = if ($env:RUNNER_TEMP) {
    Join-Path $env:RUNNER_TEMP "erallm-install-ps1-test-$PID"
} else {
    Join-Path $RepoRoot "target\ref_audit\install-ps1-test-$PID"
}

if (Test-Path -LiteralPath $WorkBase) {
    Remove-Item -LiteralPath $WorkBase -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $WorkBase | Out-Null

function New-ZipFromMap {
    param([string]$ZipPath, [hashtable]$Files)
    $stage = Join-Path $WorkBase ("zipsrc-" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $stage | Out-Null
    try {
        foreach ($rel in $Files.Keys) {
            $dst = Join-Path $stage $rel
            $parent = Split-Path -Parent $dst
            if (-not (Test-Path -LiteralPath $parent)) {
                New-Item -ItemType Directory -Force -Path $parent | Out-Null
            }
            [System.IO.File]::WriteAllText($dst, [string]$Files[$rel], [System.Text.UTF8Encoding]::new($false))
        }
        if (Test-Path -LiteralPath $ZipPath) {
            Remove-Item -LiteralPath $ZipPath -Force
        }
        $children = Get-ChildItem -LiteralPath $stage | ForEach-Object { $_.FullName }
        Compress-Archive -LiteralPath $children -DestinationPath $ZipPath -Force
        return (Get-FileHash -Algorithm SHA256 -LiteralPath $ZipPath).Hash.ToLowerInvariant()
    } finally {
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Seed-ReleaseDir {
    param([string]$ReleaseDir, [string]$Version = "0.4.0", [switch]$DropCublasLt)
    New-Item -ItemType Directory -Force -Path $ReleaseDir | Out-Null
    $tag = "v$Version"
    $entries = [System.Collections.Generic.List[string]]::new()

    foreach ($variant in @("nocuda", "cuda12")) {
        $pkg = "erallm-$tag-x86_64-pc-windows-msvc-$variant"
        $zipName = "$pkg.zip"
        $hash = New-ZipFromMap -ZipPath (Join-Path $ReleaseDir $zipName) -Files @{
            "$pkg\erallm.exe"            = "NEW_EXE_$variant"
            "$pkg\LICENSE"               = "Apache-2.0"
            "$pkg\THIRD_PARTY_NOTICES.md" = "Notices"
        }
        $entries.Add("$hash  $zipName")
    }

    $rtName = "erallm-$tag-x86_64-pc-windows-msvc-cuda12-runtime.zip"
    $rtFiles = @{
        "cublas64_12.dll"      = "NEW_CUBLAS_DLL"
        "NVIDIA_CUDA_EULA.txt" = "NVIDIA_EULA_TEXT"
    }
    if (-not $DropCublasLt) {
        $rtFiles["cublasLt64_12.dll"] = "NEW_CUBLASLT_DLL"
    }
    $rtHash = New-ZipFromMap -ZipPath (Join-Path $ReleaseDir $rtName) -Files $rtFiles
    $entries.Add("$rtHash  $rtName")

    # Add extra unrelated entries to exercise multi-line SHA256SUMS.txt matching.
    $entries.Add(("0" * 64) + "  erallm-$tag-aarch64-apple-darwin.tar.gz")
    $entries.Add(("1" * 64) + "  erallm-$tag-x86_64-unknown-linux-gnu-nocuda.tar.gz")
    $sumsText = (($entries | Sort-Object) -join "`n") + "`n"
    [System.IO.File]::WriteAllText((Join-Path $ReleaseDir "SHA256SUMS.txt"), $sumsText, [System.Text.UTF8Encoding]::new($false))
}

function Assert-Fails {
    param([scriptblock]$Action, [string]$ExpectedPattern, [string]$Label)
    $failed = $false
    $msg = ""
    try {
        & $Action
    } catch {
        $failed = $true
        $msg = $_.Exception.Message
    }
    if (-not $failed) {
        throw "[$Label] expected failure matching '$ExpectedPattern', but succeeded"
    }
    if ($msg -notmatch $ExpectedPattern) {
        throw "[$Label] failure message '$msg' did not match '$ExpectedPattern'"
    }
    Write-Host "[test-install-ps1] ok (expected failure): $Label"
}

try {
    $relOk = Join-Path $WorkBase "rel-ok"
    Seed-ReleaseDir -ReleaseDir $relOk -Version "0.4.0"

    # 1. -NoCuda offline install from multi-line SHA256SUMS.txt.
    $destNc = Join-Path $WorkBase "dest-nocuda"
    & $Installer -Version "v0.4.0" -LocalDir $relOk -InstallDir $destNc -NoCuda -NoModifyPath
    if ((Get-Content -LiteralPath (Join-Path $destNc "erallm.exe") -Raw) -ne "NEW_EXE_nocuda") {
        throw "nocuda erallm.exe content mismatch"
    }
    Write-Host "[test-install-ps1] ok: -NoCuda offline install"

    # 2. -Cuda offline install installs exe + both cuBLAS DLLs + EULA cleanly.
    $destCu = Join-Path $WorkBase "dest-cuda"
    & $Installer -Version "0.4.0" -LocalDir $relOk -InstallDir $destCu -Cuda -NoModifyPath
    foreach ($pair in @(
        @("erallm.exe", "NEW_EXE_cuda12"),
        @("cublas64_12.dll", "NEW_CUBLAS_DLL"),
        @("cublasLt64_12.dll", "NEW_CUBLASLT_DLL"),
        @("NVIDIA_CUDA_EULA.txt", "NVIDIA_EULA_TEXT")
    )) {
        $got = Get-Content -LiteralPath (Join-Path $destCu $pair[0]) -Raw
        if ($got -ne $pair[1]) { throw "cuda file '$($pair[0])' mismatch: got '$got'" }
    }
    if (@(Get-ChildItem -LiteralPath $destCu -Force -Filter ".erallm-*").Count -ne 0) {
        throw "leftover staging files found in $destCu"
    }
    Write-Host "[test-install-ps1] ok: -Cuda offline install"

    # Pre-seed prior install for negative preservation checks.
    $destPreserve = Join-Path $WorkBase "dest-preserve"
    New-Item -ItemType Directory -Force -Path $destPreserve | Out-Null
    foreach ($f in @("erallm.exe", "cublas64_12.dll", "cublasLt64_12.dll", "NVIDIA_CUDA_EULA.txt")) {
        [System.IO.File]::WriteAllText((Join-Path $destPreserve $f), "PRIOR_$f", [System.Text.UTF8Encoding]::new($false))
    }

    # 3. Mutually exclusive -Cuda and -NoCuda fails.
    Assert-Fails -Label "mutually-exclusive-flags" -ExpectedPattern "Cannot specify both" -Action {
        & $Installer -Version "v0.4.0" -LocalDir $relOk -InstallDir $destPreserve -Cuda -NoCuda -NoModifyPath
    }

    # 4. Duplicate SHA256SUMS.txt entry fails and preserves prior files.
    $relDup = Join-Path $WorkBase "rel-dup"
    Copy-Item -LiteralPath $relOk -Destination $relDup -Recurse
    $dupLine = (Get-Content -LiteralPath (Join-Path $relDup "SHA256SUMS.txt") | Where-Object { $_ -like "*cuda12.zip" } | Select-Object -First 1)
    Add-Content -LiteralPath (Join-Path $relDup "SHA256SUMS.txt") -Value $dupLine
    Assert-Fails -Label "duplicate-sha-entry" -ExpectedPattern "found 2" -Action {
        & $Installer -Version "v0.4.0" -LocalDir $relDup -InstallDir $destPreserve -Cuda -NoModifyPath
    }

    # 5. Corrupted archive checksum fails and preserves prior files.
    $relBadSha = Join-Path $WorkBase "rel-bad-sha"
    Copy-Item -LiteralPath $relOk -Destination $relBadSha -Recurse
    [System.IO.File]::WriteAllText((Join-Path $relBadSha "erallm-v0.4.0-x86_64-pc-windows-msvc-cuda12.zip"), "CORRUPTED", [System.Text.UTF8Encoding]::new($false))
    Assert-Fails -Label "bad-sha" -ExpectedPattern "SHA-256 mismatch" -Action {
        & $Installer -Version "v0.4.0" -LocalDir $relBadSha -InstallDir $destPreserve -Cuda -NoModifyPath
    }

    # 6. Missing cublasLt64_12.dll inside runtime ZIP fails before mutating ANY live file.
    $relMissDll = Join-Path $WorkBase "rel-miss-dll"
    Seed-ReleaseDir -ReleaseDir $relMissDll -Version "0.4.0" -DropCublasLt
    Assert-Fails -Label "missing-dll" -ExpectedPattern "cublasLt64_12\.dll" -Action {
        & $Installer -Version "v0.4.0" -LocalDir $relMissDll -InstallDir $destPreserve -Cuda -NoModifyPath
    }

    # 7. Locked erallm.exe during Phase 2 swap rolls back ALREADY-SWAPPED DLLs cleanly.
    $lockStream = [System.IO.File]::Open((Join-Path $destPreserve "erallm.exe"), [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    try {
        Assert-Fails -Label "mid-swap-rollback" -ExpectedPattern "." -Action {
            & $Installer -Version "v0.4.0" -LocalDir $relOk -InstallDir $destPreserve -Cuda -NoModifyPath
        }
    } finally {
        $lockStream.Dispose()
    }

    foreach ($f in @("erallm.exe", "cublas64_12.dll", "cublasLt64_12.dll", "NVIDIA_CUDA_EULA.txt")) {
        $got = Get-Content -LiteralPath (Join-Path $destPreserve $f) -Raw
        if ($got -ne "PRIOR_$f") {
            throw "preservation/rollback failed for '$f': expected 'PRIOR_$f', got '$got'"
        }
    }
    if (@(Get-ChildItem -LiteralPath $destPreserve -Force -Filter ".*.new.*").Count -ne 0 -or
        @(Get-ChildItem -LiteralPath $destPreserve -Force -Filter ".*.bak.*").Count -ne 0 -or
        @(Get-ChildItem -LiteralPath $destPreserve -Force -Filter ".erallm-*").Count -ne 0) {
        throw "leftover temp/backup files after rollback in $destPreserve"
    }
    Write-Host "[test-install-ps1] PASS: all 7 Windows offline installer & atomic rollback checks passed"
} finally {
    if (Test-Path -LiteralPath $WorkBase) {
        Remove-Item -LiteralPath $WorkBase -Recurse -Force -ErrorAction SilentlyContinue
    }
}
