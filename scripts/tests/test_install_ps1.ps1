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

function New-StubExe {
    param([string]$OutPath, [string]$Message, [int]$ExitCode = 0)
    $parent = Split-Path -Parent $OutPath
    if (-not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    $escapedMsg = $Message.Replace('\', '\\').Replace('"', '\"')
    $srcPath = Join-Path $WorkBase ("stub-" + [guid]::NewGuid().ToString("N") + ".cs")
    $code = @"
using System;
public static class Program {
    public static int Main(string[] args) {
        if ($ExitCode == 0) {
            Console.WriteLine("$escapedMsg");
        } else {
            Console.Error.WriteLine("$escapedMsg");
        }
        return $ExitCode;
    }
}
"@
    [System.IO.File]::WriteAllText($srcPath, $code, [System.Text.UTF8Encoding]::new($false))
    $csc = @(
        (Join-Path $env:WINDIR "Microsoft.NET\Framework64\v4.0.30319\csc.exe"),
        (Join-Path $env:WINDIR "Microsoft.NET\Framework\v4.0.30319\csc.exe")
    ) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $csc) {
        throw "Windows .NET csc.exe not found to compile offline stub executable"
    }
    $out = & $csc /nologo /target:exe /optimize+ "/out:$OutPath" $srcPath 2>&1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $OutPath)) {
        throw "csc.exe failed to build $OutPath : $($out -join ' ')"
    }
    $hdr = [System.IO.File]::ReadAllBytes($OutPath)
    if ($hdr.Length -lt 2 -or $hdr[0] -ne 0x4D -or $hdr[1] -ne 0x5A) {
        throw "Stub '$OutPath' is not a valid PE executable"
    }
}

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
            $val = $Files[$rel]
            if ($val -is [System.IO.FileInfo]) {
                Copy-Item -LiteralPath $val.FullName -Destination $dst -Force
            } else {
                [System.IO.File]::WriteAllText($dst, [string]$val, [System.Text.UTF8Encoding]::new($false))
            }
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

$StubDir = Join-Path $WorkBase "stubs"
$PriorExe = Join-Path $StubDir "prior.exe"
$NoCudaExe = Join-Path $StubDir "nocuda.exe"
$CudaExe = Join-Path $StubDir "cuda12.exe"
$BadStartupExe = Join-Path $StubDir "bad_startup.exe"
New-StubExe -OutPath $PriorExe -Message "erallm 0.3.0 (prior)" -ExitCode 0
New-StubExe -OutPath $NoCudaExe -Message "erallm 0.4.0 (nocuda)" -ExitCode 0
New-StubExe -OutPath $CudaExe -Message "erallm 0.4.0 (cuda12)" -ExitCode 0
New-StubExe -OutPath $BadStartupExe -Message "simulated loader failure" -ExitCode 1

function Seed-ReleaseDir {
    param(
        [string]$ReleaseDir,
        [string]$Version = "0.4.0",
        [switch]$DropCublasLt,
        [switch]$FailingExe,
        [switch]$CorruptExe
    )
    New-Item -ItemType Directory -Force -Path $ReleaseDir | Out-Null
    $tag = "v$Version"
    $entries = [System.Collections.Generic.List[string]]::new()

    foreach ($variant in @("nocuda", "cuda12")) {
        $pkg = "erallm-$tag-x86_64-pc-windows-msvc-$variant"
        $zipName = "$pkg.zip"
        $exePayload = if ($CorruptExe) {
            "NOT_A_VALID_PE_BINARY"
        } elseif ($FailingExe) {
            [System.IO.FileInfo]::new($BadStartupExe)
        } elseif ($variant -eq "cuda12") {
            [System.IO.FileInfo]::new($CudaExe)
        } else {
            [System.IO.FileInfo]::new($NoCudaExe)
        }
        $hash = New-ZipFromMap -ZipPath (Join-Path $ReleaseDir $zipName) -Files @{
            "$pkg\erallm.exe"             = $exePayload
            "$pkg\LICENSE"                = "Apache-2.0"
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

    # 1. -NoCuda offline install from multi-line SHA256SUMS.txt + startup check.
    $destNc = Join-Path $WorkBase "dest-nocuda"
    & $Installer -Version "v0.4.0" -LocalDir $relOk -InstallDir $destNc -NoCuda -NoModifyPath
    $outNc = (& (Join-Path $destNc "erallm.exe") --version) | Out-String
    if ($LASTEXITCODE -ne 0 -or $outNc.Trim() -ne "erallm 0.4.0 (nocuda)") {
        throw "nocuda erallm.exe output mismatch: '$outNc'"
    }
    Write-Host "[test-install-ps1] ok: -NoCuda offline install"

    # 2. -Cuda offline install installs exe + both cuBLAS DLLs + EULA cleanly.
    $destCu = Join-Path $WorkBase "dest-cuda"
    & $Installer -Version "v0.4.0" -LocalDir $relOk -InstallDir $destCu -Cuda -NoModifyPath
    $outCu = (& (Join-Path $destCu "erallm.exe") --version) | Out-String
    if ($LASTEXITCODE -ne 0 -or $outCu.Trim() -ne "erallm 0.4.0 (cuda12)") {
        throw "cuda erallm.exe output mismatch: '$outCu'"
    }
    foreach ($pair in @(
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
    Copy-Item -LiteralPath $PriorExe -Destination (Join-Path $destPreserve "erallm.exe") -Force
    foreach ($f in @("cublas64_12.dll", "cublasLt64_12.dll", "NVIDIA_CUDA_EULA.txt")) {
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

    # 7. Checksum-valid non-starting exe fails Phase 0 startup verification BEFORE mutating live files.
    $relBadStart = Join-Path $WorkBase "rel-bad-startup"
    Seed-ReleaseDir -ReleaseDir $relBadStart -Version "0.4.0" -FailingExe
    Assert-Fails -Label "startup-verification-failure" -ExpectedPattern "failed startup verification" -Action {
        & $Installer -Version "v0.4.0" -LocalDir $relBadStart -InstallDir $destPreserve -Cuda -NoModifyPath
    }

    # 8. Checksum-valid corrupt (non-PE) exe fails Phase 0 startup verification cleanly BEFORE mutating live files.
    $relCorrupt = Join-Path $WorkBase "rel-corrupt-pe"
    Seed-ReleaseDir -ReleaseDir $relCorrupt -Version "0.4.0" -CorruptExe
    Assert-Fails -Label "corrupt-pe-startup-failure" -ExpectedPattern "failed startup verification" -Action {
        & $Installer -Version "v0.4.0" -LocalDir $relCorrupt -InstallDir $destPreserve -Cuda -NoModifyPath
    }

    # 9. Read-locked erallm.exe during Phase 2b File.Replace rolls back ALREADY-SWAPPED DLLs cleanly.
    $lockStream = [System.IO.File]::Open((Join-Path $destPreserve "erallm.exe"), [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
    try {
        Assert-Fails -Label "mid-swap-rollback" -ExpectedPattern "." -Action {
            & $Installer -Version "v0.4.0" -LocalDir $relOk -InstallDir $destPreserve -Cuda -NoModifyPath
        }
    } finally {
        $lockStream.Dispose()
    }

    $priorOut = (& (Join-Path $destPreserve "erallm.exe") --version) | Out-String
    if ($LASTEXITCODE -ne 0 -or $priorOut.Trim() -ne "erallm 0.3.0 (prior)") {
        throw "preservation/rollback failed for erallm.exe: got '$priorOut'"
    }
    foreach ($f in @("cublas64_12.dll", "cublasLt64_12.dll", "NVIDIA_CUDA_EULA.txt")) {
        $got = Get-Content -LiteralPath (Join-Path $destPreserve $f) -Raw
        if ($got -ne "PRIOR_$f") {
            throw "preservation/rollback failed for '$f': expected 'PRIOR_$f', got '$got'"
        }
    }
    if (@(Get-ChildItem -LiteralPath $destPreserve -Force -Filter ".*.new.*").Count -ne 0 -or
        @(Get-ChildItem -LiteralPath $destPreserve -Force -Filter ".erallm-backup-*").Count -ne 0 -or
        @(Get-ChildItem -LiteralPath $destPreserve -Force -Filter ".erallm-*").Count -ne 0) {
        throw "leftover staging/backup files after rollback in $destPreserve"
    }

    # 10. Pre-existing un-restored backup dir from an earlier failed attempt in the same session
    # MUST NOT be overwritten or deleted by a subsequent retry.
    $priorBakDir = Join-Path $destPreserve ".erallm-backup-prior-$PID"
    New-Item -ItemType Directory -Force -Path $priorBakDir | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $priorBakDir "0-cublas64_12.dll"), "ORIGINAL_UNRESTORED_CUBLAS", [System.Text.UTF8Encoding]::new($false))
    $lockStream2 = [System.IO.File]::Open((Join-Path $destPreserve "erallm.exe"), [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
    try {
        Assert-Fails -Label "same-session-backup-isolation" -ExpectedPattern "." -Action {
            & $Installer -Version "v0.4.0" -LocalDir $relOk -InstallDir $destPreserve -Cuda -NoModifyPath
        }
    } finally {
        $lockStream2.Dispose()
    }
    $keptPrior = Get-Content -LiteralPath (Join-Path $priorBakDir "0-cublas64_12.dll") -Raw
    if ($keptPrior -ne "ORIGINAL_UNRESTORED_CUBLAS") {
        throw "retry modified or deleted prior un-restored backup: got '$keptPrior'"
    }
    Write-Host "[test-install-ps1] PASS: all 10 Windows offline installer, startup verification & atomic rollback checks passed"
} finally {
    if (Test-Path -LiteralPath $WorkBase) {
        Remove-Item -LiteralPath $WorkBase -Recurse -Force -ErrorAction SilentlyContinue
    }
}
