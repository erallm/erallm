# Provision minimal NVIDIA CUDA 12.8.1 Toolkit (official redist archives, SHA-256 verified)
# and VS 2022 x64 MSVC toolchain environment on 0-GPU Windows CI runners.
param(
    [string]$InstallDir = "C:\cuda\v12.8",
    [switch]$SkipMsvcEnv
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$BaseUrl = "https://developer.download.nvidia.com/compute/cuda/redist"
# Pinned from NVIDIA official redistrib_12.8.1.json (CUDA 12.8.1, supports VS 2022 17.x and sm_75..sm_120).
$Archives = @(
    @{
        Name   = "cuda_cudart"
        RelUrl = "cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.8.90-archive.zip"
        Sha256 = "4a39058fd8519444a81cfc7ae055d136f48d1a31ffa41ae255b35b2edd61e13b"
    },
    @{
        Name   = "cuda_nvcc"
        RelUrl = "cuda_nvcc/windows-x86_64/cuda_nvcc-windows-x86_64-12.8.93-archive.zip"
        Sha256 = "9fdc70b4271ed9aad4d64cd7076a7d96ec36512d074b9995fe638de669197391"
    },
    @{
        Name   = "libcublas"
        RelUrl = "libcublas/windows-x86_64/libcublas-windows-x86_64-12.8.4.1-archive.zip"
        Sha256 = "57a470112cec7e112c95253dde8b3c7184d795dbd92b0bde77a4cb7f8c94c8aa"
    },
    @{
        Name   = "cuda_cccl"
        RelUrl = "cuda_cccl/windows-x86_64/cuda_cccl-windows-x86_64-12.8.90-archive.zip"
        Sha256 = "bd8548fa1ae82f92910bebc3079e14bd58c5a92aa64596d46bd610a478cb39d7"
    }
)

$RequiredFiles = @(
    (Join-Path $InstallDir "bin\nvcc.exe"),
    (Join-Path $InstallDir "bin\cublas64_12.dll"),
    (Join-Path $InstallDir "bin\cublasLt64_12.dll"),
    (Join-Path $InstallDir "lib\x64\cudart_static.lib"),
    (Join-Path $InstallDir "lib\x64\cublas.lib"),
    (Join-Path $InstallDir "include\cuda_runtime.h"),
    (Join-Path $InstallDir "include\cublas_v2.h"),
    (Join-Path $InstallDir "include\thrust\version.h"),
    (Join-Path $InstallDir "NVIDIA_CUDA_EULA.txt")
)

$AllPresent = @($RequiredFiles | Where-Object { -not (Test-Path -LiteralPath $_) }).Count -eq 0
if ($AllPresent) {
    Write-Host "[setup_windows_cuda] Reusing cached CUDA 12.8.1 toolkit at $InstallDir"
} else {
    Write-Host "[setup_windows_cuda] Installing CUDA 12.8.1 redist archives into $InstallDir"
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    $WorkRoot = if ($env:RUNNER_TEMP) {
        Join-Path $env:RUNNER_TEMP "cuda-redist-12.8.1"
    } else {
        Join-Path (Get-Location) "target\ref_audit\cuda-redist-12.8.1"
    }
    if (Test-Path -LiteralPath $WorkRoot) {
        Remove-Item -LiteralPath $WorkRoot -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $WorkRoot | Out-Null

    try {
        foreach ($Item in $Archives) {
            $Url = "$BaseUrl/$($Item.RelUrl)"
            $ZipPath = Join-Path $WorkRoot "$($Item.Name).zip"
            $ExtractDir = Join-Path $WorkRoot $Item.Name
            Write-Host "[setup_windows_cuda] Downloading $($Item.Name)..."
            & curl.exe --fail --silent --show-error --location --retry 5 --retry-delay 3 -o $ZipPath $Url
            if ($LASTEXITCODE -ne 0) {
                throw "curl failed downloading $Url (exit=$LASTEXITCODE)"
            }
            $GotHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $ZipPath).Hash.ToLowerInvariant()
            if ($GotHash -ne $Item.Sha256) {
                throw "SHA-256 mismatch for $($Item.Name): got $GotHash, expected $($Item.Sha256)"
            }
            New-Item -ItemType Directory -Force -Path $ExtractDir | Out-Null
            & 7z x -y "-o$ExtractDir" $ZipPath | Out-Null
            if ($LASTEXITCODE -ne 0) {
                throw "7z extraction failed for $ZipPath (exit=$LASTEXITCODE)"
            }
            $InnerDirs = @(Get-ChildItem -LiteralPath $ExtractDir -Directory)
            $SourceDir = if ($InnerDirs.Count -eq 1) { $InnerDirs[0].FullName } else { $ExtractDir }
            & robocopy $SourceDir $InstallDir /E /NFL /NDL /NJH /NJS /NC /NS /NP | Out-Null
            $Rc = $LASTEXITCODE
            $global:LASTEXITCODE = 0
            if ($Rc -ge 8) {
                throw "robocopy failed merging $($Item.Name) into $InstallDir (exit=$Rc)"
            }
            if ($Item.Name -eq "libcublas") {
                $LicPath = Join-Path $SourceDir "LICENSE"
                if (-not (Test-Path -LiteralPath $LicPath)) {
                    throw "Required NVIDIA LICENSE file missing from libcublas archive at $LicPath"
                }
                Copy-Item -LiteralPath $LicPath -Destination (Join-Path $InstallDir "NVIDIA_CUDA_EULA.txt") -Force
            }
            Remove-Item -LiteralPath $ZipPath -Force
            Remove-Item -LiteralPath $ExtractDir -Recurse -Force
        }
    } finally {
        if (Test-Path -LiteralPath $WorkRoot) {
            Remove-Item -LiteralPath $WorkRoot -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

foreach ($Req in $RequiredFiles) {
    if (-not (Test-Path -LiteralPath $Req)) {
        throw "Required CUDA toolkit file missing after setup: $Req"
    }
}

$CudaBin = Join-Path $InstallDir "bin"
$env:CUDA_PATH = $InstallDir
$env:CUDA_HOME = $InstallDir
$env:PATH = "$CudaBin;$env:PATH"

if ($env:GITHUB_ENV) {
    "CUDA_PATH=$InstallDir" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
    "CUDA_HOME=$InstallDir" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
}
if ($env:GITHUB_PATH) {
    $CudaBin | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append
}

if (-not $SkipMsvcEnv) {
    $VsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path -LiteralPath $VsWhere)) {
        throw "vswhere.exe not found at $VsWhere"
    }
    $VsRoot = (& $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath).Trim()
    if (-not $VsRoot) {
        throw "Visual Studio C++ x64 build tools not found via vswhere.exe"
    }
    $VcVars = Join-Path $VsRoot "VC\Auxiliary\Build\vcvarsall.bat"
    if (-not (Test-Path -LiteralPath $VcVars)) {
        throw "vcvarsall.bat not found at $VcVars"
    }
    Write-Host "[setup_windows_cuda] Importing MSVC x64 environment from $VcVars"
    $Before = @{}
    foreach ($Entry in Get-ChildItem Env:) {
        $Before[$Entry.Name.ToUpperInvariant()] = $Entry.Value
    }
    $CmdLine = "`"$VcVars`" x64 >nul && set"
    $EnvLines = & cmd.exe /d /s /c $CmdLine
    if ($LASTEXITCODE -ne 0) {
        throw "vcvarsall.bat x64 failed (exit=$LASTEXITCODE)"
    }
    foreach ($Line in $EnvLines) {
        $Eq = $Line.IndexOf('=')
        if ($Eq -le 0) { continue }
        $Name = $Line.Substring(0, $Eq)
        $Val = $Line.Substring($Eq + 1)
        $Upper = $Name.ToUpperInvariant()
        if ($Upper -eq "PATH") {
            $OldParts = @($env:PATH -split ';' | Where-Object { $_ })
            $NewParts = @($Val -split ';' | Where-Object { $_ } | Where-Object { $OldParts -notcontains $_ })
            if ($NewParts.Count -gt 0) {
                $env:PATH = (($NewParts -join ';') + ';' + $env:PATH)
                if ($env:GITHUB_PATH) {
                    foreach ($P in $NewParts) {
                        $P | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append
                    }
                }
            }
        } elseif ((-not $Before.ContainsKey($Upper)) -or ($Before[$Upper] -ne $Val)) {
            [System.Environment]::SetEnvironmentVariable($Name, $Val, "Process")
            if ($env:GITHUB_ENV -and $Upper -notin @("PROMPT", "COMSPEC", "CMDCMDLINE")) {
                "$Name=$Val" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
            }
        }
    }
}

Write-Host "[setup_windows_cuda] Verifying nvcc, cl, and lib..."
& (Join-Path $CudaBin "nvcc.exe") --version
if ($LASTEXITCODE -ne 0) { throw "nvcc --version failed" }
if (-not $SkipMsvcEnv) {
    & where.exe cl.exe
    & where.exe lib.exe
    & where.exe dumpbin.exe
}
Write-Host "[setup_windows_cuda] Ready: CUDA_PATH=$InstallDir"
