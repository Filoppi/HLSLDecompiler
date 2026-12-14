param(
    [string]$Decompiler = "$PSScriptRoot\..\bin\Release\CMD_Decompiler.exe",
    [string]$Fxc = "fxc.exe"
)

$ErrorActionPreference = "Stop"
$dir = "$PSScriptRoot\..\build\roundtrip"
New-Item -ItemType Directory -Path $dir -Force | Out-Null
foreach ($profile in "vs_4_0", "ps_5_0", "cs_5_0") {
    $entry = $profile.Substring(0, 2)
    foreach ($mode in "full", "stripped") {
        $file = "$dir\$profile-$mode.cso"
        $flags = @()
        if ($mode -eq "stripped") { $flags += "/Qstrip_reflect" }
        if ($entry -eq "cs") { $flags += "/DCOMPUTE=1" }
        & $Fxc /nologo /T $profile /E $entry @flags /Fo $file "$PSScriptRoot\roundtrip.hlsl"
        if ($LASTEXITCODE -ne 0) { throw "Failed to compile $file" }
        & $Decompiler -D -V $file
        if ($LASTEXITCODE -ne 0) { throw "Failed to round-trip $file" }
    }
}
