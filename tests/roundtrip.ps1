param(
    [string]$Decompiler = "$PSScriptRoot\..\bin\Release\CMD_Decompiler.exe",
    [string]$Fxc = "fxc.exe"
)

$ErrorActionPreference = "Stop"
$dir = "$PSScriptRoot\..\build\roundtrip"
New-Item -ItemType Directory -Path $dir -Force | Out-Null

function Get-ShaderSignature([string]$Listing) {
    $rows = foreach ($line in Get-Content -LiteralPath $Listing) {
        if ($line -match '^// (Input|Output) signature:') { $stage = $Matches[1] }
        if ($stage -and $line -match '^// \w+\s+\d+\s+[xyzw]+\s+\d+\s+\w+\s+\w+') {
            "$stage " + (($line -split '\s+')[1..6] -join ' ')
        }
    }
    ($rows | Sort-Object) -join "|"
}

$cases = @(
    @("vs_4_0", "vs"),
    @("ps_5_0", "ps"),
    @("cs_5_0", "cs"),
    @("ps_4_1", "outline"),
    @("ps_5_0", "mask"),
    @("vs_5_0", "packed"),
    @("vs_5_0", "split"),
    @("ps_5_0", "colorScalePS"),
    @("ps_5_0", "bits"),
    @("ps_5_0", "indexedMin"),
    @("ps_5_0", "combinedSampler"),
    @("ps_5_0", "packedPS"),
    @("ps_5_1", "table"),
    @("cs_5_1", "minPrecisionAbs"),
    @("cs_5_0", "wordcopy")
)
foreach ($case in $cases) {
    $profile, $entry = $case
    $source = if ($entry.Length -eq 2) { "roundtrip.hlsl" } else { "edgecases.hlsl" }
    foreach ($mode in "full", "stripped") {
        $file = "$dir\$entry-$profile-$mode.cso"
        $flags = @()
        if ($mode -eq "stripped") { $flags += "/Qstrip_reflect" }
        if ($entry -eq "combinedSampler") { $flags += "/Gec", "/DLEGACY_SAMPLER=1" }
        if ($entry -eq "cs") { $flags += "/DCOMPUTE=1" }
        if ($profile.EndsWith("_5_1")) { $flags += "/DMODEL51=1" }
        & $Fxc /nologo /T $profile /E $entry @flags /Fc "$file.asm" /Fo $file "$PSScriptRoot\$source"
        if ($LASTEXITCODE -ne 0) { throw "Failed to compile $file" }
        & $Decompiler -D -V $file
        if ($LASTEXITCODE -ne 0) { throw "Failed to round-trip $file" }

        $path = [IO.Path]::ChangeExtension($file, "hlsl")
        & $Fxc /nologo /T $profile /O3 /Fc "$file.new.asm" /Fo "$file.new.cso" $path
        if ($LASTEXITCODE -ne 0) { throw "Failed to optimize $path" }
        $signature = Get-ShaderSignature "$file.asm"
        if (!$signature -and !$profile.StartsWith("cs_")) { throw "No signature in $file.asm" }
        if ($signature -ne (Get-ShaderSignature "$file.new.asm")) {
            throw "Changed input or output registers in $file"
        }
        $hlsl = Get-Content -LiteralPath $path -Raw
        if ($entry -eq "colorScalePS" -and $mode -eq "full" -and $hlsl -notmatch 'float3 ColorScale : packoffset\(c4\.y\)') {
            throw "Lost the float3 after a packed bool in $file"
        }
        if ($hlsl -match "Created with 3Dmigoto|#define cmp\s+-|\n  return;\s*}\s*$") {
            throw "Unexpected header, comparison macro or trailing return in $file"
        }
        if ($entry -eq "outline" -and $mode -eq "full" -and $hlsl -notmatch '-float2\(outlineThinFade\.x, outlineThinMax\)') {
            throw "Lost a lane in the packed constant buffer swizzle in $file"
        }
        if ($entry -eq "ps" -and $mode -eq "full" -and ($hlsl -cnotmatch 'SamplerState linearSampler :' -or $hlsl -cnotmatch 'source\.Sample\(linearSampler,' -or $hlsl -cnotmatch 'cbuffer Params :')) {
            throw "Lost reflected resource names in $file"
        }
        if ($entry -eq "table" -and $mode -eq "full" -and ($hlsl -cnotmatch 'param\[3\] : register' -or $hlsl -cnotmatch 'param\[1\]\.data' -or $hlsl -cnotmatch 'SamplerState samp :')) {
            throw "Lost reflected descriptor names in $file"
        }
        if ($entry -eq "combinedSampler" -and $mode -eq "full" -and ($hlsl -cnotmatch 'legacy : register\(t' -or $hlsl -cnotmatch 'SamplerComparisonState legacy_s :' -or $hlsl -cnotmatch 'SamplerState legacy_s_ :')) {
            throw "Combined sampler hid a reflected resource in $file"
        }
        if ($entry -eq "indexedMin" -and $hlsl -notmatch 'float4 x\d+\[4\] = \(float4\[4\]\)0;') {
            throw "Missing initializer for array filled by a loop in $file"
        }
        if ($entry -eq "mask" -and ($hlsl -match 'int2\(0\.5' -or $hlsl -notmatch '0\.5,\s*0\.25')) {
            throw "Truncated a float select in $file"
        }
        if ($entry -eq "minPrecisionAbs" -and $hlsl -notmatch 'max\(abs\([^)]+\),\s*abs\([^)]+\)\)') {
            throw "Lost an absolute value around a minimum-precision operand in $file"
        }
        if ($entry -eq "wordcopy" -and (Get-Content -LiteralPath "$file.new.asm" -Raw) -notmatch "movc r\d\.\w, r\d\.\w, l\(1\), l\(0\)") {
            throw "Flushed a small integer copied between word registers in $file"
        }
        if ($entry -eq "table" -and ($hlsl -notmatch 'NonUniformResourceIndex' -or $hlsl -notmatch '\[3\] : register\(b2, space1\)')) {
            throw "Lost a descriptor index or binding in $file"
        }
    }
}

# Verify that source comments stay opt-in and that the compiler ignores the entire footer.
$debugFile = "$dir\embedded.cso"
$debugPath = [IO.Path]::ChangeExtension($debugFile, "hlsl")
& $Fxc /nologo /T ps_5_0 /E ps /Zi /Fo $debugFile "$PSScriptRoot\roundtrip.hlsl"
if ($LASTEXITCODE) { throw "Failed to compile debug shader" }
& $Decompiler -D $debugFile
if ($LASTEXITCODE) { throw "Failed to decompile debug shader" }
$plain = Get-Content -LiteralPath $debugPath -Raw
& $Decompiler -D -V --debug-source $debugFile
if ($LASTEXITCODE) { throw "Failed to decompile with debug source" }
$annotated = Get-Content -LiteralPath $debugPath -Raw
if (!$annotated.StartsWith($plain) -or $plain.Contains("Embedded source:") -or $annotated -notmatch '(?m)^// Embedded source: .*roundtrip.hlsl' -or $annotated -notmatch '(?m)^// float4 ps\(') {
    throw "Lost original shader source or changed regular decompilation"
}
if ($annotated.Substring($plain.Length) -match '(?m)^(?!//)[^\r\n]') {
    throw "Embedded shader source escaped its comments"
}
