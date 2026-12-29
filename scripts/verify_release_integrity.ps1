$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$forbidden = @(".jpg",".jpeg",".png",".bmp",".tif",".tiff",".gif",".webp",".dcm",".nii")
$maxBytes = 50MB
$errors = New-Object System.Collections.Generic.List[string]

$files = Get-ChildItem -Recurse -File $root | Where-Object { $_.FullName -notmatch '\\\.git\\' }
foreach ($f in $files) {
  $ext = $f.Extension.ToLower()
  if ($forbidden -contains $ext -or $f.Name.ToLower().EndsWith(".nii.gz")) {
    $errors.Add("FORBIDDEN_IMAGE: " + $f.FullName.Substring($root.Length + 1))
  }
  if ($f.Length -gt $maxBytes) {
    $errors.Add("OVERSIZED_FILE: " + $f.FullName.Substring($root.Length + 1))
  }
}

$sumsPath = Join-Path $root "manifests\SHA256SUMS.txt"
$checked = 0
foreach ($line in (Get-Content $sumsPath)) {
  if ([string]::IsNullOrWhiteSpace($line)) { continue }
  $parts = $line -split "  ", 2
  $expected = $parts[0].ToLower()
  $rel = $parts[1].Replace("/", "\")
  $target = Join-Path $root $rel
  if (!(Test-Path $target)) {
    $errors.Add("MISSING_FILE: " + $parts[1])
    continue
  }
  $actual = (Get-FileHash $target -Algorithm SHA256).Hash.ToLower()
  if ($actual -ne $expected) {
    $errors.Add("HASH_MISMATCH: " + $parts[1])
  }
  $checked++
}

$pol = Get-Content -Raw (Join-Path $root "manifests\v5_9fold_policies.json") | ConvertFrom-Json
$routerActual = (Get-FileHash (Join-Path $root ($pol.pathvqa_span_router.path.Replace("/","\"))) -Algorithm SHA256).Hash.ToLower()
if (-not $routerActual.StartsWith($pol.pathvqa_span_router.sha256_prefix)) {
  $errors.Add("ROUTER_HASH_MISMATCH")
}
foreach ($row in $pol.policies) {
  $rAct = (Get-FileHash (Join-Path $root ($row.risk_ckpt.Replace("/","\"))) -Algorithm SHA256).Hash.ToLower()
  $aAct = (Get-FileHash (Join-Path $root ($row.align_ckpt.Replace("/","\"))) -Algorithm SHA256).Hash.ToLower()
  if (-not $rAct.StartsWith($row.risk_sha256_prefix)) { $errors.Add("RISK_HASH_MISMATCH: " + $row.risk_ckpt) }
  if (-not $aAct.StartsWith($row.align_sha256_prefix)) { $errors.Add("ALIGN_HASH_MISMATCH: " + $row.align_ckpt) }
}

if ($errors.Count -gt 0) {
  $errors | ForEach-Object { Write-Error $_ }
  exit 1
}
Write-Host "[PASS] Scanned $($files.Count) files, verified $checked SHA-256 entries and all 19 Table-S18/router prefixes: 0 raw images, 0 oversized files."
