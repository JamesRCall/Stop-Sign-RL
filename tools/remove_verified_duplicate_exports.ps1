<#
.SYNOPSIS
Remove only ZIPs proven byte-identical to retained extractions by the audit.
.DESCRIPTION
Default is preview. Run audit_duplicate_exports.py immediately before -Apply.
The retained payload files and their hashes remain recorded in the audit JSON.
#>
param([switch]$Apply)
$ErrorActionPreference = 'Stop'
$workspaceRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')).TrimEnd('\')
$exportRoot = [IO.Path]::GetFullPath((Join-Path $workspaceRoot 'artifacts\exports'))
$reportPath = Join-Path $workspaceRoot '_archive\cleanup_20261202\duplicate_export_audit.json'
$report = Get-Content -LiteralPath $reportPath -Raw -Encoding UTF8 | ConvertFrom-Json
$allowedNames = @('physical_experiment.zip','Labeled_Data.zip','stop_clean_COMPLETE.zip',
    'stop_spray_COMPLETE.zip','Clean_Day_Images_for_Peer.zip','Night_Attack_Images.zip',
    'modern_baselines_results.zip','modern_baselines_v3_results.zip',
    'modern_angles_yolo_v3_results.zip','impact_v4_all_results.zip')
$targets = @()
foreach ($row in $report.comparisons) {
    if ($row.status -ne 'verified_duplicate') { continue }
    $path = [IO.Path]::GetFullPath($row.archive)
    if ((Split-Path -Parent $path) -ne $exportRoot -or (Split-Path -Leaf $path) -notin $allowedNames) {
        throw "Unexpected archive target: $path"
    }
    if (-not (Test-Path -LiteralPath $path)) { continue }
    $item = Get-Item -LiteralPath $path
    if ($item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $item.Length -ne $row.archive_bytes) {
        throw "Archive changed since comparison: $path"
    }
    if ($row.verified_files.Count -eq 0) { throw "No retained payload for $path" }
    foreach ($payload in $row.verified_files) {
        $retained = [IO.Path]::GetFullPath($payload.retained_file)
        if (-not $retained.StartsWith($workspaceRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw "Retained payload outside workspace: $retained"
        }
        if (-not (Test-Path -LiteralPath $retained) -or (Get-Item -LiteralPath $retained).Length -ne $payload.size) {
            throw "Retained payload changed since comparison: $retained"
        }
    }
    $targets += [pscustomobject]@{path=$path; bytes=$item.Length; retained_root=$row.extraction_root; verified_files=$row.verified_files.Count}
}
$targets | Format-Table -AutoSize
if (-not $Apply) { Write-Output 'Preview only. Use -Apply after reviewing the audit.'; exit 0 }
$logPath = Join-Path $workspaceRoot '_archive\cleanup_20261202\removed_duplicate_exports.csv'
foreach ($target in $targets) {
    # Only explicit files, never a recursive delete or a computed directory glob.
    $target | Export-Csv -LiteralPath $logPath -NoTypeInformation -Encoding UTF8 -Append
    Remove-Item -LiteralPath $target.path
}
$bytes = ($targets | Measure-Object -Property bytes -Sum).Sum
Write-Output "Removed $($targets.Count) redundant ZIPs ($bytes bytes). All verified extracted payload files remain."
