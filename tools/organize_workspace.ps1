<#
.SYNOPSIS
One-time, reversible 2026-12-02 lab-handoff organization. Default is a preview.
.DESCRIPTION
Moves explicitly named artifacts into paper/, results/imported/, artifacts/,
and a dated local archive. It never deletes run data or overwrites a destination.
All source and destination paths are checked before moving anything.
Run from any directory: powershell -File tools/organize_workspace.ps1 -Apply
#>
param([switch]$Apply)
$ErrorActionPreference = 'Stop'
$workspaceRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')).TrimEnd('\')
$archiveRelative = '_archive/cleanup_20261202'

function Checked-WorkspacePath([string]$relative) {
    if ([IO.Path]::IsPathRooted($relative)) { throw "Expected a relative path: $relative" }
    $resolved = [IO.Path]::GetFullPath((Join-Path $workspaceRoot $relative))
    if (-not $resolved.StartsWith($workspaceRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Outside the workspace: $resolved"
    }
    $cursor = $resolved
    while ($cursor -and $cursor -ne $workspaceRoot) {
        if (Test-Path -LiteralPath $cursor) {
            $item = Get-Item -LiteralPath $cursor -Force
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Link/junction refused: $cursor" }
        }
        $cursor = Split-Path -Parent $cursor
    }
    return $resolved
}

$moves = [Collections.Generic.List[object]]::new()
function Plan-Move([string]$source, [string]$destination, [string]$reason) {
    $src = Checked-WorkspacePath $source
    $dst = Checked-WorkspacePath $destination
    if (-not (Test-Path -LiteralPath $src)) { return }
    if (Test-Path -LiteralPath $dst) { throw "Destination already exists; nothing will be overwritten: $dst" }
    if ($dst.StartsWith($src + '\', [StringComparison]::OrdinalIgnoreCase)) { throw "Cannot move into itself: $src" }
    $moves.Add([pscustomobject]@{ source=$source; destination=$destination; reason=$reason })
}

Plan-Move 'DIRP__CVPR_27_' 'paper/cvpr2027' 'Manuscript source; preserve the complete tree'
Plan-Move 'DIRP_CVPR27_Supplementary_Anonymous' 'paper/supplementary' 'Supplement source; preserve the complete tree'
foreach ($name in @('CVPR_2027_appendix.pdf','DIRP_CVPR27_Supplementary.pdf')) {
    Plan-Move $name "paper/submissions/$name" 'Submitted PDF snapshot'
}
foreach ($name in @('DIRP_experiments_numbers_updated_v4.changes.csv','DIRP_experiments_numbers_updated_v4.review.md',
                    'DIRP_experiments_numbers_updated_v4.tex','DIRP_experiments_updated_v4_bolding_fixed.tex')) {
    Plan-Move $name "paper/drafts/$name" 'Preserved draft/edit history'
}
foreach ($name in @('modern_baselines_results','modern_baselines_v3_results','modern_angles_yolo_v3_results','impact_v4_all_results')) {
    Plan-Move $name "results/imported/$name" 'Preserved server evidence; no changes to internal files'
}
foreach ($name in @('Clean_Day_Images_for_Peer','Night_Attack_Images_for_Peer')) {
    Plan-Move $name "artifacts/peer_exports/$name" 'Prepared peer export; raw physical_experiment stays in place'
}
foreach ($file in Get-ChildItem -LiteralPath $workspaceRoot -File -Filter '*.zip') {
    if ($file.Name.StartsWith('.pytest')) { continue }
    Plan-Move $file.Name "artifacts/exports/$($file.Name)" 'Preserved archive/distribution bundle'
}
if (Test-Path -LiteralPath (Join-Path $workspaceRoot 'DIRP_All_Baseline_Runs_20261116.zip.sha256')) {
    Plan-Move 'DIRP_All_Baseline_Runs_20261116.zip.sha256' 'artifacts/exports/DIRP_All_Baseline_Runs_20261116.zip.sha256' 'Keep archive checksum beside its ZIP'
}
foreach ($name in @('DIRP_12in_Five_Model_Print_Kit','DIRP_12in_Five_Model_Quadrant_Masks',
                   'DIRP_12in_Five_Model_Print_Kit.zip','YOLO8_existing_quadrants_NOT_YOLO11',
                   'YOLO8_existing_quadrants_NOT_YOLO11.zip')) {
    Plan-Move "print_handoff/$name" "$archiveRelative/old_print_kits/$name" 'Superseded stencil set; current one-mask-per-model kit stays in place'
}
foreach ($name in @('Physical_Experiments_Lab_Plan.pptx','Physical_Experiments_Lab_Plan_preview.png',
                   'Physical_Experiments_5_Slides.pptx','Physical_Experiments_5_Slides_preview.png',
                   'build_physical_experiments_deck.py')) {
    Plan-Move "slides/$name" "$archiveRelative/old_slides/$name" 'Superseded deck; current corrected five-slide handoff stays in place'
}
Plan-Move 'ds' "$archiveRelative/root_misc/ds" 'Unclassified root artifact retained rather than deleted'
Plan-Move 'modern_angles_yolo_v3.log' "$archiveRelative/logs/modern_angles_yolo_v3.log" 'Historical console log; raw results retained separately'

$moves | Format-Table source,destination,reason -AutoSize
if (-not $Apply) {
    Write-Output "Preview only: $($moves.Count) moves. Use -Apply to carry them out."
    exit 0
}
$manifestDirectory = Checked-WorkspacePath $archiveRelative
New-Item -ItemType Directory -Path $manifestDirectory -Force | Out-Null
$manifestPath = Join-Path $manifestDirectory 'moves.csv'
foreach ($move in $moves) {
    $src = Checked-WorkspacePath $move.source
    $dst = Checked-WorkspacePath $move.destination
    if (Test-Path -LiteralPath $dst) { throw "Destination appeared during organization: $dst" }
    New-Item -ItemType Directory -Path (Split-Path -Parent $dst) -Force | Out-Null
    # Native PowerShell end-to-end: no interpolation into another shell.
    Move-Item -LiteralPath $src -Destination $dst
    $move | Export-Csv -LiteralPath $manifestPath -NoTypeInformation -Append -Encoding UTF8
}
Write-Output "Moved $($moves.Count) items. Every old/new path is recorded in $manifestPath"
