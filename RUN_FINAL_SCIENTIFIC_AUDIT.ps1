param(
    [ValidateSet('Review','Validate','Resume','Rebuild')][string]$Mode = 'Validate',
    [string]$Python = '',
    [string]$Matlab = '',
    [string]$ReportPython = ''
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$ProjectRoot = (Resolve-Path -LiteralPath $PSScriptRoot).Path.TrimEnd('\')
if (-not $Python) { $Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $Python)) { throw 'Create .venv and install requirements-final-audit.txt first.' }
if (-not $ReportPython) { $ReportPython = $Python }
if (-not $Matlab) {
    if ($env:IPM_MATLAB) { $Matlab = $env:IPM_MATLAB }
    else {
        $MatlabCommand = Get-Command matlab -ErrorAction SilentlyContinue
        if ($MatlabCommand) { $Matlab = $MatlabCommand.Source }
        else { $Matlab = 'C:\Program Files\MATLAB\R2024b\bin\matlab.exe' }
    }
}
if ($Mode -notin @('Review','Validate')) { $env:IPM_MATLAB = $Matlab }

# Rebuild preserves the previous scientific record; no recursive deletion.
function Backup-Derived {
    $BackupRoot = Join-Path $ProjectRoot ('work\final_audit_runs\' + [DateTime]::UtcNow.ToString('yyyyMMdd_HHmmss_fff'))
    New-Item -ItemType Directory -Path $BackupRoot -Force | Out-Null
    $ResolvedBackup = (Resolve-Path -LiteralPath $BackupRoot).Path
    if (-not $ResolvedBackup.StartsWith($ProjectRoot + '\work\final_audit_runs\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe backup target.' }
    foreach ($Relative in @('data\processed\final_audit_preprocessing','data\processed\final_audit','figures\final_audit','logs\final_audit','deliverables\final_scientific_audit')) {
        $Candidate = Join-Path $ProjectRoot $Relative
        if (Test-Path -LiteralPath $Candidate) {
            $ResolvedSource = (Resolve-Path -LiteralPath $Candidate).Path
            if (-not $ResolvedSource.StartsWith($ProjectRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe source target.' }
            $Destination = Join-Path $ResolvedBackup $Relative.Replace('\','_')
            if (-not [IO.Path]::GetFullPath($Destination).StartsWith($ResolvedBackup + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe move target.' }
            Move-Item -LiteralPath $ResolvedSource -Destination $Destination
        }
    }
}
$LogRoot = Join-Path $ProjectRoot 'logs\final_audit'
New-Item -ItemType Directory -Path $LogRoot -Force | Out-Null
$RunLog = Join-Path $LogRoot ('runner_' + [DateTime]::UtcNow.ToString('yyyyMMdd_HHmmss') + '.log')
$StageReceipts = [Collections.Generic.List[object]]::new()
$ReceiptRoot = Join-Path $ProjectRoot 'work\run_records'
New-Item -ItemType Directory -Path $ReceiptRoot -Force | Out-Null
$ReceiptPath = Join-Path $ReceiptRoot ($Mode + '_' + [DateTime]::UtcNow.ToString('yyyyMMdd_HHmmss_fff') + '.json')
function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    Write-Host ('Running: ' + $Executable + ' ' + ($Arguments -join ' '))
    $Started = [DateTime]::UtcNow.ToString('o')
    & $Executable @Arguments 2>&1 | Tee-Object -FilePath $RunLog -Append | Out-Host
    $StageReceipts.Add(@{executable=$Executable;arguments=$Arguments;started_utc=$Started;finished_utc=[DateTime]::UtcNow.ToString('o');exit_code=$LASTEXITCODE})
    if ($LASTEXITCODE -ne 0) { throw ('Stage failed with exit code ' + $LASTEXITCODE) }
}
function Python-Stage([string]$Name, [string[]]$StageArgs = @()) {
    Invoke-Checked $Python (@((Join-Path $ProjectRoot ('scripts\' + $Name + '.py'))) + $StageArgs)
}
function Matlab-Stage([string]$Expression) {
    $ScriptsPath = (Join-Path $ProjectRoot 'scripts').Replace('\','/').Replace("'","''")
    Invoke-Checked $Matlab @('-batch',("addpath('" + $ScriptsPath + "'); " + $Expression))
}
function Native-Phase([string]$Label, [string]$NativeFunction) {
    Python-Stage 'final_audit_cache' @($Label)
    $PlanPath = Join-Path $ProjectRoot ('data\processed\final_audit\cache_plan_' + $Label + '.json')
    $Plan = Get-Content -LiteralPath $PlanPath -Raw | ConvertFrom-Json
    if ($Plan.required_outputs_to_compute -gt 0) {
        Matlab-Stage $NativeFunction
    } else {
        if ($Mode -eq 'Rebuild') { throw ('Rebuild found unexpected cached native outputs for ' + $Label + '; cannot claim a complete scratch rebuild.') }
        Write-Host ('Verified cache hit: ' + $Label + ', ' + $Plan.validated_cached_outputs + ' outputs; no MATLAB fit launched.')
        $StageReceipts.Add(@{execution='cache_reused';phase=$Label;validated_outputs=$Plan.validated_cached_outputs;computed_outputs=0;exit_code=0})
    }
    Python-Stage 'final_audit_cache' @($Label,'--seal')
}
Push-Location -LiteralPath $ProjectRoot
try {
    Python-Stage 'final_audit_preflight' @('--mode',$Mode)
    if ($Mode -eq 'Rebuild') { Backup-Derived; New-Item -ItemType Directory -Path $LogRoot -Force | Out-Null }
    if ($Mode -notin @('Review','Validate')) {
        Python-Stage 'final_audit_preprocess'
        Matlab-Stage 'final_audit_matlab_fixture'
        Python-Stage 'final_audit_validate_matlab'
        Python-Stage 'final_audit_build_bank'
        Python-Stage 'final_audit_source_integrity'
        Native-Phase 'full' 'final_audit_rrr_phase1'
        Python-Stage 'final_audit_nested_bases' @('exclude')
        Native-Phase 'exclude' 'final_audit_rrr_phase2'
        Python-Stage 'final_audit_nested_bases' @('residual')
        Native-Phase 'nested' 'final_audit_rrr_phase3'
        Native-Phase 'kernels' 'final_audit_rrr_phase4'
        Python-Stage 'final_audit_population'
        Python-Stage 'final_audit_population_summary'
        Python-Stage 'final_audit_late_vispm' @('all')
        Python-Stage 'final_audit_select_examples'
        Python-Stage 'final_audit_evaluate_locked'
        Matlab-Stage 'final_audit_lambda_sensitivity'
        Python-Stage 'final_audit_finalize_panels'
        Python-Stage 'final_audit_figures'
    }
    if ($Mode -ne 'Review') {
        if ($Mode -eq 'Validate') { Python-Stage 'final_audit_source_integrity' }
        Python-Stage 'final_audit_behavior_concordance'
        Python-Stage 'final_audit_validate_invariants'
        Python-Stage 'final_audit_validate_artifacts'
        Python-Stage 'final_audit_export_models'
        Python-Stage 'final_audit_compare_frozen'
    } else {
        Write-Host 'Review mode: no raw-data or native-fitting validation is performed.'
    }
    Invoke-Checked $Python @('-m','ipykernel','install','--user','--name','ipm-project','--display-name','Python IPM Project')
    Python-Stage 'final_audit_intro_notebooks'
    Python-Stage 'final_audit_notebook'
    Invoke-Checked $ReportPython @((Join-Path $ProjectRoot 'scripts\final_audit_report.py'))
    @{status='passed';mode=$Mode;full_rebuild_executed=($Mode -eq 'Rebuild');stages=$StageReceipts} | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $ReceiptPath
    Write-Host ('Completed mode ' + $Mode + '. Receipt: ' + $ReceiptPath)
} catch {
    @{status='failed';mode=$Mode;full_rebuild_executed=$false;error=$_.Exception.Message;stages=$StageReceipts} | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $ReceiptPath
    throw
} finally { Pop-Location }
