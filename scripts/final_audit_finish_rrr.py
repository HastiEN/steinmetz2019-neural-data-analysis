"""Compatibility entry point; all cache/preflight checks run through Resume."""
import shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
shell=shutil.which('pwsh')
if not shell:raise RuntimeError('PowerShell 7 (pwsh) is required; see standalone installation instructions.')
subprocess.run([shell,'-NoProfile','-File',str(ROOT/'RUN_FINAL_SCIENTIFIC_AUDIT.ps1'),'-Mode','Resume','-Python',sys.executable],check=True)
