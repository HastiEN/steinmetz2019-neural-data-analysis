"""Fail early with actionable prerequisites; no missing-data success claims."""
from pathlib import Path
import argparse,importlib.metadata as metadata,importlib.util,json,platform,sys,subprocess
from final_audit_provenance import verify_references
from final_audit_runtime import matlab_executable
ROOT=Path(__file__).resolve().parents[1]

def preflight(mode,root=ROOT):
    root=Path(root);errors=[];details={}
    packages=['numpy','scipy','pandas','matplotlib','pillow','nbformat','nbclient','nbconvert','ipykernel','jupyter-client','reportlab','pypdf','pypdfium2']
    details['python_packages']={}
    for name in packages:
        try:details['python_packages'][name]=metadata.version(name)
        except metadata.PackageNotFoundError:errors.append('Missing Python package '+name+'; install both requirements-final-audit*.txt files.')
    for file in [root/'requirements-final-audit.txt',root/'requirements-final-audit-report.txt']:
        if not file.exists():errors.append('Missing '+file.name);continue
        for line in file.read_text().splitlines():
            if '==' in line:
                name,wanted=line.split('==',1);found=details['python_packages'].get(name)
                if found is not None and found!=wanted:errors.append(f'Pinned version required: {name}=={wanted}, found {found}')
    if sys.version_info[:2]!=(3,13):errors.append('This release is validated/pinned for Python 3.13; create the documented environment.')
    if platform.system()!='Windows':errors.append('This release includes a Windows glmnet MEX and Arial report fonts. Non-Windows execution is not validated.')
    for file in ['src/final_audit_core.py','scripts/final_audit_runtime.py','resources/fonts/HelveticaNeueLTStd-Roman.cff',
                 'reference_results/matched_event_ids.json','reference_results/frozen_scientific_manifest.json']:
        if not (root/file).is_file():errors.append('Missing bundled dependency: '+file)
    for font in ['arial.ttf','arialbd.ttf','ariali.ttf']:
        if not (Path('C:/Windows/Fonts')/font).is_file():errors.append('Required report font missing: '+font)
    try:details['references']=verify_references(root)
    except Exception as exc:errors.append(str(exc))
    if mode=='Review':
        for file in ['logs/final_audit/audit_summary.json','logs/final_audit/final_panel_manifest.json',
                     'figures/final_audit/example_neurons.csv','data/processed/final_audit/full_model_results.csv']:
            if not (root/file).is_file():errors.append('Review output missing: '+file+'; use Resume with the raw dataset.')
    else:
        expected=json.loads((root/'resources/input_sha256_manifest.json').read_text())
        rawfiles=[name for name in expected if name.startswith('data/original/sessions/')]
        absent=[name for name in rawfiles if not (root/name).is_file()]
        if absent:errors.append(f'{len(absent)} raw arrays/tables missing. Download the official archive and run scripts/extract_analysis_files.py. First: {absent[0]}')
        archive=root/'data/original/spikeAndBehavioralData.zip'
        if not archive.is_file():errors.append('Original archive missing: data/original/spikeAndBehavioralData.zip (required for published MD5 verification).')
        elif archive.stat().st_size!=8862131563:errors.append('Original archive has an incorrect byte count; redownload/verify it.')
        sessions=sorted({Path(name).parent.name for name in rawfiles});details['expected_raw_sessions']=len(sessions)
        if mode=='Validate' and not errors:
            from final_audit_cache import check_bank,bank_signature,manage_phase
            bad=[name for name in sessions if not check_bank(root/'data/processed/final_audit'/name,
                bank_signature(root/'data/original/sessions'/name) if not absent else None)[0]]
            if bad:errors.append(f'{len(bad)} complete computational banks unavailable. Validate does not rebuild: run -Mode Resume first.')
            elif not absent:
                for phase in ['full','exclude','nested','kernels']:
                    try:manage_phase(phase,check_only=True)
                    except Exception as exc:errors.append(str(exc))
    if mode in ['Resume','Rebuild']:
        try:
            executable=matlab_executable();details['matlab_executable']=executable
            details['matlab_live_test']='Not executed by static preflight. The mandatory final_audit_matlab_fixture stage tests MATLAB licensing, gausswin and the native glmnet MEX before any model estimation.'
        except Exception as exc:errors.append(str(exc))
        if not (root/'references/glmnet_matlab/glmnetMex.mexw64').is_file():errors.append('Windows glmnetMex.mexw64 missing; install/build the pinned glmnet dependency.')
    result={'status':'failed' if errors else 'passed','mode':mode,'errors':errors,'details':details,
            'scope':'Static prerequisites/source hashes. MATLAB license/MEX/function execution is separately tested by final_audit_matlab_fixture before reconstruction.'}
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['Review','Validate','Resume','Rebuild'],required=True);args=parser.parse_args()
    result=preflight(args.mode);print(json.dumps(result,indent=2))
    log=ROOT/'work/preflight';log.mkdir(parents=True,exist_ok=True)
    (log/(args.mode+'.json')).write_text(json.dumps(result,indent=2))
    if result['errors']:raise SystemExit(2)
