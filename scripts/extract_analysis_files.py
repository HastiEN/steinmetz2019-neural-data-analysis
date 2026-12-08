"""Extract exact analysis files from the verified official ZIP and nested TARs."""
import io
import json
import tarfile
import zipfile
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data' / 'original' / 'sessions'
STARTS = ('spikes.times', 'spikes.clusters', 'clusters.peakChannel', 'clusters._phy_annotation',
          'clusters.probes', 'clusters.originalIDs', 'channels.brainLocation', 'channels.probe',
          'trials.', 'wheelMoves.', 'passiveVisual.')


def extract_member(stream, name):
    folder = DEST / Path(name).stem
    folder.mkdir(exist_ok=True, parents=True)
    saved = []
    with tarfile.open(fileobj=stream, mode='r|*') as inner:
        for item in inner:
            filename = Path(item.name).name
            if item.isfile() and filename.startswith(STARTS):
                data = inner.extractfile(item).read()
                path = folder / filename
                path.write_bytes(data)
                saved.append(filename)
    (folder / '.analysis_files_extracted').write_text(json.dumps(saved), encoding='utf-8')
    print(f'{folder.name}: {len(saved)} files', flush=True)


def main():
    archive = ROOT / 'data' / 'original' / 'spikeAndBehavioralData.zip'
    checksum=hashlib.md5()
    with archive.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):checksum.update(block)
    if checksum.hexdigest()!='e7b684888dfdc350e5b6a4baf04221e0':
        raise RuntimeError('Original archive failed published MD5 verification; no extraction performed.')
    print('Original archive MD5 verified before extraction.',flush=True)
    with zipfile.ZipFile(archive) as zip_file:
        with zip_file.open('allData.tar') as tar_stream:
            with tarfile.open(fileobj=tar_stream, mode='r|') as outer:
                for member in outer:
                    if member.isfile() and member.name.endswith('.tar'):
                        extract_member(outer.extractfile(member), member.name)
    print('All analysis files extracted; source archive retained unchanged.', flush=True)


if __name__ == '__main__':
    main()
