"""Reconstruct the frozen source version in this repository using separately authorized official archives."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile
import zipfile

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def apply_patch(raw, patch):
    source = raw.decode('utf-8').splitlines(keepends=True)
    lines = patch.decode('utf-8').splitlines(keepends=True)
    output, position, i = [], 0, 2
    if not lines[0].startswith('--- ') or not lines[1].startswith('+++ '):
        raise ValueError('invalid patch header')
    while i < len(lines):
        match = re.fullmatch(r'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@\n', lines[i])
        if not match:
            raise ValueError('invalid hunk header')
        start, old_count = int(match[1]), int(match[2] or 1)
        new_count = int(match[4] or 1)
        target = start-1 if start else 0
        if target < position:
            raise ValueError('overlapping patch')
        output.extend(source[position:target]); position = target
        consumed = produced = 0
        i += 1
        while i < len(lines) and not lines[i].startswith('@@ '):
            prefix, body = lines[i][0], lines[i][1:]
            if prefix in (' ', '-'):
                if position >= len(source) or source[position] != body:
                    raise ValueError('official patch context mismatch')
                position += 1; consumed += 1
            if prefix in (' ', '+'):
                output.append(body); produced += 1
            if prefix not in (' ', '+', '-'):
                raise ValueError('invalid patch body')
            i += 1
        if (consumed, produced) != (old_count, new_count):
            raise ValueError('invalid hunk count')
    output.extend(source[position:])
    return ''.join(output).encode('utf-8')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--downloads', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--with-public-data', action='store_true')
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    manifest = json.loads((repository/'SOURCE_PROVENANCE.json').read_text(encoding='utf-8'))
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError('output must be a new directory')
    # Check every input before writing any reconstructed dependency.
    for name, digest in manifest['official_archives'].items():
        if sha((args.downloads/name).read_bytes()) != digest:
            raise ValueError('official archive mismatch: '+name)
    for name, digest in manifest['published_source_sha256'].items():
        if sha((repository/name).read_bytes()) != digest:
            raise ValueError('published source mismatch: '+name)
    output.mkdir(parents=True)
    for name in manifest['own_build_files']:
        dest = output/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repository/name, dest)
    for task, bundle in manifest['bundles'].items():
        with zipfile.ZipFile(args.downloads/(bundle+'.zip')) as archive:
            for name in ('__init__.py', 'data.py', 'model.py', 'predict.py', 'train.py', 'configs/'+task+'.json'):
                target = 'contest_baselines/'+task+'/'+name
                raw = archive.read('baselines/'+name)
                change = manifest['baseline_patches'].get(target)
                if change:
                    if sha(raw) != change['before_sha256']:
                        raise ValueError('baseline patch base mismatch: '+target)
                    raw = apply_patch(raw, (repository/change['patch']).read_bytes())
                    if sha(raw) != change['after_sha256']:
                        raise ValueError('baseline patch result mismatch: '+target)
                dest = output/target
                dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(raw)
            if args.with_public_data:
                data_root = output/'data'/('contest_'+task.lower())/bundle
                for name in ('checkpoint.npz', 'baseline-info.json', 'public/train.jsonl', 'public/validation.jsonl'):
                    dest = data_root/name
                    dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(archive.read(name))
    with tarfile.open(args.downloads/'contest-harness-sdk-1.0.4.tar.gz', 'r:gz') as archive:
        for relative in manifest['sdk_files']:
            name = 'contest-harness-sdk-1.0.4/'+relative
            member = archive.getmember(name)
            if not member.isfile():
                raise ValueError('SDK member is not a regular file: '+relative)
            dest = output/'vendor'/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive.extractfile(member).read())
    for name, expected in manifest['control_file_sha256'].items():
        raw = (output/name).read_bytes()
        patch = manifest['control_patches'].get(name)
        if patch:
            raw = apply_patch(raw, (repository/patch).read_bytes())
        if sha(raw) != expected:
            raise ValueError('research control mismatch: ' + name)
        target = output/manifest.get('control_prefix', 'research_tests/native_runtime/')/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    verified = []
    for name, digest in manifest['runtime_source_sha256'].items():
        if sha((output/name).read_bytes()) != digest:
            raise ValueError('reconstruction mismatch: '+name)
        verified.append(name)
    receipt = {'kind': 'exact-source-reconstruction', 'verified_files': len(verified),
               'all_source_bytes_match': True, 'training_runs': 0, 'docker_operations': 0,
               'platform_calls': 0, 'public_data_copied': args.with_public_data}
    (output/'reconstruction-verification.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(receipt))

if __name__ == '__main__':
    main()
