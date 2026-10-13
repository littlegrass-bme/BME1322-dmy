"""Local-only aggregate audit. No manual rows, labels, or pixels are returned."""
from pathlib import Path
import csv
import hashlib
import json
import secrets
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def frozen_hashes():
    names = subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines()
    result = {}
    for name in names:
        p = ROOT / name
        if p.is_file() and not name.startswith('assignment2/research_v2/') and not name.startswith('assignment2/tests/research_v2/'):
            result[name] = sha(p)
    # Older ignored runs are also protected; V2 never writes these files.
    runs = ROOT / 'assignment2/runs'
    if runs.exists():
        for p in sorted(runs.rglob('*')):
            if p.is_file() and 'v2' not in p.relative_to(runs).parts:
                result[p.relative_to(ROOT).as_posix()] = sha(p)
    return result

def capture():
    manual = ROOT / 'assignment2/manual'
    csv_path = manual / 'labels.csv'
    count = 0
    class_counts = [0] * 10
    sample_hashes = []
    if csv_path.exists():
        with csv_path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            expected = {'sample_id', 'image_path', 'label', 'created_utc'}
            if reader.fieldnames is None or set(reader.fieldnames) != expected:
                raise ValueError('manual labels CSV schema is not the expected local schema')
            for row in reader:
                count += 1
                sample_hashes.append(row['sample_id'])
                try:
                    label = int(row['label'])
                except (TypeError, ValueError) as exc:
                    raise ValueError('manual labels CSV contains an invalid local label') from exc
                if label < 0 or label > 9:
                    raise ValueError('manual labels CSV contains an out-of-range local label')
                class_counts[label] += 1
    images = sorted((manual / 'images').glob('*.png'))
    image_digest = hashlib.sha256()
    for image_path in images:
        image_digest.update(image_path.name.encode('utf-8'))
        image_digest.update(bytes.fromhex(sha(image_path)))
    hashes_digest = hashlib.sha256(('\n'.join(sorted(sample_hashes))+'\n').encode('ascii')).hexdigest()
    return {'utc': datetime.now(timezone.utc).isoformat(),
            'branch': subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
            'head': subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'status': subprocess.check_output(['git','status','--porcelain=v1','--untracked-files=all'],cwd=ROOT,text=True),
            'hashes': frozen_hashes(),
            'manual': {'count':count,'class_counts':class_counts,
                       'csv_sha256':sha(csv_path) if csv_path.exists() else None,
                       'sample_hash_set_sha256':hashes_digest,
                       'image_files':len(images),
                       'image_file_set_sha256':image_digest.hexdigest(),
                       'has_role_manifest':(manual/'roles_v2.json').exists(),
                       'provenance':'User reports no active retraining; training history missing. CSV fields cannot establish fit history.'}}

if __name__ == '__main__':
    audit_root=ROOT/'assignment2/runs/v2'
    audit_root.mkdir(parents=True,exist_ok=True)
    while True:
        run_dir=audit_root/('audit-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+secrets.token_hex(4))
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            continue
    destination=run_dir/'audit.json'
    record = capture()
    with destination.open('x',encoding='utf-8',newline='') as stream:
        stream.write(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in record.items() if k != 'hashes'},ensure_ascii=False))
    print('frozen files:',len(record['hashes']))
