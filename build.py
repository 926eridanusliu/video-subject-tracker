from pathlib import Path
import hashlib, json, shutil
root=Path(__file__).resolve().parent
out=root/'dist'
shutil.copytree(root/'static',out,dirs_exist_ok=True)
manifest=json.loads((root/'media-manifest.json').read_text())
for name,info in manifest.items():
    data=b''.join((root/'media_parts'/p).read_bytes() for p in info['parts'])
    if hashlib.sha256(data).hexdigest()!=info['sha256']:
        raise ValueError(f'Checksum mismatch: {name}')
    dest=out/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(data)
print('Built',len(list(p for p in out.rglob('*') if p.is_file())),'public files')
