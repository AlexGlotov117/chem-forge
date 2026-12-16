"""Archive old generated runs losslessly; restore independent files on request."""
import argparse,hashlib,json,tarfile,shutil,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def checked(p):
    q=p.resolve()
    if not q.is_relative_to(ROOT/'data/output'):raise ValueError('Operation outside generated outputs')
    return q

def archive():
    dest=ROOT/'data/archive/20261216';dest.mkdir(parents=True,exist_ok=True)
    final=dest/'superseded_partial_runs.tar.gz';manifest=dest/'manifest.json'
    if final.exists():raise ValueError('Archive exists; refusing overwrite')
    selected=[ROOT/'data/output/20261125'/name for name in ['sle_gp_stages_054525_021623','sle_gp_stages_054615_485788','sle_local_path_gp_054456_754990']]
    # Explicitly reviewed generated partial runs: first two have identical
    # numerical artifacts in retained later runs (only plots/index coverage
    # differ); every file in the third is duplicated elsewhere. No raw input.
    if any(p.suffix.lower() not in {'.csv','.json','.png'} for d in selected for p in d.rglob('*') if p.is_file()):raise ValueError('Unexpected non-generated artifact in selected runs')
    selected=sorted(selected);paths=sorted(p for d in selected for p in d.rglob('*') if p.is_file())
    temporary=final.with_suffix('.gz.partial');seen={};rows=[];raw=0;duplicates=0
    with tarfile.open(temporary,'w:gz',compresslevel=1,dereference=False) as tf:
        for i,p in enumerate(paths):
            checked(p)
            if p.is_symlink():raise ValueError('Unexpected symbolic link: '+str(p))
            name=p.relative_to(ROOT).as_posix();h=sha(p);info=tf.gettarinfo(str(p),arcname=name);n=p.stat().st_size;raw+=n
            if h in seen:
                info.type=tarfile.LNKTYPE;info.linkname=seen[h];info.size=0;tf.addfile(info);duplicates+=n
            else:
                seen[h]=name
                with p.open('rb') as f:tf.addfile(info,f)
            rows.append(dict(path=name,sha256=h,bytes=n))
            if (i+1)%2000==0:print('ARCHIVED',i+1,'/',len(paths),flush=True)
    expected={a['path']:a['sha256'] for a in rows};verified={}
    with tarfile.open(temporary,'r|gz') as tf:
        for member in tf:
            if member.islnk():h=verified[member.linkname]
            else:
                hsh=hashlib.sha256();f=tf.extractfile(member)
                for b in iter(lambda:f.read(1024*1024),b''):hsh.update(b)
                h=hsh.hexdigest()
            if h!=expected[member.name]:raise ValueError('Archive verification mismatch: '+member.name)
            verified[member.name]=h
    if len(verified)!=len(rows):raise ValueError('Archive entry count differs')
    temporary.rename(final)
    manifest.write_text(json.dumps(dict(archive=str(final.relative_to(ROOT)),archive_sha256=sha(final),directories=[str(p.relative_to(ROOT)) for p in selected],files=rows,uncompressed_bytes=raw,exact_duplicate_bytes_eliminated_in_archive=duplicates,archive_bytes=final.stat().st_size,verified_all_contents=True),indent=2))
    # Recheck originals after verified archive exists, then remove only those runs.
    for row in rows:
        p=checked(ROOT/row['path'])
        if sha(p)!=row['sha256']:raise ValueError('Original changed; keep it: '+str(p))
    for p in selected:shutil.rmtree(checked(p))
    print('ARCHIVE COMPLETE',len(rows),'files;',raw,'bytes ->',final.stat().st_size,'bytes',flush=True)

def restore(prefix):
    dest=ROOT/'data/archive/20261216';manifest=json.loads((dest/'manifest.json').read_text());archive=ROOT/manifest['archive']
    wanted=[x for x in manifest['files'] if x['path']==prefix or x['path'].startswith(prefix.rstrip('/')+'/')]
    if not wanted:raise ValueError('No archived path matches prefix')
    with tarfile.open(archive,'r:gz') as tf:
        for row in wanted:
            p=checked(ROOT/row['path'])
            if p.exists():
                if sha(p)!=row['sha256']:raise ValueError('Refusing to overwrite modified file: '+str(p))
                continue
            p.parent.mkdir(parents=True,exist_ok=True)
            # extractfile follows archive hardlink records; writing creates an
            # independent file, avoiding shared writable inodes after restore.
            with tf.extractfile(row['path']) as src,p.open('wb') as dst:shutil.copyfileobj(src,dst)
            if sha(p)!=row['sha256']:raise ValueError('Restored checksum mismatch')
    print('RESTORED',len(wanted),'files',prefix)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--restore',help='Original data/output path prefix to restore');a=p.parse_args()
    restore(a.restore) if a.restore else archive()
