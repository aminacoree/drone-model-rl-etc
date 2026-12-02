"""Opt-in downloads and importers. No automatic full dataset downloads."""
from pathlib import Path
import csv, json, re, shutil, zipfile, hashlib
import numpy as np, cv2, requests
from .core import crop_resize,save_sample,split_group,IGNORE
FREIBURG_SCRIPT='https://deepscene.cs.uni-freiburg.de/static/datasets/download_freiburg_forest_annotated.sh'
TARTAN_REPO='theairlabcmu/tartanair2'
SOURCES={'freiburg':'https://deepscene.cs.uni-freiburg.de/', 'tartan':'https://tartanair.org/', 'tomd':'https://researchdata.durham.ac.uk/collections/r2dn39x159k', 'forest_inspection':'https://doi.org/10.1038/s41597-026-06665-x', 'midair':'https://midair.ulg.ac.be/download.html', 'iparque':'https://zenodo.org/records/13757084', 'adoes':'https://zenodo.org/records/13757335', 'idsia':'https://people.idsia.ch/~giusti/forest/web/', 'spread':'https://zenodo.org/records/13955516'}
def download(url,dst,expected_bytes=None,md5=None):
    dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() and (expected_bytes is None or dst.stat().st_size==expected_bytes):
        if not md5 or digest(dst)==md5: return dst
    part=dst.with_suffix(dst.suffix+'.part'); n=part.stat().st_size if part.exists() else 0
    with requests.get(url,headers={'Range':f'bytes={n}-'} if n else {},stream=True,timeout=(30,120)) as r:
        r.raise_for_status(); append=n>0 and r.status_code==206
        if append and not r.headers.get('Content-Range','').startswith(f'bytes {n}-'): raise IOError('Unexpected Content-Range')
        remaining=int(r.headers.get('Content-Length',0)); free=shutil.disk_usage(dst.parent).free
        if remaining and free<remaining+1024**3: raise OSError('Insufficient space')
        with part.open('ab' if append else 'wb') as f:
            for b in r.iter_content(1024*1024): f.write(b)
    if expected_bytes and part.stat().st_size!=expected_bytes: raise IOError('Size mismatch')
    if md5 and digest(part)!=md5: raise IOError('MD5 mismatch')
    part.replace(dst);return dst
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'md5').hexdigest()
def extract_zip(archive,dest):
    dest=Path(dest).resolve();dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for x in z.infolist():
            if not (dest/x.filename).resolve().is_relative_to(dest):raise ValueError('Unsafe archive path')
        required=sum(x.file_size for x in z.infolist());
        if shutil.disk_usage(dest).free<required+1024**3: raise OSError('Insufficient extraction space')
        z.extractall(dest)
def zenodo_files(record):
    r=requests.get(f'https://zenodo.org/api/records/{record}',timeout=60);r.raise_for_status();return r.json()['files']
def zenodo_get(record,filename,dest):
    f=next(f for f in zenodo_files(record) if f['key']==filename);return download(f['links']['self'],Path(dest)/filename,f['size'],f['checksum'].removeprefix('md5:'))
def tartan_download(root,enabled=False,modalities=('image','depth','seg'),views=('lcam_front','lcam_bottom'),env='ForestEnv',difficulty='Data_easy'):
    from huggingface_hub import HfApi,hf_hub_download
    api=HfApi(); paths=[f'{env}/{difficulty}/{m}_{v}.zip' for m in modalities for v in views]; infos=api.get_paths_info(TARTAN_REPO,paths,repo_type='dataset'); sizes={i.path:i.size for i in infos};print({k:round(v/1e9,3) for k,v in sizes.items()},'GB total',sum(sizes.values())/1e9)
    if set(paths)!=set(sizes):raise ValueError('Some requested archives not found')
    if not enabled:return []
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(root).free<sum(sizes.values())*2.2:raise OSError('Reserve archive + extraction space, or select fewer streams')
    return [Path(hf_hub_download(TARTAN_REPO,p,repo_type='dataset',local_dir=root)) for p in paths]
def decode_depth(path,encoding,scale=None):
    a=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if a is None: raise IOError(path)
    if encoding=='tartan_f32':
        if a.ndim!=3 or a.shape[2]!=4 or a.dtype!=np.uint8:raise ValueError('Expected Tartan BGRA bytes')
        return np.ascontiguousarray(a).view('<f4').squeeze(-1)
    if encoding=='scaled_axial':
        if not scale or a.ndim!=2:raise ValueError('Supply documented metres per count and 2D depth')
        return a.astype(np.float32)*float(scale)
    raise ValueError('Unknown depth encoding; do not guess metric scale')
def decode_mask(path,mapping):
    a=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if a is None:raise IOError(path)
    if a.ndim==3:a=cv2.cvtColor(a[:,:,:3],cv2.COLOR_BGR2RGB)
    out=np.full(a.shape[:2],IGNORE,np.uint8)
    for k,v in mapping.items():
        if v not in [0,1,2,3,4,255]:raise ValueError('Invalid class')
        if a.ndim==3:
            rgb=tuple(map(int,str(k).split(',')));out[(a==rgb).all(2)]=v
        else:out[a==int(k)]=v
    if (out==IGNORE).all():raise ValueError(f'No recognized labels in {path}; inspect palette')
    return out
def palette(path):
    a=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if a.ndim==3:return np.unique(cv2.cvtColor(a[:,:,:3],cv2.COLOR_BGR2RGB).reshape(-1,3),axis=0,return_counts=True)
    return np.unique(a,return_counts=True)
def import_manifest(csv_path,root,cfg):
    """CSV rows with absolute or CSV-relative paths. Source calibration optional; no fake intrinsics."""
    csv_path=Path(csv_path); w,h=cfg['image']['width'],cfg['image']['height']; count=0
    def resolve(s):return (csv_path.parent/s).resolve()
    for row in csv.DictReader(csv_path.open()):
        rgb=cv2.imread(str(resolve(row['rgb']))); assert rgb is not None,row['rgb'];rgb=cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)
        d=decode_depth(resolve(row['depth']),row['depth_encoding'],float(row['depth_scale']) if row.get('depth_scale') else None) if row.get('depth') else None
        mask=decode_mask(resolve(row['mask']),json.loads(row['mapping_json'])) if row.get('mask') else None
        K=json.loads(row['K_json']) if row.get('K_json') else None;crop=json.loads(row['crop_json']) if row.get('crop_json') else None
        rgb,d,mask,K,crop=crop_resize(rgb,d,mask,w,h,K,crop)
        group=row['group'];source=row['source']; split=row.get('split') or split_group(source+'/'+group); assert split in ['train','val','test']
        uid=source+'/'+hashlib.sha256((group+'|'+row['rgb']).encode()).hexdigest()[:20]
        save_sample(root,uid,rgb,d,mask,dict(source=source,group=group,split=split,view=row.get('view','front'),K=K,crop=crop,depth_type='axial' if d is not None else None,original_rgb=row['rgb']),cfg['image']['max_depth_m']);count+=1
    return count
FIELDS=['source','group','split','view','rgb','depth','depth_encoding','depth_scale','mask','mapping_json','K_json','crop_json']
def write_manifest(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as f:
        wr=csv.DictWriter(f,fieldnames=FIELDS);wr.writeheader();wr.writerows(rows)
def tartan_manifest(raw,path,mapping=None,stride=10,max_per_view=1000):
    """Matches exact frame ID within same trajectory and view, never by list order.
    mapping: reviewed dictionary for this environment; none => RGB-D only.
    """
    raw=Path(raw).resolve();rows=[]
    for view in ['lcam_front','lcam_bottom']:
        count=0
        for folder in sorted(raw.rglob('image_'+view)):
            if not folder.is_dir():continue
            traj=folder.parent;depth=traj/('depth_'+view);seg=traj/('seg_'+view)
            def index(p):
                return {f.name.split('_')[0]:f for f in p.glob('*.png')} if p.exists() else {}
            ds=index(depth);ms=index(seg)
            for rgb in sorted(folder.glob('*.png'))[::stride]:
                i=rgb.name.split('_')[0]
                if i not in ds:continue
                group=str(traj.relative_to(raw));row=dict(source='tartan',group=group,view='front' if view.endswith('front') else 'bottom',rgb=str(rgb),depth=str(ds[i]),depth_encoding='tartan_f32')
                if mapping and i in ms:row.update(mask=str(ms[i]),mapping_json=json.dumps(mapping))
                rows.append(row);count+=1
                if count>=max_per_view:break
            if count>=max_per_view:break
    write_manifest(path,rows);return len(rows)
def freiburg_manifest(raw,path,mapping,depth_scale=None):
    """Annotated archive importer for rgb/gt_color (or gt) directories. Inspect paths and mapping first.
    RGB and masks must have the same frame key; official test remains held out.
    """
    raw=Path(raw).resolve();rows=[]
    def key(p):return re.sub(r'_(rgb|gt_color|gt|mask|depth|label|color)$','',p.stem,flags=re.I)
    for rgbdir in sorted(p for p in raw.rglob('*') if p.is_dir() and p.name.lower()=='rgb'):
        parent=rgbdir.parent; mdir=next((p for p in parent.iterdir() if p.is_dir() and p.name.lower() in ['gt_color','gt','labels','masks']),None)
        if mdir is None:continue
        ms={key(p):p for p in mdir.iterdir() if p.suffix.lower() in ['.png','.tif','.tiff']}; dd=next((p for p in parent.iterdir() if p.is_dir() and p.name.lower()=='depth'),None);ds={key(p):p for p in dd.iterdir() if p.suffix.lower() in ['.png','.tif','.tiff']} if dd else {}
        for rgb in sorted(rgbdir.iterdir()):
            if rgb.suffix.lower() not in ['.png','.jpg','.jpeg']:continue
            i=key(rgb)
            if i not in ms:continue
            group=str(parent.relative_to(raw)); official='test' if 'test' in parent.parts else 'train' if 'train' in parent.parts else ''
            row=dict(source='freiburg',group=group,split=official or split_group('freiburg/'+group),view='front',rgb=str(rgb),mask=str(ms[i]),mapping_json=json.dumps(mapping))
            if depth_scale and i in ds:row.update(depth=str(ds[i]),depth_encoding='scaled_axial',depth_scale=depth_scale)
            rows.append(row)
    write_manifest(path,rows);return len(rows)
