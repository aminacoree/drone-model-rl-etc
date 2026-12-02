from pathlib import Path
import json, hashlib, math
import numpy as np
import cv2, yaml
CLASSES = ['other_ground','trail','vegetation','obstacle','sky']
IGNORE=255
PALETTE=np.array([[111,98,74],[189,155,105],[58,115,48],[98,67,48],[137,188,219]],np.uint8)
def config(path='configs/default.yaml'):
    with open(path) as f: return yaml.safe_load(f)
def split_group(group):
    v=int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%100
    return 'train' if v<80 else 'val' if v<90 else 'test'
def write_json(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2))
def intrinsics(w,h,hfov):
    f=w/(2*np.tan(np.deg2rad(hfov)/2)); return [float(f),float(f),(w-1)/2,(h-1)/2]
def camera_rotation(pitch):
    # columns optical right, down, forward in local forward/right/up coordinates
    p=np.deg2rad(pitch)
    return np.array([[0,-np.sin(p),np.cos(p)],[1,0,0],[0,-np.cos(p),-np.sin(p)]],np.float32)
def yaw_rot(yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]],np.float32)
def rays(w,h,K):
    fx,fy,cx,cy=K; u,v=np.meshgrid(np.arange(w),np.arange(h))
    return np.stack([(u-cx)/fx,(v-cy)/fy,np.ones_like(u)],-1).astype(np.float32)
def crop_resize(rgb,depth,mask,w,h,K=None,crop=None):
    H,W=rgb.shape[:2]
    if depth is not None and depth.shape!=(H,W): raise ValueError('Depth must be registered before crop')
    if mask is not None and mask.shape!=(H,W): raise ValueError('Mask must align with RGB')
    if crop is None:
        cw=min(W,int(H*w/h)); ch=min(H,int(W*h/w)); x=(W-cw)//2;y=(H-ch)//2
    else: x,y,cw,ch=map(int,crop)
    if min(x,y)<0 or min(cw,ch)<=0 or x+cw>W or y+ch>H: raise ValueError('Invalid crop')
    def res(a,mode): return None if a is None else cv2.resize(a[y:y+ch,x:x+cw],(w,h),interpolation=mode)
    if K is not None:
        fx,fy,cx,cy=K; sx=w/cw; sy=h/ch
        K=[fx*sx,fy*sy,(cx-x+.5)*sx-.5,(cy-y+.5)*sy-.5]
    return res(rgb,cv2.INTER_AREA),res(depth,cv2.INTER_NEAREST),res(mask,cv2.INTER_NEAREST),K,[x,y,cw,ch]
def save_sample(root,uid,rgb,depth,mask,meta,max_depth=10):
    root=Path(root); dst=root/uid; dst.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(dst/'rgb.jpg'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,92]): raise IOError(dst)
    if depth is not None:
        good=np.isfinite(depth)&(depth>0)&(depth<=max_depth)
        d=np.where(good,np.clip(np.nan_to_num(depth,nan=0)*1000,1,65535),0).astype(np.uint16)
        assert cv2.imwrite(str(dst/'depth_mm.png'),d)
    else: (dst/'depth_mm.png').unlink(missing_ok=True)
    if mask is not None:
        assert set(np.unique(mask)).issubset({0,1,2,3,4,255})
        assert cv2.imwrite(str(dst/'mask.png'),mask.astype(np.uint8))
    else: (dst/'mask.png').unlink(missing_ok=True)
    meta=dict(meta,uid=uid,depth_units='mm; 0 invalid',depth_available=depth is not None,mask_available=mask is not None,width=rgb.shape[1],height=rgb.shape[0]); write_json(dst/'meta.json',meta)
    return meta
