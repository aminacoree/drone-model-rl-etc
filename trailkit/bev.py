import numpy as np
import cv2
from .core import rays,camera_rotation

def fuse(frames,cfg):
    """frames: (depth_m, probabilities HWC, K, cam). Local gravity-level frame; no temporal fusion.
    Channels: trail probability, occupied-height-band evidence, normalized ground elevation,
    distance to observed obstacles, valid endpoint evidence, mean max probability.
    Unknown is not free. Ground inferred from semantics; separate safety required.
    """
    m=cfg['map']; n=m['size']; count=np.zeros(n*n,np.float32); gc=count.copy(); trail=count.copy(); elev=count.copy(); conf=count.copy(); occ=count.copy()
    half=cfg['drone']['size_m'][2]/2+cfg['drone']['margin_m']; maxd=cfg['image']['max_depth_m']
    for depth,p,K,cam in frames:
        h,w=depth.shape; q=(rays(w,h,K)*depth[...,None])@camera_rotation(cam['pitch_down_deg']).T+np.asarray(cam['offset_m']); x,y,z=q.transpose(2,0,1)
        valid=np.isfinite(depth)&(depth>0)&(depth<=maxd)&(x>=m['x_min'])&(x<m['x_max'])&(y>=m['y_min'])&(y<m['y_max'])
        ix=np.floor((x[valid]-m['x_min'])/(m['x_max']-m['x_min'])*n).astype(int); iy=np.floor((y[valid]-m['y_min'])/(m['y_max']-m['y_min'])*n).astype(int); idx=ix*n+iy
        pr=p[valid]; zz=z[valid]; np.add.at(count,idx,1);np.add.at(conf,idx,pr.max(1));
        # include vegetation as obstacle if within vertical band; ground evidence well below drone
        g=(zz < -half)&(pr[:,0]+pr[:,1]+pr[:,2]>.5)
        np.add.at(gc,idx[g],1);np.add.at(trail,idx[g],pr[g,1]);np.add.at(elev,idx[g],zz[g]);
        o=np.abs(zz)<=half; np.maximum.at(occ,idx[o],1.0) # any physical return in swept-height band
    tp=(trail/np.maximum(gc,1)).reshape(n,n); el=np.clip((elev/np.maximum(gc,1))/4,-1,1).reshape(n,n); occupied=occ.reshape(n,n)
    dist=cv2.distanceTransform((occupied==0).astype(np.uint8),cv2.DIST_L2,3) if occupied.any() else np.full((n,n),n,np.float32)
    clearance=np.clip(dist/n*4,0,1); seen=(count>0).reshape(n,n).astype(np.float32); confidence=(conf/np.maximum(count,1)).reshape(n,n)
    return np.stack([tp,occupied,el,clearance,seen,confidence]).astype(np.float32)
