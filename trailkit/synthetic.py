"""Simple analytic 3D renderer. Axial depth in metres; no photorealism claim."""
import numpy as np
from .core import intrinsics,camera_rotation,yaw_rot,rays,PALETTE,save_sample,split_group
class Scene:
    def __init__(self,seed):
        r=np.random.default_rng(seed); self.seed=seed
        self.a=r.uniform(.6,2.2); self.k=r.uniform(.14,.32); self.phase=r.uniform(-1,1); self.width=r.uniform(1.4,3.2)
        self.slope=r.uniform(-.11,.11,2); self.boxes=[]
        self.tint=r.uniform(.65,1.25,3); self.colors=PALETTE.astype(float)*r.uniform(.7,1.3,(5,3))
        for _ in range(65):
            x=r.uniform(-5,38); y=float(self.center(x)+r.choice([-1,1])*r.uniform(self.width/2+.3,7)); z=self.ground(x,y)
            rad=r.uniform(.10,.30); ht=r.uniform(2.5,6)
            self.boxes.append((np.array([x-rad,y-rad,z]),np.array([x+rad,y+rad,z+ht]),3))
            # branches extending toward trail, and foliage clumps
            if r.random()<.55:
                dy=r.uniform(.45,1.5); zz=z+r.uniform(1.2,3.8)
                self.boxes.append((np.array([x-.12,y-dy,zz]),np.array([x+.12,y+dy,zz+.16]),3))
            self.boxes.append((np.array([x-.6,y-.6,z+ht-.6]),np.array([x+.6,y+.6,z+ht+.8]),2))
        if r.random()<.65:
            x=r.uniform(7,23); y=self.center(x)+r.uniform(-.7,.7); z=self.ground(x,y)
            self.boxes.append((np.array([x-.3,y-.35,z]),np.array([x+.3,y+.35,z+r.uniform(.6,2.4)]),3))
        self.boxes=[(l.astype(np.float32),h.astype(np.float32),c) for l,h,c in self.boxes]
    def center(self,x): return self.a*np.sin(self.k*x+self.phase)
    def ground(self,x,y): return self.slope[0]*x+self.slope[1]*y
    def heading(self,x): return np.arctan(self.a*self.k*np.cos(self.k*x+self.phase))
    def render(self,pos,yaw,cam,w,h,max_depth=10,noise_seed=None):
        K=intrinsics(w,h,cam['hfov_deg']); R=yaw_rot(yaw); C=camera_rotation(cam['pitch_down_deg']); origin=np.asarray(pos)+R@np.asarray(cam['offset_m']); D=rays(w,h,K)@C.T@R.T
        den=D[...,2]-self.slope[0]*D[...,0]-self.slope[1]*D[...,1]
        with np.errstate(divide='ignore',invalid='ignore'):
            t=(self.ground(*origin[:2])-origin[2])/den
        t=np.where((t>0)&np.isfinite(t)&(t<=max_depth),t,np.inf).astype(np.float32)
        q=origin+D*np.where(np.isfinite(t),t,0)[...,None]; off=np.abs(q[...,1]-self.center(q[...,0])); mask=np.where(np.isfinite(t),np.where(off<self.width/2,1,np.where(np.sin(q[...,0]*1.9+q[...,1]*2.3)>.1,2,0)),4).astype(np.uint8)
        inv=1/np.where(np.abs(D)>1e-7,D,np.where(D>=0,1e-7,-1e-7))
        for lo,hi,cl in self.boxes:
            if np.linalg.norm(np.maximum(np.maximum(lo-origin,origin-hi),0))>max_depth*1.8: continue
            a=(lo-origin)*inv;b=(hi-origin)*inv; enter=np.minimum(a,b).max(-1); leave=np.maximum(a,b).min(-1)
            hit=(leave>=np.maximum(enter,0))&(leave>0); z=np.where(enter>0,enter,leave); update=hit&(z<t)&(z<=max_depth)
            t[update]=z[update];mask[update]=cl
        valid=np.isfinite(t); depth=np.where(valid,t,0).astype(np.float32); q=origin+D*depth[...,None]
        r=np.random.default_rng(noise_seed); texture=(.86+.13*np.sin(q[...,0]*7+q[...,1]*8)+.09*np.sin(q[...,1]*29+q[...,2]*12)+r.normal(0,.05,(h,w)))
        rgb=np.clip(self.colors[mask]*texture[...,None]*self.tint,0,255).astype(np.uint8)
        return rgb,depth,mask,K
    def collision(self,pos,radius,half_height):
        if pos[2]-half_height<=self.ground(*pos[:2]): return True
        for lo,hi,c in self.boxes:
            if lo[2]<=pos[2]+half_height and hi[2]>=pos[2]-half_height:
                d=np.maximum(np.maximum(lo[:2]-pos[:2],pos[:2]-hi[:2]),0)
                if np.linalg.norm(d)<=radius: return True
        return False

def generate(cfg,root,scenes=None,pairs=None):
    from tqdm.auto import tqdm
    s=cfg['synthetic']; w,h=cfg['image']['width'],cfg['image']['height']; n=scenes or s['scenes']; m=pairs or s['pairs_per_scene']
    for i in tqdm(range(n),desc='scenes'):
        seed=cfg['seed']+i; scene=Scene(seed); r=np.random.default_rng(seed+100000); group=f'synthetic_{seed:06d}'
        for j in range(m):
            x=r.uniform(0,25);y=scene.center(x)+r.uniform(-1.1,1.1);pos=[x,y,scene.ground(x,y)+cfg['drone']['height_agl_m']*r.uniform(.8,1.2)];yaw=scene.heading(x)+r.uniform(-.5,.5)
            for view,cam in cfg['cameras'].items():
                rgb,d,mask,K=scene.render(pos,yaw,cam,w,h,cfg['image']['max_depth_m'],seed*10000+j)
                uid=f'{group}/{j:05d}_{view}'; save_sample(root,uid,rgb,d,mask,dict(source='synthetic',group=group,split=split_group(group),view=view,pair=f'{group}/{j:05d}',K=K,camera=cam,position=pos,yaw_rad=float(yaw),depth_type='axial'),cfg['image']['max_depth_m'])
