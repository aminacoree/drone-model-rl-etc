import copy
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from .synthetic import Scene
from .bev import fuse
from .core import yaw_rot
class TrailEnv(gym.Env):
    """Closed-loop velocity-response surrogate, not PX4 SITL. Positive yaw = right.
    3 actions (forward/lateral velocity, yaw rate); ideal terrain following height.
    Uses the same RGB-D projection as inference; ground truth only for reward/collision.
    """
    metadata={'render_modes':[]}
    def __init__(self,cfg,predictor=None,randomize=True,seed_offset=1000000,capture_rgb=False):
        self.captured_rgb = {} if capture_rgb else None
        self.cfg=copy.deepcopy(cfg);self.predictor=predictor;self.randomize=randomize;self.seed_offset=seed_offset;n=cfg['map']['size'];self.action_space=spaces.Box(-1,1,(3,),np.float32);self.observation_space=spaces.Dict({'map':spaces.Box(-1,1,(6,n,n),np.float32),'state':spaces.Box(-10,10,(12,),np.float32)})
    def reset(self,seed=None,options=None):
        super().reset(seed=seed);r=self.np_random;self.scene=Scene(int(r.integers(0,100000))+self.seed_offset);self.d=copy.deepcopy(self.cfg['drone'])
        if self.randomize:
            for k,lo,hi in [('max_speed_mps',.7,1.2),('max_accel_mps2',.65,1.2),('response_s',.7,1.5),('max_yaw_rate_rad_s',.7,1.2),('mass_kg',.75,1.25)]:self.d[k]*=r.uniform(lo,hi)
            self.d['size_m']=(np.asarray(self.d['size_m'])*r.uniform(.9,1.1)).tolist()
        self.pos=np.array([0.,self.scene.center(0)+r.uniform(-.3,.3),0.]);self.pos[2]=self.scene.ground(*self.pos[:2])+self.d['height_agl_m'];self.yaw=self.scene.heading(0)+r.uniform(-.15,.15);self.vel=np.zeros(2);self.omega=0.;self.prev=np.zeros(3);self.steps=0;self.gps_bias=r.normal(0,1.2,2);self.wind=r.normal(0,.08,2) if self.randomize else np.zeros(2);self.radius=np.linalg.norm(np.array(self.d['size_m'][:2])/2)+self.d['margin_m'];self.half=self.d['size_m'][2]/2+self.d['margin_m'];return self.obs(),{}
    def obs(self):
        c=self.cfg;rl=c['rl'];r=self.np_random;frames=[]
        for name,cam in c['cameras'].items():
            rgb,d,mask,K=self.scene.render(self.pos,self.yaw,cam,rl['width'],rl['height'],c['image']['max_depth_m'],int(r.integers(0,2**31)))
            if self.captured_rgb is not None:
                self.captured_rgb[name] = rgb
            if self.predictor is None:
                p=np.eye(5,dtype=np.float32)[mask]; e=rl['perception_error'];p=p*(1-e)+e/5
                # coherent patch dropout / false classes, and smooth boundaries
                import cv2
                p=cv2.GaussianBlur(p,(3,3),.6)
                if r.random()<e*2:
                    h,w=mask.shape;y=int(r.integers(0,h));x=int(r.integers(0,w));p[y:y+h//4,x:x+w//4]=.2
            else:p=self.predictor(rgb)
            if self.randomize:
                d=np.where(r.random(d.shape)<.025,0,d*(1+r.normal(0,.012,d.shape))).astype(np.float32)
            frames.append((d,p,K,cam))
        self.last_frames=frames  # raw depth for the independent safety gate (trailkit/safety.py)
        local_cfg=copy.deepcopy(c);local_cfg['drone']=self.d; m=fuse(frames,local_cfg)
        goal=np.array([28.,self.scene.center(28)])+self.gps_bias; bearing=np.arctan2(*(goal-self.pos[:2])[::-1])-self.yaw
        v=yaw_rot(self.yaw)[:2,:2].T@self.vel
        state=np.array([*v,self.omega,np.sin(bearing),np.cos(bearing),self.radius,self.half,self.d['max_speed_mps'],self.d['max_accel_mps2'],self.d['response_s'],self.d['max_yaw_rate_rad_s'],self.d['height_agl_m']],np.float32)
        return {'map':m,'state':state}
    def step(self,a):
        a=np.clip(np.asarray(a),-1,1);dt=self.d['dt_s'];target=yaw_rot(self.yaw)[:2,:2]@(a[:2]*self.d['max_speed_mps']); norm=np.linalg.norm(target);target*=min(1,self.d['max_speed_mps']/max(norm,1e-6));dv=(target-self.vel)*min(1,dt/self.d['response_s']);dv*=min(1,self.d['max_accel_mps2']*dt/max(np.linalg.norm(dv),1e-6));self.vel+=dv;self.omega+=(a[2]*self.d['max_yaw_rate_rad_s']-self.omega)*min(1,dt/self.d['response_s']);old=self.pos.copy();new=old.copy();new[:2]+=(self.vel+self.wind)*dt;new[2]=self.scene.ground(*new[:2])+self.d['height_agl_m'];self.yaw=(self.yaw+self.omega*dt+np.pi)%(2*np.pi)-np.pi
        collision=any(self.scene.collision(old+(new-old)*f,self.radius,self.half) for f in np.linspace(0,1,5));self.pos=new;self.steps+=1;error=float(self.pos[1]-self.scene.center(self.pos[0]));heading=self.yaw-self.scene.heading(self.pos[0]);progress=new[0]-old[0];success=bool(new[0]>=28 and abs(error)<self.scene.width/2 and not collision);lost=abs(error)>4 or new[0]<-3
        reward=4*progress-.25*error**2-.12*(1-np.cos(heading))-.05*np.square(a-self.prev).sum()-.03-15*collision-5*lost+10*success;self.prev=a.copy();return self.obs(),float(reward),bool(collision or lost or success),bool(self.steps>=self.cfg['rl']['episode_steps']),dict(collision=bool(collision),success=success,lateral_error=abs(error),progress=float(new[0]))

def baseline(obs,cfg):
    """Observable map-only heuristic; unknown space is not certified safe."""
    m=obs['map'];n=m.shape[1];g=cfg['map'];xs=g['x_min']+(np.arange(n)+.5)*(g['x_max']-g['x_min'])/n;ys=g['y_min']+(np.arange(n)+.5)*(g['y_max']-g['y_min'])/n;weight=m[0]*(m[4]>.5)*(xs[:,None]>.5)*(xs[:,None]<3.5)
    if weight.sum()<.5:return np.zeros(3,np.float32)
    x=(weight*xs[:,None]).sum()/weight.sum();y=(weight*ys[None,:]).sum()/weight.sum(); blocked=(m[1]>.5)&(xs[:,None]>0)&(xs[:,None]<1.5)&(np.abs(ys[None,:])<obs['state'][5]+obs['state'][6]); speed=.55 if not blocked.any() else 0
    return np.array([speed,np.clip(y*.5,-.6,.6),np.clip(np.arctan2(y,x),-1,1)],np.float32)
