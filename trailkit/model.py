import json
from pathlib import Path
import numpy as np, cv2, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from .core import CLASSES
class Block(nn.Sequential):
    def __init__(self,a,b): super().__init__(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU())
class TrailNet(nn.Module):
    """Compact RGB U-Net; raw depth stays separate for geometric projection."""
    def __init__(self):
        super().__init__();
        self.e1=Block(3,24); 
        self.e2=Block(24,48); 
        self.e3=Block(48,96); 
        self.b=Block(96,128);
        self.d3=Block(224,96);
        self.d2=Block(144,48);
        self.d1=Block(72,24);
        self.out=nn.Conv2d(24,len(CLASSES),1);
        self.pool=nn.MaxPool2d(2)
    def forward(self,x):
        def up(a,b): return torch.cat([nn.functional.interpolate(a,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1)
        a=self.e1(x);b=self.e2(self.pool(a));c=self.e3(self.pool(b));d=self.b(self.pool(c));return self.out(self.d1(up(self.d2(up(self.d3(up(d,c)),b)),a)))
class Samples(Dataset):
    def __init__(self,root,split,augment=False,sources=None):
        self.rows=[]; self.augment=augment
        for p in sorted(Path(root).rglob('meta.json')):
            m=json.loads(p.read_text());
            if m['split']==split and m['mask_available'] and (sources is None or m['source'] in sources): self.rows.append((p.parent,m))
        if not self.rows: raise ValueError(f'No labelled samples for {split}, {sources}')
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        p,m=self.rows[i];x=cv2.cvtColor(cv2.imread(str(p/'rgb.jpg')),cv2.COLOR_BGR2RGB); y=cv2.imread(str(p/'mask.png'),0)
        if self.augment:
            if np.random.rand()<.5:x=x[:,::-1];y=y[:,::-1]
            x=np.clip(x.astype(np.float32)*np.random.uniform(.75,1.25)+np.random.uniform(-12,12),0,255)
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).float()/255,torch.from_numpy(np.ascontiguousarray(y)).long()
def loss_fn(logits,y):
    good=y!=255
    if not good.any(): return logits.sum()*0
    ce=nn.functional.cross_entropy(logits,y,ignore_index=255); p=logits.softmax(1)[:,1]*good; t=(y==1).float(); dice=(2*(p*t).sum()+1)/(p.sum()+t.sum()+1)
    return ce+.5*(1-dice)
@torch.no_grad()
def evaluate(net,loader,device):
    net.eval(); conf=torch.zeros((5,5),dtype=torch.int64)
    for x,y in loader:
        pred=net(x.to(device)).argmax(1).cpu(); v=y!=255; conf+=torch.bincount((5*y[v]+pred[v]),minlength=25).reshape(5,5)
    den=conf.sum(0)+conf.sum(1)-conf.diag(); iou=torch.where(den>0,conf.diag()/den,torch.nan)
    return dict(trail_iou=float(iou[1]),mean_iou=float(iou.nanmean()),per_class=iou.tolist(),confusion=conf.tolist())
def train(cfg,root,out,epochs=None,sources=None,init=None):
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed']); device='cuda' if torch.cuda.is_available() else 'cpu'; t=cfg['training']; net=TrailNet().to(device)
    if init: net.load_state_dict(torch.load(init,map_location=device,weights_only=True))
    loaders=[DataLoader(Samples(root,s, s=='train',sources),batch_size=t['batch_size'],shuffle=s=='train',num_workers=t['workers'],pin_memory=device=='cuda') for s in ['train','val']]; opt=torch.optim.AdamW(net.parameters(),lr=t['lr']); amp=device=='cuda'; bf=amp and torch.cuda.is_bf16_supported(); scaler=torch.amp.GradScaler('cuda',enabled=amp and not bf); best=-1; out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    for epoch in range(epochs or t['epochs']):
        net.train(); total=0
        for x,y in loaders[0]:
            x=x.to(device);y=y.to(device);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device,dtype=torch.bfloat16 if bf else torch.float16,enabled=amp): loss=loss_fn(net(x),y)
            scaler.scale(loss).backward();scaler.step(opt);scaler.update();total+=loss.item()
        metrics=evaluate(net,loaders[1],device);print(epoch+1,total/len(loaders[0]),metrics['trail_iou'],flush=True)
        score=metrics['trail_iou'];score=score if np.isfinite(score) else metrics['mean_iou']
        if score>best:best=score;torch.save(net.state_dict(),out)
    return net
class Predictor:
    def __init__(self,checkpoint,device='cpu',size=(640,384)):
        self.device=device;self.size=size; self.net=TrailNet().to(device);self.net.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True));self.net.eval().requires_grad_(False)
    @torch.inference_mode()
    def __call__(self,rgb):
        h,w=rgb.shape[:2]; x=cv2.resize(rgb,self.size);x=torch.from_numpy(x.transpose(2,0,1).copy()).float()[None].to(self.device)/255; p=self.net(x).softmax(1);p=nn.functional.interpolate(p,size=(h,w),mode='bilinear',align_corners=False);return p[0].permute(1,2,0).cpu().numpy()
