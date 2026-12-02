import nbformat as nb
from pathlib import Path
P=Path('notebooks'); init='''from pathlib import Path
import os, sys
ROOT = Path.cwd() if (Path.cwd()/"trailkit").exists() else Path.cwd().parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from trailkit.core import config
cfg=config(); DATA=Path(os.getenv('TRAIL_DATA','data')).resolve(); RAW=DATA/'raw'; READY=DATA/'prepared'; CKPT=DATA/'checkpoints'
for p in [RAW, READY, CKPT]: p.mkdir(parents=True,exist_ok=True)
'''
def book(name,title,items):
    cells=[nb.v4.new_markdown_cell('# '+title),nb.v4.new_code_cell(init)]
    for kind,s in items: cells.append(nb.v4.new_markdown_cell(s) if kind=='m' else nb.v4.new_code_cell(s))
    n=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (ipykernel)','language':'python','name':'python3'}}); nb.write(n,P/(name+'.ipynb'))
book('00_setup_storage','Setup and disk planning',[('c','''import torch, shutil
print('torch:',torch.__version__,'CUDA:',torch.cuda.is_available())
if torch.cuda.is_available(): print(torch.cuda.get_device_name(0),torch.cuda.get_device_properties(0).total_memory/2**30,'GiB')
print('Free GiB:',shutil.disk_usage(DATA).free/2**30)
print(cfg)
'''),('m','Raw upper planning reference (uncompressed): 3 RGB bytes + 2 depth bytes + 1 label byte per pixel per camera. Compressed artifacts vary substantially. Never store float probability maps for every training frame unless required.'),('c','''w,h=cfg['image']['width'],cfg['image']['height']
for pairs in [1000,5000,20000,50000]:
    print(pairs,'pairs:',round(pairs*2*w*h*6/1e9,2),'GB raw pixel payload')
print('Full ForestEnv easy six requested archives ~67.7 GB compressed; budget 150+ GB with extraction, more with additional datasets.')
''')])
book('01_acquire','Obtain datasets — explicit opt-in',[('m','Review provider licenses before downloading. Freiburg is non-commercial. TartanAir official terms CC BY 4.0. No huge automatic downloads. The official Freiburg script is saved for inspection, not executed automatically.'),('c','''from trailkit.acquire import *
for k,v in SOURCES.items(): print(k,v)
FETCH_FREIBURG=False
if FETCH_FREIBURG:
    p=download(FREIBURG_SCRIPT, RAW/'freiburg'/'official_download.sh')
    print(p.read_text())
'''),('m','After inspecting the official script, execute it manually in `data/raw/freiburg` or obtain and extract its annotated archive there. Keep original train/test splits. Optional TartanAir: download just the four RGB/depth files first; segmentation archives are useful only after label review. Full archives span many trajectories; frame subsampling below does not reduce download size.'),('c','''FETCH_TARTAN=False
if FETCH_TARTAN:
    archives=tartan_download(RAW/'tartan_archives',enabled=True,modalities=('image','depth','seg'))
    for a in archives: extract_zip(a,RAW/'tartan')
# To query live archive sizes without downloading: tartan_download(RAW/'tartan_archives',enabled=False)
'''),('m','For iParque/Adões/SPREAD, inspect Zenodo file metadata, select one archive. For TOMD, Mid-Air, Forest Inspection and IDSIA use their official selection/download pages above. Extract only chosen streams; use notebook 02 manifest import for already registered frames. ROS bags require extraction and camera registration; they are not automatically unpacked in this kit.'),('c','''RECORD=13757084; FETCH_ZENODO=False
if FETCH_ZENODO:
    files=zenodo_files(RECORD)
    for f in files:print(f['key'],round(f['size']/1e9,3),'GB')
    # zenodo_get(RECORD, 'iParque_1.bag', RAW/'iparque')
''')])
book('02_prepare_real','Real RGB-D preparation, label mapping and QA',[('m','All real inputs must be registered to RGB before import. Never infer depth scale from TIFF bit depth. Unknown labels = 255; bare soil is not automatically trail. Preserve sequence groups across splits. If official Freiburg train is one group, use synthetic validation or manually identify disjoint real validation runs; do not randomly split nearby frames.'),('c','''from trailkit.acquire import *
import matplotlib.pyplot as plt
# Inspect native label files before filling source-specific mapping.
for p in list((RAW/'freiburg').rglob('*gt*.png'))[:2]: print(p,palette(p))
'''),('c','''# Freiburg: set mapping explicitly after inspecting original label legend/palette.
# Example syntax ONLY: {'R,G,B': 1, 'R2,G2,B2': 2}; actual colors not guessed.
FREIBURG_MAPPING={}; FREIBURG_DEPTH_METRES_PER_COUNT=None
if FREIBURG_MAPPING:
    p=DATA/'freiburg.csv'; n=freiburg_manifest(RAW/'freiburg',p,FREIBURG_MAPPING,FREIBURG_DEPTH_METRES_PER_COUNT)
    assert n, 'Check archive layout / exact frame names; use custom manifest if necessary'
    print('Imported:',import_manifest(p,READY,cfg))
'''),('c','''# TartanAir: source label-map IDs must be reviewed for this environment.
# With no mapping, RGB-D artifacts are imported without fabricated trail masks.
TARTAN_MAPPING=None
if (RAW/'tartan').exists():
    p=DATA/'tartan.csv'; n=tartan_manifest(RAW/'tartan',p,TARTAN_MAPPING,stride=10,max_per_view=1500)
    print('Matched:',n); print('Imported:',import_manifest(p,READY,cfg))
'''),('m','For other datasets, supply CSV rows using examples/import_template.csv. Paths relative to the CSV are accepted. Provide mapping_json for any mask, depth_encoding=scaled_axial and depth_scale in metres/count for registered metric depth. If source gives disparity or range rather than axial depth, convert using documented calibration first. A depth-less image can still supervise segmentation.'),('c','''for p in sorted((DATA/'manifests').glob('*.csv')): print(p,import_manifest(p,READY,cfg))
from trailkit.core import PALETTE
rows=list(READY.rglob('meta.json'));print('Samples:',len(rows))
if rows:
    p=rows[0].parent; rgb=cv2.cvtColor(cv2.imread(str(p/'rgb.jpg')),cv2.COLOR_BGR2RGB)
    fig,axs=plt.subplots(1,3,figsize=(12,4));axs[0].imshow(rgb)
    if (p/'depth_mm.png').exists(): axs[1].imshow(cv2.imread(str(p/'depth_mm.png'),-1)/1000,vmin=0,vmax=10)
    if (p/'mask.png').exists():
        m=cv2.imread(str(p/'mask.png'),0);axs[2].imshow(m,vmin=0,vmax=5)
    plt.show()
''')])
book('03_generate_synthetic','Generate paired synthetic forest RGB-D and segmentation',[('m','Analytic 3D sloped plane + winding trail + boxes representing trunks, branches, foliage and rocks. Both cameras share the exact same pose and world; no photorealism. Start with a few scenes. This is a geometry and pipeline baseline, not representative real-world visual training alone.'),('c','''from trailkit.synthetic import generate
# Smoke preset; increase to 100 scenes x 50 pairs for initial full dataset.
SCENES=12; PAIRS_PER_SCENE=8
generate(cfg,READY,scenes=SCENES,pairs=PAIRS_PER_SCENE)
'''),('c','''from collections import Counter
import json, cv2, matplotlib.pyplot as plt
rows=[json.loads(p.read_text()) for p in READY.rglob('meta.json')];print(Counter((r['source'],r['split'],r['view']) for r in rows))
pair=next(r['pair'] for r in rows if r['source']=='synthetic');fig,axs=plt.subplots(2,3,figsize=(13,7))
for i,view in enumerate(['front','bottom']):
    p=READY/(pair+'_'+view);axs[i,0].imshow(cv2.cvtColor(cv2.imread(str(p/'rgb.jpg')),cv2.COLOR_BGR2RGB));axs[i,1].imshow(cv2.imread(str(p/'depth_mm.png'),-1)/1000,vmin=0,vmax=10);axs[i,2].imshow(cv2.imread(str(p/'mask.png'),0),vmin=0,vmax=4)
    axs[i,0].set_ylabel(view)
plt.show()
''')])
book('04_train_segmentation','Train soft multiclass RGB segmentation',[('m','Compact U-Net implemented locally, avoiding mandatory pretrained downloads. RGB-only network preserves reuse across depth sensors; metric depth stays separate. Train synthetic first, then optionally fine-tune on real trail masks. Softmax is not calibrated confidence. Evaluation by source and view is essential.'),('c','''from trailkit.model import *
EPOCHS=cfg['training']['epochs']
net=train(cfg,READY,CKPT/'segmentation.pt',epochs=EPOCHS)
'''),('c','''device='cuda' if torch.cuda.is_available() else 'cpu'; net=TrailNet().to(device);net.load_state_dict(torch.load(CKPT/'segmentation.pt',map_location=device,weights_only=True))
for source in sorted({json.loads(p.read_text())['source'] for p in READY.rglob('meta.json')}):
    try: ds=Samples(READY,'test',sources=[source]);print(source,evaluate(net,DataLoader(ds,batch_size=4),device))
    except ValueError as e: print(e)
'''),('m','Optional real-only fine-tune requires a real validation group: `train(cfg, READY, CKPT/"segmentation_real.pt", epochs=10, sources=["freiburg"], init=CKPT/"segmentation.pt")`. Keep original checkpoint and compare held-out metrics.'),('c','''predict=Predictor(CKPT/'segmentation.pt',device,(cfg['image']['width'],cfg['image']['height']))
import matplotlib.pyplot as plt
p=next(READY.rglob('rgb.jpg'));rgb=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB);prob=predict(rgb)
fig,ax=plt.subplots(1,2,figsize=(10,4));ax[0].imshow(rgb);ax[1].imshow(prob[:,:,1],vmin=0,vmax=1);plt.show()
''')])
book('05_geometry','Project both cameras into a local metric map',[('c','''import json, cv2, numpy as np, matplotlib.pyplot as plt
from trailkit.bev import fuse
from trailkit.model import Predictor
USE_MODEL=(CKPT/'segmentation.pt').exists(); predict=Predictor(CKPT/'segmentation.pt',size=(cfg['image']['width'],cfg['image']['height'])) if USE_MODEL else None
m=next(json.loads(p.read_text()) for p in READY.rglob('meta.json') if json.loads(p.read_text())['source']=='synthetic');frames=[]
for view in ['front','bottom']:
    p=READY/(m['pair']+'_'+view);meta=json.loads((p/'meta.json').read_text());rgb=cv2.cvtColor(cv2.imread(str(p/'rgb.jpg')),cv2.COLOR_BGR2RGB);d=cv2.imread(str(p/'depth_mm.png'),-1).astype(np.float32)/1000; mask=cv2.imread(str(p/'mask.png'),0); prob=predict(rgb) if predict else np.eye(5,dtype=np.float32)[mask];frames.append((d,prob,meta['K'],meta['camera']))
bev=fuse(frames,cfg);print(bev.shape)
fig,axs=plt.subplots(2,3,figsize=(12,8))
for a,ch,name in zip(axs.ravel(),bev,['trail','occupancy','elevation','clearance','observed','confidence']):a.imshow(ch,origin='lower');a.set_title(name)
plt.show();np.save(DATA/'example_bev.npy',bev)
'''),('m','BEV rows are forward metres, columns are right metres. Invalid depth is not free. Only instantaneous endpoints are fused, no ray clearing or SLAM; this is not an independent collision safety system. Real cameras need measured intrinsics/extrinsics and timestamp/attitude alignment.')])
book('06_train_rl','Train parameter-conditioned PPO using corrupted synthetic perception',[('c','''from trailkit.env import TrailEnv
from stable_baselines3.common.env_checker import check_env
from trailkit.rl import train_policy,compare
check_env(TrailEnv(cfg),warn=True)
'''),('c','''# Start with 4096 for pipeline smoke; switch to cfg['rl']['steps'] for experiment.
STEPS=4096
model=train_policy(cfg,CKPT/'policy',steps=STEPS)
'''),('c','''import json
scores=compare(cfg,model,episodes=5);(DATA/'rl_comparison.json').write_text(json.dumps(scores,indent=2))
for name in ['baseline','PPO']:
    x=[r for r in scores if r['method']==name];print(name,'success',sum(r['success'] for r in x)/len(x),'collision',sum(r['collision'] for r in x)/len(x),'mean lateral error',sum(r['mean_error_m'] for r in x)/len(x))
'''),('m','Full training may be CPU-rendering bound. Dynamics surrogate models velocity and yaw response, acceleration limits, wind, size and ideal height following; mass is recorded but does not independently affect velocity dynamics. No route junctions or PX4 firmware integration yet.')])
book('07_frozen_perception_adapt','Fine-tune policy with frozen segmentation and modified drone',[('c','''import copy, hashlib, torch
from trailkit.model import Predictor
from trailkit.rl import train_policy,compare
from stable_baselines3 import PPO
p=CKPT/'segmentation.pt';before=hashlib.sha256(p.read_bytes()).hexdigest(); predict=Predictor(p,'cuda' if torch.cuda.is_available() else 'cpu',(cfg['image']['width'],cfg['image']['height']))
modified=copy.deepcopy(cfg)
modified['drone'].update(size_m=[.75,.75,.22],response_s=.45,max_accel_mps2=1.2)
print(modified['drone'])
'''),('c','''# Evaluate original policy under new dynamics first. Fine-tune only if necessary.
old=PPO.load(CKPT/'policy.zip',device='cpu');print(compare(modified,old,episodes=2,predictor=predict))
ADAPT_STEPS=4096
adapted=train_policy(modified,CKPT/'policy_adapted',steps=ADAPT_STEPS,checkpoint=CKPT/'policy.zip',predictor=predict)
assert hashlib.sha256(p.read_bytes()).hexdigest()==before
print(compare(modified,adapted,episodes=2,predictor=predict))
'''),('m','Fine-tuning uses the frozen network outputs rather than ground-truth masks. Higher segmentation input resolution can make this expensive. Increase training steps and evaluate on independent scenes before drawing conclusions; never perform exploratory RL on the physical aircraft.')])
book('08_export','Export independent inference artifacts and check parity',[('c','''import torch, numpy as np, onnxruntime as ort
from trailkit.model import TrailNet
net=TrailNet().eval();net.load_state_dict(torch.load(CKPT/'segmentation.pt',map_location='cpu',weights_only=True))
class Soft(torch.nn.Module):
    def __init__(self,m): super().__init__();self.m=m
    def forward(self,x):return self.m(x).softmax(1)
m=Soft(net);x=torch.rand(1,3,cfg['image']['height'],cfg['image']['width']);path=CKPT/'segmentation.onnx'
torch.onnx.export(m,x,str(path),input_names=['rgb'],output_names=['probabilities'],opset_version=17,dynamo=False)
s=ort.InferenceSession(str(path),providers=['CPUExecutionProvider']);np.testing.assert_allclose(s.run(None,{'rgb':x.numpy()})[0],m(x).detach().numpy(),atol=1e-4,rtol=1e-3)
'''),('c','''from stable_baselines3 import PPO
p=CKPT/'policy_adapted.zip' if (CKPT/'policy_adapted.zip').exists() else CKPT/'policy.zip';policy=PPO.load(p,device='cpu').policy.eval()
class Actor(torch.nn.Module):
    def __init__(self,p):super().__init__();self.p=p
    def forward(self,bev,state):
        f=self.p.extract_features({'map':bev,'state':state});latent=self.p.mlp_extractor.forward_actor(f);return self.p.action_net(latent).clamp(-1,1)
a=Actor(policy);n=cfg['map']['size']; bev=torch.rand(1,6,n,n);state=torch.zeros(1,12);path=CKPT/'policy.onnx';torch.onnx.export(a,(bev,state),str(path),input_names=['bev','state'],output_names=['action'],opset_version=17,dynamo=False)
s=ort.InferenceSession(str(path),providers=['CPUExecutionProvider']);np.testing.assert_allclose(s.run(None,{'bev':bev.numpy(),'state':state.numpy()})[0],a(bev,state).detach().numpy(),atol=1e-4,rtol=1e-3)
print('ONNX parity passed')
'''),('m','Exported policy produces normalized velocity/yaw commands only. No PX4 publisher included. Convert to TensorRT on the Jetson using its installed JetPack/TensorRT version and benchmark latency. Flight testing requires an independent 3D safety layer, conservative speed bounds, EKF/localization, verified frames, watchdog/failsafe, SITL/HITL and controlled testing.')])
