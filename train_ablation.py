#!/usr/bin/env python3
"""Ablation training: --variant p2 | p2-fe | p2-fe-fqa"""
import sys, time, argparse
from pathlib import Path
import torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules import Conv, C2f, SPPF, Concat, Detect
from models.feature_enhancer import FeatureEnhancer
from models.fqa_loss import inject_fqa_loss
torch.serialization.add_safe_globals([DetectionModel])

def build_model(variant="p2-fe", nc=2):
    w, d = 0.25, 0.33
    c2fd = lambda n: max(1, round(n*d))
    ch = lambda c: max(16, round(c*w)//4*4)
    L = nn.ModuleList()
    L.extend([Conv(3,ch(64),3,2), Conv(ch(64),ch(128),3,2),
              C2f(ch(128),ch(128),c2fd(3),True), Conv(ch(128),ch(256),3,2),
              C2f(ch(256),ch(256),c2fd(6),True), Conv(ch(256),ch(512),3,2),
              C2f(ch(512),ch(512),c2fd(6),True), Conv(ch(512),ch(1024),3,2),
              C2f(ch(1024),ch(1024),c2fd(3),True), SPPF(ch(1024),ch(1024),5)])
    L.extend([nn.Upsample(None,2,"nearest"),Concat(1),C2f(ch(1024)+ch(512),ch(512),c2fd(3)),
              nn.Upsample(None,2,"nearest"),Concat(1),C2f(ch(512)+ch(256),ch(256),c2fd(3))])
    L.extend([nn.Upsample(None,2,"nearest"),Concat(1),C2f(ch(256)+ch(128),ch(128),c2fd(3))])
    if variant in ("p2-fe","p2-fe-fqa","p2-fe-saer"):
        L.append(FeatureEnhancer(ch(128),hidden_ratio=2))
    else:
        L.append(nn.Identity())
    L.extend([Conv(ch(128),ch(128),3,2),Concat(1),C2f(ch(128)+ch(256),ch(256),c2fd(3)),
              Conv(ch(256),ch(256),3,2),Concat(1),C2f(ch(256)+ch(512),ch(512),c2fd(3)),
              Conv(ch(512),ch(512),3,2),Concat(1),C2f(ch(512)+ch(1024),ch(1024),c2fd(3))])
    det = Detect(nc=nc,ch=(ch(128),ch(256),ch(512),ch(1024)))
    det.stride=torch.tensor([4,8,16,32]); L.append(det)
    fv=[-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,[-1,6],-1,-1,[-1,4],-1,-1,[-1,2],-1,-1,-1,[-1,15],-1,-1,[-1,12],-1,-1,[-1,9],-1,[19,22,25,28]]
    for i,f in enumerate(fv): L[i].f=f; L[i].i=i
    print(f"[Model] {variant}: {sum(p.numel() for p in L.parameters())/1e6:.3f}M params")
    return L

def train(args):
    layers=build_model(variant=args.variant,nc=2)
    model=YOLO("yolov8n.pt")
    model.model.model=layers; model.model.nc=2; model.model.yaml={"nc":2}
    model.model.names={0:"helmet",1:"head"}
    model.model.stride=torch.tensor([4,8,16,32])
    model.model.save=[2,4,6,9,12,15,19,22,25,28]
    ckpt=torch.load("yolov8n.pt",map_location="cpu",weights_only=False)
    if "model" in ckpt:
        pret=ckpt["model"].state_dict(); ours=model.model.state_dict()
        for k,v in pret.items():
            if k in ours and v.shape==ours[k].shape: ours[k]=v
        model.model.load_state_dict(ours,strict=False)
    if args.variant=="p2-fe-fqa":
        from models.fqa_loss import inject_fqa_loss
        inject_fqa_loss(model,fqa_lambda=args.fqa_lambda)
    if args.variant=="p2-fe-saer":
        from models.saer_loss import inject_saer_loss
        inject_saer_loss(model,saer_lambda=1.0)
    ename=f"{args.variant}_{time.strftime('%Y%m%d-%H%M%S')}"
    print(f"[Train] {ename}")
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    DetectionTrainer.get_model=lambda self,cfg=None,weights=None,verbose=True:model.model
    model.train(data=args.data,epochs=args.epochs,batch=args.batch,imgsz=640,
        device=args.device,project=str(Path("results")),name=ename,
        exist_ok=False,pretrained=False,optimizer="AdamW",lr0=0.001,lrf=0.01,
        weight_decay=0.0005,warmup_epochs=3,cos_lr=True,seed=42,
        mosaic=1.0,mixup=0.1,copy_paste=0.3,scale=0.5,translate=0.1,fliplr=0.5,
        amp=(args.device!="cpu"),workers=4,val=True,save=True,save_period=50,patience=100)
    metrics=model.val()
    m50,m5095=float(metrics.box.map50),float(metrics.box.map)
    print(f"\n[Results] {ename}: mAP50={m50:.4f} mAP50-95={m5095:.4f}")
    return m50,m5095

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--variant",default="p2-fe",choices=["p2","p2-fe","p2-fe-fqa","p2-fe-saer"])
    p.add_argument("--data",default="data/helmet.yaml")
    p.add_argument("--epochs",type=int,default=300)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--device",default="0")
    p.add_argument("--fqa-lambda",type=float,default=0.1)
    args=p.parse_args()
    train(args)
