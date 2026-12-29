"""CRA on NExT-GQA, upstream optimizer, loss and train/eval steps."""
from pathlib import Path
import hashlib
import os
import json
import csv
import torch
import yaml
from transformers import RobertaModel
from utils.misc import setup_seed
from pipeline import CRAPipeline


import random, numpy as np, time, gzip
from torch_geometric.data.data import Data,DataEdgeAttr,DataTensorAttr
from torch_geometric.data.storage import GlobalStorage
torch.serialization.add_safe_globals([Data,DataEdgeAttr,DataTensorAttr,GlobalStorage])
for name in ["qa_graphs.npy","visual_clusters.npy"]:
    obj=torch.load(Path("causal")/name,map_location="cpu",weights_only=True)["k_center"]
    print(name,obj.shape if torch.is_tensor(obj) else obj.x.shape)
    del obj
seen = set()
for split, count in [("train",34132), ("val",3358), ("test",5553)]:
    with open(f"data/nextgqa/{split}.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ids = {r["video_id"] for r in rows}
    print(split, len(rows), len(ids), "shared video ids", len(ids & seen))
    if ids & seen or len(rows) != count:
        raise ValueError(split)
    seen.update(ids)
cfg = yaml.safe_load(Path("config/CRA/CRA_NextGQA.yml").read_text())
cfg["misc"]["cuda"] = "0"
cfg["dataset"].update(features_path="features", causal_feature_path="causal")
cfg["model"]["lan_weight_path"] = "roberta-base"
setup_seed(cfg["misc"]["seed"])
out = Path("output/next15")
out.mkdir(parents=True, exist_ok=True)
(out / "config.yml").write_text(yaml.safe_dump(cfg))
p = CRAPipeline(cfg)
for m in p.model.modules():
    if isinstance(m, RobertaModel):
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
print("Training", sum(x.numel() for x in p.model.parameters() if x.requires_grad))

assert p.epochs==15
ds=p.train_dataloader.dataset
assert ds.agu and len(ds.qsn_agu)==2896
print("GPU",torch.cuda.get_device_name(),"steps/epoch",len(p.train_dataloader),"augmentation",len(ds.qsn_agu))
latest=out/"latest.pt"
start=1
if latest.exists():
    ck=torch.load(latest,map_location="cpu",weights_only=True)
    p.model.load_state_dict(ck["model"])
    p.optimizer.load_state_dict(ck["optimizer"])
    p.lr_scheduler.load_state_dict(ck["scheduler"])
    p.mnt_best=ck["best"]
    start=ck["epoch"]+1
    torch.set_rng_state(ck["cpu"])
    torch.cuda.set_rng_state(ck["cuda"])
    random.setstate(ck["rng"])
    np.random.set_state(tuple([ck["np"][0],np.array(ck["np"][1],dtype=np.uint32)]+list(ck["np"][2:])))
    del ck
def save(obj,path):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)
def convert(x):
    return x.tolist() if hasattr(x,"tolist") else float(x)
for epoch in range(start,16):
    begin=time.monotonic()
    print("Epoch",epoch,"/15")
    scores,results=p._train_epoch(epoch)
    for split,res,n in zip(["val","test"],results,[3358,5553]):
        print(split,len(res["result"]),res.keys())
        with gzip.open(out/f"{split}_{epoch:02}.json.gz","wt") as fp:
            json.dump(res,fp,default=convert)
    best=scores["val_acc"]>=p.mnt_best
    if best:p.mnt_best=float(scores["val_acc"])
    save(dict(epoch=epoch,state_dict=p.model.state_dict()),out/f"e{epoch:02}.pt")
    ns=np.random.get_state()
    save(dict(epoch=epoch,model=p.model.state_dict(),optimizer=p.optimizer.state_dict(),scheduler=p.lr_scheduler.state_dict(),best=float(p.mnt_best),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),rng=random.getstate(),np=(ns[0],ns[1].tolist(),*ns[2:])),latest)
    seconds=time.monotonic()-begin
    (out/f"e{epoch:02}.json").write_text(json.dumps(dict(epoch=epoch,best_val=bool(best),seconds=seconds,**scores),default=convert,indent=2))
    print("Saved",epoch,"VAL QA",scores["val_acc"],"TEST QA",scores["test_acc"],"ETA min",round(seconds*(15-epoch)/60))
