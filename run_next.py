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

expected = {
    "qa_graphs.npy": "7031cf408e1a7c4852856ea74c15562dbcb4a4e1639dfa87d88502f8ee486a1b",
    "visual_clusters.npy": "a98c3c8aa270374577a370edca4a4f33ff11d5bba9b39723faaf7bc3709edd64",
}
for filename, digest in expected.items():
    if hashlib.sha256((Path("causal") / filename).read_bytes()).hexdigest() != digest:
        raise ValueError(filename)
seen = set()
for split, count in [("train",34132), ("val",3358), ("test",5553)]:
    with open(f"data/nextgqa/{split}.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ids = {r["video_id"] for r in rows}
    print(split, len(rows), len(ids), "shared video ids", len(ids & seen))
    if ids & seen or len(rows) != count:
        raise ValueError(split)
    seen.update(ids)
if Path("data/nextgqa/train_gpt4_sub.json").exists():
    raise ValueError("Remove optional augmentation from the run directory")
cfg = yaml.safe_load(Path("config/CRA/CRA_NextGQA.yml").read_text())
cfg["misc"]["cuda"] = "0"
cfg["dataset"].update(features_path="features", causal_feature_path="causal")
cfg["model"]["lan_weight_path"] = "roberta-base"
setup_seed(cfg["misc"]["seed"])
out = Path("output/next30")
out.mkdir(parents=True, exist_ok=False)
(out / "config.yml").write_text(yaml.safe_dump(cfg))
p = CRAPipeline(cfg)
for m in p.model.modules():
    if isinstance(m, RobertaModel):
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
print("Training", sum(x.numel() for x in p.model.parameters() if x.requires_grad))
for epoch in range(1, p.epochs + 1):
    scores, _ = p._train_epoch(epoch)
    best = scores["val_acc"] >= p.mnt_best
    if best:
        p.mnt_best = scores["val_acc"]
    path = out / f"e{epoch:02d}"
    path.with_suffix(".json").write_text(json.dumps(dict(epoch=epoch, best_val=bool(best), **scores), default=float, indent=2))
    torch.save(dict(epoch=epoch, state_dict=p.model.state_dict()), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path.with_suffix(".pt"))
    p._save_checkpoint(epoch, save_best=best)
    print("Saved", path, scores["val_acc"], scores["test_acc"], flush=True)

