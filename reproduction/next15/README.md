# CRA on NExT-GQA | 15-epoch reproduction

[Training notebook](CRA_NExTGQA_VastAI_15E.ipynb) ? [Training loop](source/train.py) ? [Metrics](metrics.csv) ? [E11 weights](checkpoints/e11_peak_test_gqa.pt) ? [Drive mirror](https://drive.google.com/file/d/1C1AL7j6szbOxaPBox3hlSqh6mFy4_AHi/view)

The notebook embeds the exact source archive recovered from the run. Use this directory for the 15-epoch experiment. The repository root contains the earlier implementation derived from [CRA-GQA](https://github.com/WissingChen/CRA-GQA).

## Train on Vast.ai

1. Use a CUDA PyTorch image with matching torchvision and Python 3.11+. Put the original data.zip in /workspace. It must contain data/nextgqa (including train_gpt4_sub.json and causal_feature) and data/nextqa/video_feature/CLIPL. Data is excluded from Git.
2. Open the notebook and Run All. It provisions the inputs, checks hashes and launches train.py from /workspace/CRA15. Start with a clean directory for a new run.
3. The runner writes epoch weights, metrics and predictions to /workspace/CRA15/output/next15. A local latest.pt resumes interrupted training. The published e11_peak_test_gqa.pt contains epoch and state_dict only.

Seed 2024, batch size 64, Adam LR 1e-5, one warmup epoch. The best validation QA checkpoint is epoch 15 (60.959% VAL QA). Its TEST Acc&GQA is 16.712% with merge, 16.622% post-hoc and 15.163% pre-hoc. The highest observed TEST merge score was 16.856% at epoch 11. The Drive file named best.pt is this E11 peak-TEST checkpoint, verified by SHA-256 and internal epoch. It is provided for historical analysis only. Its TEST score is selection-biased. The E15 validation-selected weights are not included.

## Verify the checkpoint

From this directory with Git LFS installed, run

```bash
git lfs pull --include="reproduction/next15/checkpoints/e11_peak_test_gqa.pt"
(cd checkpoints && sha256sum -c SHA256SUMS)
```

Original embedded source ZIP SHA-256: 65b113e73e6117ced7fd0fefcd56c8dfceb12e505f19605b7655af2b79c72ea3
