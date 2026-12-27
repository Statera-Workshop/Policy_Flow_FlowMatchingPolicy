# Policy_Flow_FlowMatchingPolicy

**Phase 2 item `FlowMatchingPolicy` - S-verification (works + converges on simple data) on LeRobot PushT**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| FlowMatchingPolicy | M08 control.action_policy | imitation | from_scratch | pass | 0.875 mean over 12 seeds (range 0.870 - 0.886) |

## Method

Rectified-flow velocity matching on 16-step action chunks conditioned on the last two observations (MLP 4 x 512), 10-step Euler sampling; held-out chunk MSE vs the mean train chunk.

Paper: Lipman et al., Flow Matching (arXiv:2210.02747); flow-matching policies e.g. Black et al., pi0 (arXiv:2410.24164)

## Results (LeRobot PushT (low-dimensional observations), 90 / 10 episode split)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| pol_flow | 777 | pass | chunk_skill_vs_mean | 0.872 | 0.135 -> 0.056 | 0.07 | mse_mean_baseline=0.169, mse_10step=0.022, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_flow_s778 | 778 | pass | chunk_skill_vs_mean | 0.874 | 0.134 -> 0.054 | 0.07 | mse_mean_baseline=0.169, mse_10step=0.021, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_flow_s779 | 779 | pass | chunk_skill_vs_mean | 0.874 | 0.135 -> 0.054 | 0.07 | mse_mean_baseline=0.169, mse_10step=0.021, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_flow_s780 | 780 | pass | chunk_skill_vs_mean | 0.874 | 0.135 -> 0.056 | 0.07 | mse_mean_baseline=0.169, mse_10step=0.021, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_flow_s781 | 781 | pass | chunk_skill_vs_mean | 0.874 | 0.135 -> 0.055 | 0.07 | mse_mean_baseline=0.169, mse_10step=0.021, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_flow_s782 | 782 | pass | chunk_skill_vs_mean | 0.886 | 0.135 -> 0.054 | 0.07 | mse_mean_baseline=0.169, mse_10step=0.019, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_flow_s783 | 783 | pass | chunk_skill_vs_mean | 0.878 | 0.134 -> 0.055 | 0.07 | mse_mean_baseline=0.169, mse_10step=0.021, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_flow_s784 | 784 | pass | chunk_skill_vs_mean | 0.880 | 0.135 -> 0.056 | 0.07 | mse_mean_baseline=0.169, mse_10step=0.020, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_flow_s785 | 785 | pass | chunk_skill_vs_mean | 0.875 | 0.135 -> 0.056 | 0.07 | mse_mean_baseline=0.169, mse_10step=0.021, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_flow_s786 | 786 | pass | chunk_skill_vs_mean | 0.870 | 0.134 -> 0.055 | 0.07 | mse_mean_baseline=0.169, mse_10step=0.022, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_flow_s787 | 787 | pass | chunk_skill_vs_mean | 0.879 | 0.134 -> 0.056 | 0.07 | mse_mean_baseline=0.169, mse_10step=0.020, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_flow_s788 | 788 | pass | chunk_skill_vs_mean | 0.870 | 0.134 -> 0.055 | 0.07 | mse_mean_baseline=0.169, mse_10step=0.022, steps=200000, peak_vram_gb=0.050, params=667424 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| pol_flow_model.pth | pol_flow | `8b9fe23c1fd86f95ec46e11664ca20696edc0c600805152375f1e73093b92128` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python policy_pusht.py --model flow --name pol_flow --minutes 60
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. The FL36 generator comes from the OD repository cloned above; the other data are named in the Results heading.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
