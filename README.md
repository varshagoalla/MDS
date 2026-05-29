# CLIP Fine-tuning on Scientific Plots with MDS Constraints to prevent Catastrophic Forgetting

Fine-tuning `openai/clip-vit-base-patch32` on scientific figure-caption pairs from ArxivCap, with Minimum Degradation Set (MDS) constraints to prevent catastrophic forgetting on ImageNet.

---

## Dataset

**ArxivCap** ([MMInstruction/ArxivCap](https://huggingface.co/datasets/MMInstruction/ArxivCap)) contains 6.4 million scientific figures and 3.9 million captions sourced from arXiv papers.

| Split | Size |
|-------|------|
| Train | 20,000 |
| Val   | 5,000 |
| Test  | 5,000 |

25k pairs were sampled from the beginning of the dataset and randomly split into train/val/test.

---

## Phase 1: Baseline Fine-tuning and Catastrophic Forgetting Analysis

The model was fine-tuned on the ArxivCap train set for 5 epochs using **SogCLR loss** (stochastic optimization of global contrastive loss), which improves convergence over standard CLIP loss for small batch sizes.

After each epoch, zero-shot classification accuracy was evaluated on the full ImageNet-1k validation set (50k images) to measure degradation. The **top 100 most degraded classes** after epoch 1 were identified and used as protected classes in Phase 2.

<img width="1784" height="958" alt="image" src="https://github.com/user-attachments/assets/fb1ab299-5c8d-4ba5-bbc4-d98306573ee9" />
<img width="1826" height="552" alt="image" src="https://github.com/user-attachments/assets/e1d80afe-2a5a-4a1e-a86a-f60a18ff4204" />
---

## Phase 2: Fine-tuning with MDS Constraints

To mitigate catastrophic forgetting on the 100 identified classes, training incorporated MDS penalty constraints alongside the SogCLR contrastive objective.

### Constraint Setup

| Parameter | Value | Description |
|-----------|-------|-------------|
| `\|B\|` | 64 | Target task batch size (ArxivCap) |
| `\|B_c\|` | 100 | Number of protected classes |
| `\|B_k\|` | 3 | Constraint samples per class per batch |
| Constraint samples | 1,000 per class | ImageNet train images per protected class |

The constraint batch size is `|B_c| × |B_k| = 300` per iteration.

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Model | `openai/clip-vit-base-patch32` |
| Loss | SogCLR + MDS penalty |
| Optimizer | AdamW |
| Learning rate | 5e-6 |
| Weight decay | 0.1 |
| Temperature `τ` | 0.07 (SogCLR) |
| Constraint `τ` | 0.1 (MDS) |
| Penalty `β` | 200 |
| EMA `γ₂` | 0.8 |
| Epochs | 5 |

### Loss Formulation

The total loss at each iteration is:

```
L_total = L_SogCLR(B) + L_MDS(B_k)
```

where `L_MDS` penalizes any increase in per-class cross-entropy on the protected ImageNet classes relative to a running baseline, controlled by a dual variable `u` per class updated via EMA.

### Batch Construction

Protected class batches are constructed using a **stratified sampler** that guarantees all 100 classes appear in every constraint batch. With 313 iterations per epoch (matching ArxivCap train batches at batch size 64) and `|B_k| = 3`, each class contributes samples across 939 out of 1,000 available images per epoch.

<img width="1260" height="1106" alt="image" src="https://github.com/user-attachments/assets/52dba4d3-c5c8-404d-85d6-4bdab389a711" />
<img width="1200" height="722" alt="image" src="https://github.com/user-attachments/assets/5efb0e58-f599-4379-abde-421f28b53cf6" />
<img width="1386" height="420" alt="image" src="https://github.com/user-attachments/assets/0e9c8da4-0e33-4203-9c05-027b5cef741f" />
---





## References

**Model Developmental Safety / MDS Framework**
```bibtex
@article{li2024model,
  title={Model Developmental Safety: A Safety-Centric Method and Applications in Vision-Language Models},
  author={Li, Gang and Yu, Wendi and Yao, Yao and Tong, Wei and Liang, Yingbin and Lin, Qihang and Yang, Tianbao},
  journal={arXiv preprint arXiv:2410.03955},
  year={2024}
}
```

**SogCLR**
```bibtex
@inproceedings{yuan2022provable,
  title={Provable stochastic optimization for global contrastive learning: Small batch does not harm performance},
  author={Yuan, Zhuoning and Wu, Yuexin and Qiu, Zi-Hao and Du, Xianzhi and Zhang, Lijun and Zhou, Denny and Yang, Tianbao},
  booktitle={International Conference on Machine Learning},
  pages={25760--25782},
  year={2022},
  organization={PMLR}
}
```


