# When Gradient Rectification Meets Open-set Semi-supervised Learning

This repository provides an implementation of **Gradient Rectification for Open-set Semi-supervised Learning (OSSL)**, built on top of OpenMatch.

---

## Overview

In open-set semi-supervised learning, a portion of unlabeled samples does not belong to known classes. These “harmful” samples are typically discarded during training.

This work proposes a **gradient rectification strategy**:

* Instead of discarding harmful samples entirely
* Their gradients are **reused and rectified**
* Then combined with gradients from useful samples

This allows the model to better leverage information from rejected samples while reducing negative impact.

---

## Requirements

* Python ≥ 3.6
* PyTorch = 1.10
* torchvision = 0.11.1
* wandb = 0.15.8
* numpy
* tqdm
* scikit-learn

---

## Dataset Preparation

The following datasets are supported:

* CIFAR-10 *(auto-downloaded)*
* CIFAR-100 *(auto-downloaded)*
* TinyImageNet
* ImageNet-30

To prepare datasets:

```bash
mkdir data
ln -s path_to_each_dataset ./data/.
```

For ImageNet-30:

1. Follow CSI instructions
2. Unzip the provided file list:

```bash
unzip files.zip
```

All datasets should be located under:

```
./data/
```

---

## Environment Setup

Please follow the setup instructions from OpenMatch.

---

## Training

Use the provided scripts:

```bash
./scripts/
```

Each script corresponds to a specific dataset and experiment setting.

---

## Core Method: Gradient Rectification

### Key Idea

Traditional OSSL:

* Discards harmful samples → information loss

Our method:

* Computes gradients for both:

  * **Useful samples** → ( L_{\text{useful}} )
  * **Harmful samples** → ( L_{\text{harmful}} )
* Applies **gradient projection / filtering**
* Combines them in a controlled manner

---

### Implementation

```python
def multi_gradient_step(model, L_useful, L_harmful, optimizer, mode="selective", lambda_h=0.1):

    assert mode in ["proj", "orth", "selective"], f"Unsupported mode: {mode}"
    optimizer.zero_grad()

    # Gradient from useful samples
    L_useful.backward(retain_graph=True)
    grads_useful = [(p, p.grad.clone()) for p in model.parameters() if p.requires_grad and p.grad is not None]

    optimizer.zero_grad()

    # Gradient from harmful samples
    L_harmful.backward(retain_graph=True)
    grads_harmful = [(p, p.grad.clone()) for p in model.parameters() if p.requires_grad and p.grad is not None]

    for (p1, g1), (p2, g2) in zip(grads_useful, grads_harmful):
        assert p1 is p2

        dot = torch.sum(g1 * g2)
        norm_sq = torch.sum(g1 * g1).clamp(min=1e-2)
        proj = (dot / norm_sq) * g1

        if mode == "proj":
            # Project harmful gradient onto useful direction
            p1.grad = g1 + lambda_h * proj

        elif mode == "orth":
            # Remove conflicting component
            g2_orth = g2 - proj
            p1.grad = g1 + lambda_h * g2_orth

        elif mode == "selective":
            # Only correct when gradients conflict
            angle_cos = dot / (torch.norm(g1) * torch.norm(g2) + 1e-12)

            if angle_cos < 0:
                g2_orth = g2 - proj
                p1.grad = g1 + lambda_h * g2_orth
            else:
                p1.grad = g1 + lambda_h * g2

    optimizer.step()
```

---

### Modes Explained

| Mode        | Description                                        |
| ----------- | -------------------------------------------------- |
| `proj`      | Align harmful gradient to useful direction         |
| `orth`      | Remove conflicting component from harmful gradient |
| `selective` | Only correct when gradients conflict (angle > 90°) |

---

### Intuition

* **Useful gradient ( g_1 )** → main learning signal
* **Harmful gradient ( g_2 )** → noisy but informative
* We:

  * Project ( g_2 ) onto ( g_1 )
  * Remove conflicting directions
  * Or selectively filter them

This avoids:

* Completely discarding data
* Introducing harmful optimization directions

---

## Acknowledgements

This repository builds upon:

* FixMatch-pytorch
* OpenMatch

Their open-source contributions made this work possible.
