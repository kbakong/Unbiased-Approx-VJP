# Unbiased Approximate Vector-Jacobian Products

This repo contains the research code for *Unbiased Approximate Vector-Jacobian Products for Efficient Backpropagation*, by Killian Bakong, Laurent Massoulié, Edouard Oyallon and Kevin Scaman (TMLR, 2026). [OpenReview](https://openreview.net/forum?id=M1fqYzvQTG)

- `uavjp/sketching/`: Contains the different methods used in the paper.
- `uavjp/models/`: Contains factory functions for the models.
- `uavjp/strategies/`: Contains the budget allocation strategies used in the paper.

## Usage

The following snippet gives an example of usage.
Pick a model, a method and a budget `r`, then choose how the budget is spread across blocks.
Finally chose "usual" training hyperparameters, such as the optimizer, learning rate, etc.

```python
import torch
from uavjp.models.vit import vit_b32_imagenet
from uavjp.strategies.adaptive_budget import best_r_bisection, set_all_r
from uavjp.strategies.budget_allocation import geometric_allocation

model = vit_b32_imagenet(method="indep_top_r", score_type="l1", r_value=0.5).to(device)  # uniform budget r = 0.5
allocate = geometric_allocation(12)                                         # 12 blocks
set_all_r(model, allocate(0.5))                                             # or: geometric budget, mean r = 0.5

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.3)
criterion = torch.nn.CrossEntropyLoss()
for epoch in range(num_epochs):
    if epoch % 10 == 0:                                                     # or: adaptive geometric budget
        r, _, _ = best_r_bisection(model, train_loader, criterion, device, num_samples=20,
                                   r_min=0.5, r_max=0.99, allocation_fn=allocate)
        set_all_r(model, allocate(r))
    for x, y in train_loader:
        optimizer.zero_grad()
        criterion(model(x.to(device)), y.to(device)).backward()             # approximate backward pass
        optimizer.step()
```

Methods: `ew_sparse_jac`, `partial_participation`, `uniform_indep` (masking); `indep_top_r`, `corr_top_r` with `score_type` in `l1`, `l2`, `var` or their `_squared` versions; `optimal_sketching_sec_mom`, `corr_optimal_sketching_sec_mom` (RCS); `optimal_diagonal_sketching_sec_mom`, `corr_optimal_diagonal_sketching_sec_mom` (DS).

The CIFAR-10 ViT is `SimpleVIT_FA(method=..., r_value=...)`.

The MLP and BagNet-17 use one class or factory per method, e.g. `CorrTopRMLP(r_list=[0.5] * 4, score_type="l1")` or `corr_top_r_linear_bagnet17(num_classes=10, r_list=[None, 0.5, 0.5, 0.5, 0.5, None], score_type="l1")`.

## Citation

```bibtex
@article{bakong2026unbiased,
  title   = {Unbiased Approximate Vector-Jacobian Products for Efficient Backpropagation},
  author  = {Bakong, Killian and Massouli{\'e}, Laurent and Oyallon, Edouard and Scaman, Kevin},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=M1fqYzvQTG}
}
```
