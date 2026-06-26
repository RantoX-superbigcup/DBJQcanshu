# DBJQcanshu

RAICOM weather classification submission parameters.

## Recommended Submission

Use this folder on the MoModel platform:

`project_submit_convnext_swin_lowweight_cv2_safe`

Confirmed platform score:

`F1 macro = 0.9289253182194963`

## Contents

- `main.py`: platform `predict(X)` entrypoint.
- `results/convnext_tiny_half_legacy.pth`: ConvNeXt Tiny main model weights.
- `results/swin_t_legacy.pth`: Swin-T auxiliary model weights.

This version uses a conservative low-weight ensemble:

- ConvNeXt Tiny weight: `0.85`
- Swin-T weight: `0.15`

The `.pth` files are tracked with Git LFS.
