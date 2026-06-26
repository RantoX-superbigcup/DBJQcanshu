from pathlib import Path

import cv2
import numpy as np
import torch


RESULTS_DIR = Path(__file__).resolve().parent / "results"
CONVNEXT_STATE_PATH = RESULTS_DIR / "convnext_tiny_half_legacy.pth"
SWIN_STATE_PATH = RESULTS_DIR / "swin_t_legacy.pth"

CLASS_NAMES = ["cloudy", "rainy", "snowy", "sunny"]
IMAGE_SIZE = 224
RESIZE_SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
CONVNEXT_WEIGHT = 0.85
SWIN_WEIGHT = 0.15
LOGIT_BIAS = torch.tensor([0.15, 0.05, 0.45, -0.10], dtype=torch.float32).view(1, -1)
SNOW_PRIORITY_MARGIN = 0.525

try:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
except Exception:
    pass

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL = None
_SWIN_MODEL = None


def _resize_short_side(image, short_size):
    height, width = image.shape[:2]
    if width < height:
        new_width = short_size
        new_height = int(round(height * short_size / width))
    else:
        new_height = short_size
        new_width = int(round(width * short_size / height))
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)


def _center_crop(image, size):
    height, width = image.shape[:2]
    top = max((height - size) // 2, 0)
    left = max((width - size) // 2, 0)
    return image[top:top + size, left:left + size]


def _to_tensor(image_rgb):
    image = _resize_short_side(image_rgb, RESIZE_SIZE)
    image = _center_crop(image, IMAGE_SIZE)
    if image.shape[0] != IMAGE_SIZE or image.shape[1] != IMAGE_SIZE:
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    image = image.astype(np.float32) / 255.0
    image = (image - MEAN) / STD
    image = np.transpose(image, (2, 0, 1))[np.newaxis, :, :, :]
    return torch.from_numpy(image).to(_DEVICE)


def _build_model():
    import torch.nn as nn
    from torchvision import models

    model = models.convnext_tiny(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(CLASS_NAMES))
    return model


def _build_swin_model():
    import torch.nn as nn
    from torchvision import models

    model = models.swin_t(weights=None)
    in_features = model.head.in_features
    model.head = nn.Linear(in_features, len(CLASS_NAMES))
    return model


def _load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    model = _build_model()
    with CONVNEXT_STATE_PATH.open("rb") as handle:
        payload = torch.load(handle, map_location="cpu")
    state_dict = {}
    for key, value in payload["model_state_dict"].items():
        if torch.is_tensor(value) and value.is_floating_point():
            state_dict[key] = value.float()
        else:
            state_dict[key] = value
    model.load_state_dict(state_dict)
    model.to(_DEVICE)
    model.eval()
    _MODEL = model
    return _MODEL


def _load_swin_model():
    global _SWIN_MODEL
    if _SWIN_MODEL is not None:
        return _SWIN_MODEL
    model = _build_swin_model()
    state_dict = _load_state_dict(SWIN_STATE_PATH)
    model.load_state_dict(state_dict)
    model.to(_DEVICE)
    model.eval()
    _SWIN_MODEL = model
    return _SWIN_MODEL


def _load_state_dict(path):
    with path.open("rb") as handle:
        payload = torch.load(handle, map_location="cpu")
    state_dict = {}
    for key, value in payload["model_state_dict"].items():
        if torch.is_tensor(value) and value.is_floating_point():
            state_dict[key] = value.float()
        else:
            state_dict[key] = value
    return state_dict


def predict(X):
    """
    模型预测。
    param:
        X: np.ndarray, cv2.imread 读取的 BGR 图片。
    return:
        one of "sunny", "cloudy", "rainy", "snowy".
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("predict(X) expects a numpy ndarray loaded by cv2.imread.")
    if X.ndim != 3 or X.shape[2] != 3:
        raise ValueError("predict(X) expects an image array shaped like (H, W, 3).")

    image_rgb = cv2.cvtColor(X, cv2.COLOR_BGR2RGB)
    tensor = _to_tensor(image_rgb)
    model = _load_model()
    swin_model = _load_swin_model()
    with torch.no_grad():
        logits = (
            CONVNEXT_WEIGHT * torch.log_softmax(model(tensor), dim=1)
            + SWIN_WEIGHT * torch.log_softmax(swin_model(tensor), dim=1)
        )
        logits = logits + LOGIT_BIAS.to(device=logits.device, dtype=logits.dtype)
        scores = logits[0]
        pred_idx = int(torch.argmax(scores).item())
        snow_idx = 2
        non_snow_scores = torch.cat([scores[:snow_idx], scores[snow_idx + 1:]])
        if scores[snow_idx] >= torch.max(non_snow_scores) - SNOW_PRIORITY_MARGIN:
            pred_idx = snow_idx
    return CLASS_NAMES[pred_idx]
