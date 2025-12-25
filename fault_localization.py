import os
import sys
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms as T
import matplotlib.pyplot as plt
import cv2


def ensure_dir(p: str | Path):
    Path(p).mkdir(parents=True, exist_ok=True)


def load_image_rgb(path: str | Path) -> Image.Image:
    try:
        img = Image.open(path).convert("RGB")
        return img
    except Exception:
        return Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))


def default_transform(img_size: int):
    return T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )


def overlay_heatmap_on_image(
    img: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    heatmap_uint8 = np.uint8(255 * heatmap)
    hm = cv2.applyColorMap(heatmap_uint8, colormap)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    out = cv2.addWeighted(hm, alpha, img, 1 - alpha, 0)
    return out


def save_heatmap_figure(
    rgb_np: np.ndarray,
    heatmap: np.ndarray,
    out_path: str | Path,
    figsize: Tuple[int, int] = (6, 6),
    alpha: float = 0.45,
):
    overlay = overlay_heatmap_on_image(rgb_np, heatmap, alpha=alpha)
    plt.figure(figsize=figsize)
    plt.imshow(overlay)
    plt.axis("off")
    ensure_dir(Path(out_path).parent)
    plt.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()


def gradcam_last_block(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int = 1,
) -> np.ndarray:
    acts = []
    grads = []

    def fwd_hook(_m, _i, o):
        acts.append(o.detach())

    def bwd_hook(_m, g):
        grads.append(g)

    block = model.blocks[-1]
    h1 = block.register_forward_hook(fwd_hook)
    h2 = block.register_backward_hook(bwd_hook)

    model.zero_grad()
    logits = model(input_tensor)
    loss = logits[0, target_class]
    loss.backward()

    h1.remove()
    h2.remove()

    a = acts[0]
    g = grads[0]

    g = g.mean(dim=1, keepdim=True)
    cam = (a * g).sum(dim=1).squeeze(0)
    cam = cam.detach().cpu().numpy()
    cam = np.maximum(cam, 0)
    cam /= cam.max() + 1e-12
    return cam


def vit_last_attn_map(model: nn.Module, input_tensor: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        logits = model(input_tensor)

    attn = None
    if hasattr(model, "blocks") and len(model.blocks) > 0:
        blk = model.blocks[-1]
        if hasattr(blk, "attn") and hasattr(blk.attn, "weights"):
            w = blk.attn.weights
            if isinstance(w, torch.Tensor):
                attn = w.detach().cpu().numpy()

    if attn is None:
        if hasattr(model, "_last_attn"):
            attn = model._last_attn.detach().cpu().numpy()
        else:
            return np.zeros((1, 1))

    attn_mean = attn.mean(axis=1)
    return attn_mean


def resize_cam_to_image(cam: np.ndarray, img_size: int) -> np.ndarray:
    cam = cv2.resize(cam, (img_size, img_size))
    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam /= cam.max()
    return cam


def generate_gradcam(
    model: nn.Module,
    img_path: str | Path,
    img_size: int = 224,
    device_str: str = "cuda",
    target_class: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if (device_str != "cpu" and torch.cuda.is_available()) else "cpu")

    img = load_image_rgb(img_path)
    tfm = default_transform(img_size)
    tens = tfm(img).unsqueeze(0).to(device)

    cam = gradcam_last_block(model, tens, target_class=target_class)
    cam = resize_cam_to_image(cam, img_size)

    rgb_np = np.array(img.resize((img_size, img_size)))
    return cam, rgb_np


def generate_attnmap(
    model: nn.Module,
    img_path: str | Path,
    img_size: int = 224,
    device_str: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if (device_str != "cpu" and torch.cuda.is_available()) else "cpu")

    img = load_image_rgb(img_path)
    tfm = default_transform(img_size)
    tens = tfm(img).unsqueeze(0).to(device)

    attn = vit_last_attn_map(model, tens)
    a = attn[0, 1:]
    hw = int(a.size ** 0.5)
    a = a.reshape(hw, hw)
    a = resize_cam_to_image(a, img_size)

    rgb_np = np.array(img.resize((img_size, img_size)))
    return a, rgb_np


def save_combined_gradcam(
    model: nn.Module,
    img_path: str | Path,
    out_path: str | Path,
    img_size: int = 224,
    device_str: str = "cuda",
    alpha: float = 0.45,
):
    cam, rgb_np = generate_gradcam(
        model=model,
        img_path=img_path,
        img_size=img_size,
        device_str=device_str,
        target_class=1,
    )
    overlay = overlay_heatmap_on_image(rgb_np, cam, alpha=alpha)
    ensure_dir(Path(out_path).parent)
    plt.figure(figsize=(6, 6))
    plt.imshow(overlay)
    plt.axis("off")
    plt.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()


def save_combined_attnmap(
    model: nn.Module,
    img_path: str | Path,
    out_path: str | Path,
    img_size: int = 224,
    device_str: str = "cuda",
    alpha: float = 0.45,
):
    attn, rgb_np = generate_attnmap(
        model=model,
        img_path=img_path,
        img_size=img_size,
        device_str=device_str,
    )
    overlay = overlay_heatmap_on_image(rgb_np, attn, alpha=alpha)
    ensure_dir(Path(out_path).parent)
    plt.figure(figsize=(6, 6))
    plt.imshow(overlay)
    plt.axis("off")
    plt.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()


def process_batch_gradcam(
    model: nn.Module,
    paths: List[str | Path],
    out_dir: str | Path,
    img_size: int = 224,
    device_str: str = "cuda",
    alpha: float = 0.45,
):
    for p in paths:
        p = str(p)
        name = Path(p).stem
        op = Path(out_dir) / f"{name}_gradcam.png"
        save_combined_gradcam(
            model=model,
            img_path=p,
            out_path=op,
            img_size=img_size,
            device_str=device_str,
            alpha=alpha,
        )


def process_batch_attnmap(
    model: nn.Module,
    paths: List[str | Path],
    out_dir: str | Path,
    img_size: int = 224,
    device_str: str = "cuda",
    alpha: float = 0.45,
):
    for p in paths:
        p = str(p)
        name = Path(p).stem
        op = Path(out_dir) / f"{name}_attn.png"
        save_combined_attnmap(
            model=model,
            img_path=p,
            out_path=op,
            img_size=img_size,
            device_str=device_str,
            alpha=alpha,
        )


def run_heatmap_on_folder(
    model: nn.Module,
    folder: str | Path,
    out_dir: str | Path,
    mode: str = "gradcam",
    img_size: int = 224,
    device_str: str = "cuda",
    alpha: float = 0.45,
):
    folder = Path(folder)
    paths = sorted(
        [
            p
            for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        ]
    )
    if mode == "gradcam":
        process_batch_gradcam(model, paths, out_dir, img_size=img_size, device_str=device_str, alpha=alpha)
    else:
        process_batch_attnmap(model, paths, out_dir, img_size=img_size, device_str=device_str, alpha=alpha)


def parse_args():
    import argparse

    ap = argparse.ArgumentParser("ViT heatmap generator")
    ap.add_argument("--folder", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mode", default="gradcam", choices=["gradcam", "attn"])
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--alpha", type=float, default=0.45)
    return ap.parse_args()


def main():
    args = parse_args()
    print("This script requires you to pass a model manually via Python API.")
    print("Use: from vit_heatmaps import run_heatmap_on_folder")
    print("Then provide the loaded model and call the function.")


if __name__ == "__main__":
    main()
