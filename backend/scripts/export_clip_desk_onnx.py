#!/usr/bin/env python3
"""
One-off exporter: converts a CLIP image tower + visual_projection + L2
normalization to pure ONNX (`models/desk-context/*.onnx`), and freezes the
classroom desk_work vs off_task text prompt embeddings into `eval/configs/*.json`.

Supports `--backbone clip_l14` (default, 0.9155 MacF1 / 0.9244 Acc) and
`--backbone clip_b32` (smaller/faster, 0.896 MacF1 / 0.907 Acc).

After running this once, serving in `backend/app` needs ZERO torch/transformers.
Run inside an env with torch + transformers + onnx:
    python scripts/export_clip_desk_onnx.py --backbone clip_l14
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

BACKBONE_SPECS = {
    "clip_l14": (
        "openai/clip-vit-large-patch14",
        os.path.join(BACKEND_DIR, "models", "desk-context", "clip_vit_l14_visual.onnx"),
        os.path.join(BACKEND_DIR, "eval", "configs", "clip_l14_desk_prompts.json"),
    ),
    "clip_b32": (
        "openai/clip-vit-base-patch32",
        os.path.join(BACKEND_DIR, "models", "desk-context", "clip_vit_b32_visual.onnx"),
        os.path.join(BACKEND_DIR, "eval", "configs", "clip_desk_prompts.json"),
    ),
    "siglip_b16": (
        "google/siglip-base-patch16-224",
        os.path.join(BACKEND_DIR, "models", "desk-context", "siglip_b16_visual.onnx"),
        os.path.join(BACKEND_DIR, "eval", "configs", "siglip_b16_desk_prompts.json"),
    ),
    "siglip_b16_384": (
        "google/siglip-base-patch16-384",
        os.path.join(BACKEND_DIR, "models", "desk-context", "siglip_b16_384_visual.onnx"),
        os.path.join(BACKEND_DIR, "eval", "configs", "siglip_b16_384_desk_prompts.json"),
    ),
    "siglip_so400m_384": (
        "google/siglip-so400m-patch14-384",
        os.path.join(BACKEND_DIR, "models", "desk-context", "siglip_so400m_384_visual.onnx"),
        os.path.join(BACKEND_DIR, "eval", "configs", "siglip_so400m_384_desk_prompts.json"),
    ),
}

DESK_PROMPTS = [
    "a student typing on an open laptop or writing in a notebook at a desk",
    "a student reading a textbook or working on a laptop in class",
]
OFF_PROMPTS = [
    "a student holding or looking at a smartphone in class",
    "a student distracted, holding a drink cup, or turning away in class",
]
DESK_PROMPTS_4 = DESK_PROMPTS + [
    "a student focused on their laptop screen with hands on the keyboard",
    "a student taking notes or reading study materials on a classroom desk",
]
OFF_PROMPTS_4 = OFF_PROMPTS + [
    "a student holding a phone behind or in front of a laptop",
    "a student checking a mobile phone in class instead of working",
]


class _ClipVisualWrapper(nn.Module):
    def __init__(self, clip_model, is_siglip: bool = False):
        super().__init__()
        self.vision_model = clip_model.vision_model
        self.visual_projection = None if is_siglip else clip_model.visual_projection

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.vision_model(pixel_values=pixel_values)
        emb = out.pooler_output
        if self.visual_projection is not None:
            emb = self.visual_projection(emb)
        return emb / emb.norm(dim=-1, keepdim=True)


def main() -> int:
    from transformers import AutoModel, AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=tuple(BACKBONE_SPECS.keys()), default="clip_l14")
    parser.add_argument("--score-mode", choices=("max", "top2_mean", "mean", "lse"), default=None)
    parser.add_argument("--fp16", action="store_true", help="Export vision weights & inputs in float16 (CUDA Tensor Cores)")
    parser.add_argument("--flip-tta", action="store_true")
    args = parser.parse_args()

    clip_id, onnx_out, prompts_out = BACKBONE_SPECS[args.backbone]
    is_siglip = "siglip" in args.backbone
    score_mode = args.score_mode or ("top2_mean" if "so400m" in args.backbone else "max")
    print(f"[export_clip] loading {clip_id} (fp16={args.fp16}, score_mode={score_mode})...", flush=True)
    proc = AutoProcessor.from_pretrained(clip_id)
    model = AutoModel.from_pretrained(clip_id).cpu().eval()

    os.makedirs(os.path.dirname(onnx_out), exist_ok=True)
    os.makedirs(os.path.dirname(prompts_out), exist_ok=True)

    desk_prompts = DESK_PROMPTS_4 if is_siglip else DESK_PROMPTS
    off_prompts = OFF_PROMPTS_4 if is_siglip else OFF_PROMPTS
    all_prompts = desk_prompts + off_prompts
    pad_arg = "max_length" if is_siglip else True
    with torch.no_grad():
        txt_in = proc(text=all_prompts, padding=pad_arg, truncation=True, return_tensors="pt")
        txt_emb = model.get_text_features(**txt_in)
        txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
        logit_scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 100.0
        logit_bias = float(model.logit_bias.item()) if hasattr(model, "logit_bias") else 0.0

    img_proc = proc.image_processor
    if is_siglip:
        sz = img_proc.size if isinstance(img_proc.size, dict) else {"height": int(img_proc.size)}
        input_size = int(sz.get("height", 224))
        resize_mode = "direct"
    else:
        if isinstance(img_proc.crop_size, dict):
            input_size = int(img_proc.crop_size.get("height", 224))
        else:
            input_size = int(img_proc.crop_size)
        resize_mode = "center_crop"
    prompts_payload = {
        "model_id": clip_id,
        "input_size": input_size,
        "resize_mode": resize_mode,
        "score_mode": score_mode,
        "flip_tta": bool(args.flip_tta),
        "image_mean": [float(x) for x in img_proc.image_mean],
        "image_std": [float(x) for x in img_proc.image_std],
        "logit_scale": logit_scale,
        "logit_bias": logit_bias,
        "desk_prompts": desk_prompts,
        "off_prompts": off_prompts,
        "desk_embeddings": txt_emb[:len(desk_prompts)].cpu().numpy().astype(np.float32).tolist(),
        "off_embeddings": txt_emb[len(desk_prompts):].cpu().numpy().astype(np.float32).tolist(),
    }
    with open(prompts_out, "w", encoding="utf-8") as fh:
        json.dump(prompts_payload, fh, indent=2)
    print(f"[export_clip] saved prompt embeddings -> {prompts_out}", flush=True)

    # 2) Export vision tower to ONNX (opset 14, dynamic batch)
    wrapper = _ClipVisualWrapper(model, is_siglip=is_siglip).eval()
    if args.fp16:
        if torch.cuda.is_available():
            wrapper = wrapper.cuda().half()
            dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float16, device="cuda")
        else:
            wrapper = wrapper.half()
            dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float16)
    else:
        dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)
    with torch.no_grad():
        torch_out = wrapper(dummy).float().cpu().numpy()

    torch.onnx.export(
        wrapper,
        dummy,
        onnx_out,
        input_names=["pixel_values"],
        output_names=["image_embeds"],
        dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
        opset_version=14,
        do_constant_folding=True,
    )
    if args.fp16:
        # Ensure external data if any isn't dangling? siglip-so400m fp16 is ~820MB (<2GB protobuf limit)
        wrapper = wrapper.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    mb = os.path.getsize(onnx_out) / (1024.0 * 1024.0)
    print(f"[export_clip] exported ONNX ({mb:.1f} MB) -> {onnx_out}", flush=True)
    print(f"[export_clip] sample PyTorch embedding norm={float(np.linalg.norm(torch_out)):.6f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
