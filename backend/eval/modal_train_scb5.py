"""
Modal GPU training pipeline for ReLi Tier 3 (SCB5 student behaviors, excluding teacher).

Trains BOTH on NVIDIA H100 GPUs with local NVMe /tmp unpacking (zero FUSE I/O drag):
  - Setup A: 3 parallel high-res YOLO11s detectors (imgsz=1280) on clean subsets:
      1. handrise_read_write  (hand-raising, read, write)
      2. bow_turn_head        (BowHead, TurnHead)
      3. discuss              (discuss)
  - Setup B: 1 unified 6-class YOLO11s-cls student crop classifier (imgsz=224)
      built from all labeled student crops across those 3 subsets.

Usage (from backend/):
  # Stage 1: Download from Hugging Face, extract, verify & build 6-class crops
  modal run eval/modal_train_scb5.py --stage prep

  # Stage 2: Launch missing H100 GPU training jobs in parallel (detached)
  modal run --detach eval/modal_train_scb5.py --stage train --imgsz 1280 --det-epochs 50 --cls-epochs 40
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import random
import shutil
import zipfile
from pathlib import Path

import modal

APP_NAME = "reli-scb5-tier3"
VOL_NAME = "reli-scb5-vol"
HF_REPO = "wintonYF/SCB-Dataset"

SUBSETS = {
    "handrise_read_write": {
        "hf_file": "SCB5-Handrise-Read-write-2024-9-17/SCB5-Handrise-Read-write-2024-9-17.zip",
        "names": ["hand-raising", "read", "write"],
    },
    "bow_turn_head": {
        "hf_file": "SCB_BowTurnHead_20250509/SCB_BowTurnHead_20250509.zip",
        "names": ["BowHead", "TurnHead"],
    },
    "discuss": {
        "hf_file": "SCB5-Discuss-2024-9-17/SCB5-Discuss-2024-9-17.zip",
        "names": ["discuss"],
    },
}

ALL_SIX_CLASSES = ["hand-raising", "read", "write", "BowHead", "TurnHead", "discuss"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "unzip")
    .pip_install(
        "ultralytics==8.3.107",
        "huggingface_hub>=0.24",
        "onnx>=1.16",
        "onnxscript",
        "onnxslim",
        "onnxruntime",
        "opencv-python-headless",
        "pyyaml",
    )
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


def _find_split_dirs(root: Path) -> tuple[Path, Path]:
    """Locate train and val image directories inside an extracted YOLO dataset."""
    train_dirs = [p for p in root.rglob("*") if p.is_dir() and p.name.lower() == "train"]
    val_dirs = [p for p in root.rglob("*") if p.is_dir() and p.name.lower() in ("val", "valid")]

    def pick_img_dir(candidates: list[Path]) -> Path:
        # Prefer .../images/train over .../labels/train, or <split>/images if that layout is used
        scored = []
        for c in candidates:
            if "labels" in [part.lower() for part in c.parts]:
                continue
            img_sub = c / "images"
            target = img_sub if img_sub.is_dir() else c
            n_imgs = sum(1 for f in target.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
            if n_imgs > 0:
                scored.append((n_imgs, target))
        if not scored:
            raise RuntimeError(f"Could not find non-empty image split dir under {root} (candidates={candidates})")
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1]

    return pick_img_dir(train_dirs), pick_img_dir(val_dirs)


def _label_path_for(img_path: Path) -> Path | None:
    """Resolve matching YOLO .txt label file for an image path."""
    parts = list(img_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "images":
            cand = Path(*parts[:idx], "labels", *parts[idx + 1 :]).with_suffix(".txt")
            if cand.is_file():
                return cand
    cand2 = img_path.with_suffix(".txt")
    return cand2 if cand2.is_file() else None


@app.function(image=image, cpu=8.0, memory=16384, timeout=2400, volumes={"/vol": vol})
def prepare_data(
    force: bool = False,
    max_train_per_class: int = 20000,
    max_val_per_class: int = 4000,
) -> dict:
    import cv2
    import yaml
    from huggingface_hub import hf_hub_download

    hf_dir = Path("/vol/data/hf")
    det_root = Path("/vol/data/det")
    cls_root = Path("/vol/data/cls_6class")
    hf_dir.mkdir(parents=True, exist_ok=True)
    det_root.mkdir(parents=True, exist_ok=True)

    summary: dict = {"subsets": {}, "cls_6class": {"train": {}, "val": {}}}

    # 1. Download + extract the 3 student subsets
    split_paths: dict[str, tuple[Path, Path]] = {}
    for subset, spec in SUBSETS.items():
        sub_dir = det_root / subset
        yaml_path = sub_dir / "dataset.yaml"

        if force and sub_dir.exists():
            shutil.rmtree(sub_dir)

        if not yaml_path.is_file():
            zip_path = hf_hub_download(
                repo_id=HF_REPO,
                filename=spec["hf_file"],
                repo_type="dataset",
                local_dir=str(hf_dir),
            )
            sub_dir.mkdir(parents=True, exist_ok=True)
            print(f"[prep] extracting {subset} from {zip_path} ...", flush=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(sub_dir)

            train_img_dir, val_img_dir = _find_split_dirs(sub_dir)
            ds_cfg = {
                "path": str(sub_dir),
                "train": str(train_img_dir),
                "val": str(val_img_dir),
                "nc": len(spec["names"]),
                "names": spec["names"],
            }
            yaml_path.write_text(yaml.safe_dump(ds_cfg, sort_keys=False), encoding="utf-8")
        else:
            ds_cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            train_img_dir = Path(ds_cfg["train"])
            val_img_dir = Path(ds_cfg["val"])

        split_paths[subset] = (train_img_dir, val_img_dir)

        train_imgs = [p for p in train_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        val_imgs = [p for p in val_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        train_lbls = sum(1 for p in train_imgs if _label_path_for(p) is not None)
        val_lbls = sum(1 for p in val_imgs if _label_path_for(p) is not None)
        if train_lbls == 0 or val_lbls == 0:
            raise RuntimeError(f"Subset {subset} missing labels: train={train_lbls}, val={val_lbls}")

        summary["subsets"][subset] = {
            "names": spec["names"],
            "train_images": len(train_imgs),
            "train_labeled": train_lbls,
            "val_images": len(val_imgs),
            "val_labeled": val_lbls,
        }
        print(f"[prep] {subset}: train={len(train_imgs)} ({train_lbls} labeled), val={len(val_imgs)} ({val_lbls} labeled)", flush=True)

    # 2. Build unified 6-class student crop dataset for Setup B
    if force and cls_root.exists():
        shutil.rmtree(cls_root)

    existing_ok = cls_root.is_dir() and all((cls_root / "train" / c).is_dir() for c in ALL_SIX_CLASSES)
    if not existing_ok:
        rng = random.Random(42)
        for split_idx, split_name in enumerate(("train", "val")):
            cap = max_train_per_class if split_name == "train" else max_val_per_class
            per_class_boxes: dict[str, list[tuple[Path, float, float, float, float]]] = {
                c: [] for c in ALL_SIX_CLASSES
            }

            for subset, spec in SUBSETS.items():
                img_dir = split_paths[subset][split_idx]
                for img_path in sorted(img_dir.iterdir()):
                    if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                        continue
                    lbl_path = _label_path_for(img_path)
                    if lbl_path is None:
                        continue
                    for line in lbl_path.read_text(encoding="utf-8").splitlines():
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue
                        cls_id = int(float(parts[0]))
                        if not 0 <= cls_id < len(spec["names"]):
                            continue
                        cname = spec["names"][cls_id]
                        xc, yc, bw, bh = (float(v) for v in parts[1:5])
                        per_class_boxes[cname].append((img_path, xc, yc, bw, bh))

            for cname in ALL_SIX_CLASSES:
                out_dir = cls_root / split_name / cname
                out_dir.mkdir(parents=True, exist_ok=True)
                items = per_class_boxes[cname]
                rng.shuffle(items)
                if len(items) > cap:
                    items = items[:cap]

                # Group by image path so each source image is decoded once
                by_img: dict[Path, list[tuple[float, float, float, float]]] = {}
                for img_path, xc, yc, bw, bh in items:
                    by_img.setdefault(img_path, []).append((xc, yc, bw, bh))

                saved = 0
                for img_path, boxes in by_img.items():
                    img = cv2.imread(str(img_path))
                    if img is None:
                        continue
                    h, w = img.shape[:2]
                    for bi, (xc, yc, bw, bh) in enumerate(boxes):
                        pw = bw * w
                        ph = bh * h
                        if min(pw, ph) < 20:
                            continue
                        x1 = max(0, int((xc - 0.65 * bw) * w))
                        y1 = max(0, int((yc - 0.65 * bh) * h))
                        x2 = min(w, int((xc + 0.65 * bw) * w))
                        y2 = min(h, int((yc + 0.65 * bh) * h))
                        if x2 - x1 < 16 or y2 - y1 < 16:
                            continue
                        crop = img[y1:y2, x1:x2]
                        out_file = out_dir / f"{img_path.stem}_{bi}.jpg"
                        cv2.imwrite(str(out_file), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                        saved += 1

                summary["cls_6class"][split_name][cname] = {
                    "raw_boxes": len(per_class_boxes[cname]),
                    "saved_crops": saved,
                }
                print(f"[prep] cls {split_name}/{cname}: saved={saved} (from {len(per_class_boxes[cname])} boxes)", flush=True)
    else:
        for split_name in ("train", "val"):
            for cname in ALL_SIX_CLASSES:
                n_files = sum(1 for _ in (cls_root / split_name / cname).iterdir())
                summary["cls_6class"][split_name][cname] = {"saved_crops": n_files}

    Path("/vol/data/prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    return summary


def _unpack_subset_to_tmp(subset: str) -> tuple[Path, Path, Path]:
    """Unpack a cached SCB5 zip from /vol/data/hf onto fast container-local /tmp NVMe."""
    import yaml
    from huggingface_hub import hf_hub_download

    spec = SUBSETS[subset]
    hf_dir = Path("/vol/data/hf")
    cached_zip = hf_dir / spec["hf_file"]
    if not cached_zip.is_file():
        hf_dir.mkdir(parents=True, exist_ok=True)
        cached_zip = Path(
            hf_hub_download(
                repo_id=HF_REPO,
                filename=spec["hf_file"],
                repo_type="dataset",
                local_dir=str(hf_dir),
            )
        )

    sub_dir = Path(f"/tmp/det/{subset}")
    yaml_path = sub_dir / "dataset.yaml"
    if yaml_path.is_file():
        ds_cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        return yaml_path, Path(ds_cfg["train"]), Path(ds_cfg["val"])

    if sub_dir.exists():
        shutil.rmtree(sub_dir)
    sub_dir.mkdir(parents=True, exist_ok=True)
    print(f"[tmp] unpacking {subset} -> {sub_dir} ...", flush=True)
    with zipfile.ZipFile(cached_zip, "r") as zf:
        zf.extractall(sub_dir)

    train_img_dir, val_img_dir = _find_split_dirs(sub_dir)
    ds_cfg = {
        "path": str(sub_dir),
        "train": str(train_img_dir),
        "val": str(val_img_dir),
        "nc": len(spec["names"]),
        "names": spec["names"],
    }
    yaml_path.write_text(yaml.safe_dump(ds_cfg, sort_keys=False), encoding="utf-8")
    return yaml_path, train_img_dir, val_img_dir


def _build_cls_crops_into(
    cls_root: Path,
    split_paths: dict[str, tuple[Path, Path]],
    max_train_per_class: int = 20000,
    max_val_per_class: int = 4000,
    max_workers: int = 12,
) -> dict:
    """Build the unified 6-class student crop dataset using threaded image I/O."""
    import cv2

    rng = random.Random(42)
    summary: dict = {"train": {}, "val": {}}

    def _process_image(img_path: Path, boxes: list[tuple[float, float, float, float]], out_dir: Path) -> int:
        img = cv2.imread(str(img_path))
        if img is None:
            return 0
        h, w = img.shape[:2]
        written = 0
        for bi, (xc, yc, bw, bh) in enumerate(boxes):
            pw, ph = bw * w, bh * h
            if min(pw, ph) < 20:
                continue
            x1 = max(0, int((xc - 0.65 * bw) * w))
            y1 = max(0, int((yc - 0.65 * bh) * h))
            x2 = min(w, int((xc + 0.65 * bw) * w))
            y2 = min(h, int((yc + 0.65 * bh) * h))
            if x2 - x1 < 16 or y2 - y1 < 16:
                continue
            crop = img[y1:y2, x1:x2]
            out_file = out_dir / f"{img_path.stem}_{bi}.jpg"
            cv2.imwrite(str(out_file), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            written += 1
        return written

    for split_idx, split_name in enumerate(("train", "val")):
        cap = max_train_per_class if split_name == "train" else max_val_per_class
        per_class_boxes: dict[str, list[tuple[Path, float, float, float, float]]] = {
            c: [] for c in ALL_SIX_CLASSES
        }
        for subset, spec in SUBSETS.items():
            img_dir = split_paths[subset][split_idx]
            for img_path in sorted(img_dir.iterdir()):
                if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                    continue
                lbl_path = _label_path_for(img_path)
                if lbl_path is None:
                    continue
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(float(parts[0]))
                    if not 0 <= cls_id < len(spec["names"]):
                        continue
                    cname = spec["names"][cls_id]
                    xc, yc, bw, bh = (float(v) for v in parts[1:5])
                    per_class_boxes[cname].append((img_path, xc, yc, bw, bh))

        for cname in ALL_SIX_CLASSES:
            out_dir = cls_root / split_name / cname
            out_dir.mkdir(parents=True, exist_ok=True)
            items = per_class_boxes[cname]
            rng.shuffle(items)
            if len(items) > cap:
                items = items[:cap]

            by_img: dict[Path, list[tuple[float, float, float, float]]] = {}
            for img_path, xc, yc, bw, bh in items:
                by_img.setdefault(img_path, []).append((xc, yc, bw, bh))

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                saved = sum(pool.map(lambda kv: _process_image(kv[0], kv[1], out_dir), by_img.items()))

            summary[split_name][cname] = {
                "raw_boxes": len(per_class_boxes[cname]),
                "saved_crops": saved,
            }
            print(f"[prep] cls {split_name}/{cname}: saved={saved} (from {len(per_class_boxes[cname])} boxes)", flush=True)

    return summary


@app.function(image=image, gpu="H100", cpu=12.0, memory=49152, timeout=7200, volumes={"/vol": vol})
def train_detector(subset: str, imgsz: int = 1280, epochs: int = 50, batch: int = 32) -> dict:
    import torch
    from ultralytics import YOLO

    vol.reload()
    assert torch.cuda.is_available(), "CUDA GPU is required on Modal H100"
    print(f"[det:{subset}] GPU={torch.cuda.get_device_name(0)} imgsz={imgsz} epochs={epochs} batch={batch}", flush=True)

    yaml_path, _, _ = _unpack_subset_to_tmp(subset)
    runs_dir = Path("/tmp/runs")
    exports_dir = Path("/vol/exports")
    exports_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO("yolo11s.pt")
    model.train(
        data=str(yaml_path),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        device=0,
        workers=8,
        amp=True,
        cos_lr=True,
        patience=12,
        project=str(runs_dir),
        name=f"det_{subset}",
        exist_ok=True,
    )

    run_dir = runs_dir / f"det_{subset}"
    best_pt = run_dir / "weights" / "best.pt"
    best = YOLO(str(best_pt))
    val_res = best.val(data=str(yaml_path), imgsz=imgsz, device=0)
    onnx_file = Path(best.export(format="onnx", imgsz=imgsz, opset=12, simplify=True))

    shutil.copy2(best_pt, exports_dir / f"det_{subset}.pt")
    shutil.copy2(onnx_file, exports_dir / f"det_{subset}.onnx")
    if (run_dir / "results.csv").is_file():
        shutil.copy2(run_dir / "results.csv", exports_dir / f"det_{subset}_results.csv")

    per_class_ap50 = {}
    if hasattr(val_res.box, "ap50") and val_res.box.ap50 is not None:
        for idx, ap in enumerate(val_res.box.ap50.tolist()):
            per_class_ap50[best.names[idx]] = round(float(ap), 4)

    metrics = {
        "subset": subset,
        "gpu": torch.cuda.get_device_name(0),
        "imgsz": imgsz,
        "epochs": epochs,
        "names": [best.names[i] for i in sorted(best.names)],
        "mAP50": round(float(val_res.box.map50), 4),
        "mAP50_95": round(float(val_res.box.map), 4),
        "precision": round(float(val_res.box.mp), 4),
        "recall": round(float(val_res.box.mr), 4),
        "per_class_ap50": per_class_ap50,
    }
    (exports_dir / f"det_{subset}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[det:{subset}] DONE -> {metrics}", flush=True)
    return metrics


@app.function(image=image, gpu="H100", cpu=12.0, memory=49152, timeout=3600, volumes={"/vol": vol})
def train_classifier(imgsz: int = 224, epochs: int = 40, batch: int = 256) -> dict:
    import cv2
    import numpy as np
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    vol.reload()
    assert torch.cuda.is_available(), "CUDA GPU is required on Modal H100"
    print(f"[cls:6class] GPU={torch.cuda.get_device_name(0)} imgsz={imgsz} epochs={epochs} batch={batch}", flush=True)

    split_paths = {subset: _unpack_subset_to_tmp(subset)[1:] for subset in SUBSETS}
    data_dir = Path("/tmp/cls_6class")
    if data_dir.exists():
        shutil.rmtree(data_dir)
    _build_cls_crops_into(data_dir, split_paths, max_workers=12)

    runs_dir = Path("/tmp/runs")
    exports_dir = Path("/vol/exports")
    exports_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO("yolo11s-cls.pt")
    model.train(
        data=str(data_dir),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        device=0,
        workers=8,
        amp=True,
        cos_lr=True,
        patience=10,
        project=str(runs_dir),
        name="cls_scb5_6class",
        exist_ok=True,
    )

    run_dir = runs_dir / "cls_scb5_6class"
    best_pt = run_dir / "weights" / "best.pt"
    best = YOLO(str(best_pt))
    val_res = best.val(data=str(data_dir), imgsz=imgsz, device=0)
    onnx_file = Path(best.export(format="onnx", imgsz=imgsz, opset=12, simplify=True))

    # Sanity-check ONNX vs PyTorch parity on 1 val image
    sample_img = next((data_dir / "val").rglob("*.jpg"))
    pt_probs = best.predict(str(sample_img), imgsz=imgsz, verbose=False)[0].probs.data.cpu().numpy()
    bgr = cv2.imread(str(sample_img))
    rgb = cv2.cvtColor(cv2.resize(bgr, (imgsz, imgsz)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    ort_sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    ort_probs = ort_sess.run(None, {ort_sess.get_inputs()[0].name: np.expand_dims(rgb.transpose(2, 0, 1), 0)})[0][0]
    max_diff = float(np.max(np.abs(pt_probs - ort_probs)))
    print(f"[cls:6class] ONNX parity max_diff={max_diff:.6f}", flush=True)

    shutil.copy2(best_pt, exports_dir / "cls_scb5_6class.pt")
    shutil.copy2(onnx_file, exports_dir / "cls_scb5_6class.onnx")
    if (run_dir / "results.csv").is_file():
        shutil.copy2(run_dir / "results.csv", exports_dir / "cls_scb5_6class_results.csv")

    metrics = {
        "model": "yolo11s-cls",
        "gpu": torch.cuda.get_device_name(0),
        "imgsz": imgsz,
        "epochs": epochs,
        "names": [best.names[i] for i in sorted(best.names)],
        "top1": round(float(val_res.top1), 4),
        "top5": round(float(val_res.top5), 4),
        "onnx_max_diff": round(max_diff, 6),
    }
    (exports_dir / "cls_scb5_6class_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[cls:6class] DONE -> {metrics}", flush=True)
    return metrics


@app.function(image=image, gpu="A10G", cpu=4.0, memory=16384, timeout=900, volumes={"/vol": vol})
def export_saved_detector(subset: str, pt_path: str, imgsz: int = 1280) -> dict:
    """Validate and export an already-trained best.pt from /vol to /vol/exports/."""
    import torch
    from ultralytics import YOLO

    vol.reload()
    yaml_path, _, _ = _unpack_subset_to_tmp(subset)
    exports_dir = Path("/vol/exports")
    exports_dir.mkdir(parents=True, exist_ok=True)

    local_pt = Path(f"/tmp/export_{subset}_best.pt")
    shutil.copy2(pt_path, local_pt)

    best = YOLO(str(local_pt))
    val_res = best.val(data=str(yaml_path), imgsz=imgsz, device=0)
    onnx_file = Path(best.export(format="onnx", imgsz=imgsz, opset=12, simplify=True))

    shutil.copy2(local_pt, exports_dir / f"det_{subset}.pt")
    shutil.copy2(onnx_file, exports_dir / f"det_{subset}.onnx")

    per_class_ap50 = {}
    if hasattr(val_res.box, "ap50") and val_res.box.ap50 is not None:
        for idx, ap in enumerate(val_res.box.ap50.tolist()):
            per_class_ap50[best.names[idx]] = round(float(ap), 4)

    metrics = {
        "subset": subset,
        "source": pt_path,
        "gpu": torch.cuda.get_device_name(0),
        "imgsz": imgsz,
        "names": [best.names[i] for i in sorted(best.names)],
        "mAP50": round(float(val_res.box.map50), 4),
        "mAP50_95": round(float(val_res.box.map), 4),
        "precision": round(float(val_res.box.mp), 4),
        "recall": round(float(val_res.box.mr), 4),
        "per_class_ap50": per_class_ap50,
    }
    (exports_dir / f"det_{subset}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[export:{subset}] DONE -> {metrics}", flush=True)
    return metrics


@app.function(image=image, cpu=0.5, memory=1024, timeout=10800, volumes={"/vol": vol})
def orchestrate_training(
    imgsz: int = 1280,
    det_epochs: int = 50,
    cls_epochs: int = 40,
    skip_existing: bool = True,
) -> dict:
    vol.reload()
    exports_dir = Path("/vol/exports")
    exports_dir.mkdir(parents=True, exist_ok=True)

    handles = {}
    results = {}

    for subset in SUBSETS:
        key = f"det_{subset}"
        onnx_p = exports_dir / f"{key}.onnx"
        met_p = exports_dir / f"{key}_metrics.json"
        saved_pt = Path(f"/vol/runs/{key}/weights/best.pt")
        if skip_existing and onnx_p.is_file() and met_p.is_file():
            print(f"[orchestrate] skipping {key} (already exported)", flush=True)
            results[key] = json.loads(met_p.read_text(encoding="utf-8"))
        elif skip_existing and subset == "discuss" and saved_pt.is_file():
            print(f"[orchestrate] reusing trained weights for {key}: {saved_pt}", flush=True)
            handles[key] = export_saved_detector.spawn(subset, str(saved_pt), imgsz=imgsz)
        else:
            handles[key] = train_detector.spawn(subset, imgsz=imgsz, epochs=det_epochs, batch=32)

    cls_onnx = exports_dir / "cls_scb5_6class.onnx"
    cls_met = exports_dir / "cls_scb5_6class_metrics.json"
    if skip_existing and cls_onnx.is_file() and cls_met.is_file():
        print("[orchestrate] skipping cls_scb5_6class (already exported)", flush=True)
        results["cls_scb5_6class"] = json.loads(cls_met.read_text(encoding="utf-8"))
    else:
        handles["cls_scb5_6class"] = train_classifier.spawn(imgsz=224, epochs=cls_epochs, batch=256)

    for name, h in handles.items():
        print(f"[orchestrate] spawned {name}: call_id={h.object_id}", flush=True)

    for name, h in handles.items():
        results[name] = h.get()

    (exports_dir / "training_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    vol.commit()
    print("[orchestrate] ALL JOBS COMPLETE", flush=True)
    return results


@app.local_entrypoint()
def main(
    stage: str = "prep",
    imgsz: int = 1280,
    det_epochs: int = 50,
    cls_epochs: int = 40,
    force_prep: bool = False,
    skip_existing: bool = True,
    wait: bool = False,
):
    if stage in ("prep", "all"):
        summary = prepare_data.remote(force=force_prep)
        print("=== SCB5 PREP SUMMARY ===")
        print(json.dumps(summary, indent=2))
    if stage in ("train", "all"):
        if wait:
            res = orchestrate_training.remote(
                imgsz=imgsz, det_epochs=det_epochs, cls_epochs=cls_epochs, skip_existing=skip_existing
            )
            print("=== TRAINING SUMMARY ===")
            print(json.dumps(res, indent=2))
        else:
            h = orchestrate_training.spawn(
                imgsz=imgsz, det_epochs=det_epochs, cls_epochs=cls_epochs, skip_existing=skip_existing
            )
            print("=== LAUNCHED DETACHED H100 MODAL TRAINING ===")
            print(f"orchestrator call_id: {h.object_id}", flush=True)
