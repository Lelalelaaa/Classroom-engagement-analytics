"""
Browser-based per-frame annotation for the offline evaluation set.

`eval/prepare_annotations.py` creates a job (sampled frames plus a pre-filled
CSV); this router lists those jobs, serves the frame JPEGs, and writes the
labels back to the same CSV so `run_eval.py` and `sweep.py` consume them
unchanged. Like `feedback.py`, this is offline research tooling over consented,
already-recorded lessons: it reads and writes `backend/annotations/`, stores no
video, and is not part of the live privacy-bounded path.
"""
import csv
import os
import re
import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

router = APIRouter()

_JOBS_DIR = Path(__file__).resolve().parents[3] / "annotations"
_JOB_ID = re.compile(r"^[A-Za-z0-9_-]+$")
_FRAME_FILE = re.compile(r"^frame_\d{6,}\.jpg$")
_LABELS = {"on_board", "desk_work", "off_board", "not_visible"}
_HEADER = ["frame_idx", "student_id", "x", "y", "w", "h", "label", "row", "box_idx"]


class AnnotationRowIn(BaseModel):
    frame_idx: int = Field(ge=0)
    student_id: str = ""
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)
    label: str = ""
    row: int | None = None
    box_idx: int | None = None


class AnnotationRowsIn(BaseModel):
    rows: list[AnnotationRowIn]


def _job_dir(job_id: str) -> Path:
    if not _JOB_ID.match(job_id):
        raise HTTPException(status_code=404, detail="unknown annotation job")
    path = _JOBS_DIR / job_id
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="unknown annotation job")
    return path


def _csv_path(job_dir: Path) -> Path:
    path = job_dir / f"{job_dir.name}.csv"
    if path.is_file():
        return path
    found = sorted(job_dir.glob("*.csv"))
    if not found:
        raise HTTPException(status_code=404, detail="annotation job has no CSV")
    return found[0]


def _int(value: object, default: int = 0) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def _jpeg_size(path: Path) -> tuple[int, int]:
    """Read the SOF dimensions out of a JPEG without decoding it."""
    try:
        data = path.read_bytes()[:65536]
    except OSError:
        return 0, 0
    if data[:2] != b"\xff\xd8":
        return 0, 0
    i = 2
    while i < len(data) - 9:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        i += 2
        if marker in (0xD8, 0xD9):
            continue
        if marker == 0xDA:
            break
        seg_len = int.from_bytes(data[i:i + 2], "big")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height = int.from_bytes(data[i + 3:i + 5], "big")
            width = int.from_bytes(data[i + 5:i + 7], "big")
            return width, height
        i += seg_len
    return 0, 0


def _row_from_csv(row: dict) -> dict:
    seat_row = (row.get("row") or "").strip()
    box_idx = (row.get("box_idx") or "").strip()
    label = (row.get("label") or "").strip()
    return {
        "frame_idx": _int(row.get("frame_idx")),
        "student_id": (row.get("student_id") or "").strip(),
        "x": _int(row.get("x")),
        "y": _int(row.get("y")),
        "w": _int(row.get("w")),
        "h": _int(row.get("h")),
        "label": label if label in _LABELS else "",
        "row": _int(seat_row) if seat_row else None,
        "box_idx": _int(box_idx) if box_idx else None,
    }


def _frame_list(job_dir: Path) -> list[dict]:
    frames_dir = job_dir / "frames"
    if not frames_dir.is_dir():
        return []
    frames = [
        {"frame_idx": _int(path.stem.split("_")[1]), "filename": path.name}
        for path in frames_dir.iterdir()
        if path.is_file() and _FRAME_FILE.match(path.name)
    ]
    return sorted(frames, key=lambda frame: frame["frame_idx"])


@router.get("/annotation-jobs")
async def list_annotation_jobs():
    jobs = []
    if _JOBS_DIR.is_dir():
        for job_dir in sorted(_JOBS_DIR.iterdir()):
            if not job_dir.is_dir():
                continue
            try:
                csv_path = _csv_path(job_dir)
            except HTTPException:
                continue
            frames = _frame_list(job_dir)
            if not frames:
                continue
            with csv_path.open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            labeled = sum(1 for row in rows if (row.get("label") or "").strip() in _LABELS)
            jobs.append({
                "id": job_dir.name,
                "frames": len(frames),
                "rows": len(rows),
                "labeled": labeled,
            })
    return jobs


@router.get("/annotation-jobs/{job_id}")
async def get_annotation_job(job_id: str):
    job_dir = _job_dir(job_id)
    csv_path = _csv_path(job_dir)
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = [_row_from_csv(row) for row in csv.DictReader(fh)]

    frames = _frame_list(job_dir)
    width = height = 0
    if frames:
        width, height = _jpeg_size(job_dir / "frames" / frames[0]["filename"])
    if width <= 0 or height <= 0:
        width = max((row["x"] + row["w"] for row in rows), default=1)
        height = max((row["y"] + row["h"] for row in rows), default=1)

    return {
        "id": job_id,
        "rows": rows,
        "frames": frames,
        "frame_width": width,
        "frame_height": height,
    }


@router.get("/annotation-jobs/{job_id}/frames/{filename}")
async def get_annotation_frame(job_id: str, filename: str):
    if not _FRAME_FILE.match(filename):
        raise HTTPException(status_code=404, detail="unknown frame")
    job_dir = _job_dir(job_id)
    path = job_dir / "frames" / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="unknown frame")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})


@router.get("/annotation-jobs/{job_id}/csv")
async def download_annotation_csv(job_id: str):
    job_dir = _job_dir(job_id)
    path = _csv_path(job_dir)
    return FileResponse(path, media_type="text/csv", filename=path.name)


@router.put("/annotation-jobs/{job_id}/labels")
async def save_annotation_labels(job_id: str, payload: AnnotationRowsIn):
    job_dir = _job_dir(job_id)
    csv_path = _csv_path(job_dir)
    if not payload.rows:
        raise HTTPException(status_code=422, detail="no rows")

    for row in payload.rows:
        if row.label and row.label not in _LABELS:
            raise HTTPException(status_code=422, detail=f"bad label {row.label!r}")
        if len(row.student_id) > 32:
            raise HTTPException(status_code=422, detail="student_id too long")
        if row.row is not None and not 0 <= row.row <= 20:
            raise HTTPException(status_code=422, detail="seat row out of range")

    ordered = sorted(
        payload.rows,
        key=lambda row: (row.frame_idx, row.box_idx is None, row.box_idx or 0, row.x),
    )

    fd, tmp_name = tempfile.mkstemp(prefix=".labels-", suffix=".csv", dir=job_dir)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(_HEADER)
            for row in ordered:
                writer.writerow([
                    row.frame_idx,
                    row.student_id.strip(),
                    row.x, row.y, row.w, row.h,
                    row.label,
                    "" if row.row is None else row.row,
                    "" if row.box_idx is None else row.box_idx,
                ])
        os.replace(tmp_name, csv_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return {
        "saved": len(ordered),
        "path": str(csv_path.relative_to(_JOBS_DIR.parent)),
    }
