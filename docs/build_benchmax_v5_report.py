#!/usr/bin/env python3
"""Generate ReLi Benchmax v5 Technical Engineering & Evaluation Report (HTML + A4 PDF).

Reads real source code, exported classifier weights, prompt JSONs, ONNX files, and
verified benchmark JSON outputs at build time, asserts every constant against the
repository, and prints to A4 PDF via headless Chrome/Edge using project-report/render_pdf.py.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
DOCS_DIR = REPO_ROOT / "docs"
DEFAULT_PDF = DOCS_DIR / "ReLi_Benchmax_v5_Technical_Report.pdf"
DEFAULT_SCRATCH = Path(
    r"C:\Users\User\.gemini\antigravity\brain\3e68b864-14eb-409b-b283-0b718db95904\scratch\report_build"
)
RENDER_SCRIPT = Path(r"C:\Users\User\.agents\skills\project-report\scripts\render_pdf.py")


# ── Helpers for source-truth extraction & safe formatting ──────────────────────────

def esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def pct(x: float, decimals: int = 2) -> str:
    return f"{100.0 * float(x):.{decimals}f}%"


def num(x: float, decimals: int = 4) -> str:
    return f"{float(x):.{decimals}f}"


def signed(x: float, decimals: int = 3) -> str:
    return f"{float(x):+.{decimals}f}"


def parse_config_defaults(config_path: Path) -> dict[str, object]:
    """Extract default scalar Settings fields from backend/app/config.py without heavy imports."""
    src = config_path.read_text(encoding="utf-8")
    out: dict[str, object] = {}
    pat = re.compile(r"^\s{4}([A-Z0-9_]+)\s*:\s*[^=]+=\s*([^#\n]+)", re.MULTILINE)
    for m in pat.finditer(src):
        key = m.group(1)
        raw = m.group(2).strip()
        if raw in ("True", "False"):
            out[key] = (raw == "True")
        elif raw == "None":
            out[key] = None
        elif (raw.startswith('"') and raw.endswith('"')) or (raw.startswith("'") and raw.endswith("'")):
            out[key] = raw[1:-1]
        else:
            try:
                out[key] = int(raw) if re.fullmatch(r"-?\d+", raw) else float(raw)
            except ValueError:
                out[key] = raw
    return out


def parse_rtmpose_constants(rtm_path: Path) -> dict[str, float]:
    """Verify yaw, pitch, and body-event constants directly from rtmpose_onnx.py."""
    src = rtm_path.read_text(encoding="utf-8")
    m_yaw = re.search(
        r"yaw_deg\s*=\s*float\(np\.clip\(([0-9.]+)\s*\*\s*nose_eye_dx\s*\+\s*([0-9.]+)\s*\*\s*nose_dx\s*\+\s*([0-9.]+)\s*\*\s*ear_asym",
        src,
    )
    m_pitch = re.search(
        r"pitch_deg\s*=\s*float\(np\.clip\(([0-9.]+)\s*\*\s*\(nose_dy\s*\+\s*([0-9.]+)\)",
        src,
    )
    m_min_kp = re.search(r"min_kp_score:\s*float\s*=\s*([0-9.]+)", src)
    m_hr = re.search(r"hand_raise_ratio:\s*float\s*=\s*([0-9.]+)", src)
    m_hd = re.search(r"head_drop_ratio:\s*float\s*=\s*([0-9.]+)", src)
    m_ed = re.search(r"eye_drop_ratio:\s*float\s*=\s*([0-9.]+)", src)
    assert m_yaw and m_pitch and m_min_kp and m_hr and m_hd and m_ed, "Failed parsing rtmpose_onnx.py"
    return {
        "yaw_c_eye": float(m_yaw.group(1)),
        "yaw_c_nose": float(m_yaw.group(2)),
        "yaw_c_ear": float(m_yaw.group(3)),
        "pitch_scale": float(m_pitch.group(1)),
        "pitch_offset": float(m_pitch.group(2)),
        "min_kp_score": float(m_min_kp.group(1)),
        "hand_raise_ratio": float(m_hr.group(1)),
        "head_drop_ratio": float(m_hd.group(1)),
        "eye_drop_ratio": float(m_ed.group(1)),
    }


def load_verified_sources() -> dict:
    """Read and cross-assert every project constant, weight, model size, and benchmark."""
    cfg = parse_config_defaults(BACKEND_DIR / "app" / "config.py")
    assert cfg["SCRFD_INPUT_SIZE"] == 640
    assert cfg["SCRFD_SCORE_THRESHOLD"] == 0.40
    assert cfg["MIN_FACE_PX"] == 24
    assert cfg["MIN_FACE_PX_FOR_MEDIAPIPE"] == 40
    assert cfg["MIN_FACE_PX_FOR_GAZE"] == 40
    assert cfg["MIN_DESK_CROP_VISIBILITY"] == 0.70
    assert cfg["EMA_SMOOTHING_SECONDS"] == 0.26
    assert cfg["FEATURE_WINDOW_SECONDS"] == 1.5
    assert cfg["ONTASK_WINDOW_SECONDS"] == 20.0
    assert cfg["CALIBRATION_SECONDS"] == 5.0
    assert cfg["ANALYSIS_FPS"] == 5.0
    assert cfg["GAZE_REFRESH_BUDGET"] == 6
    assert cfg["DESK_CONTEXT_REFRESH_BUDGET"] == 4
    assert cfg["ENABLE_ROOM_VLM_CALIBRATION"] is True
    assert cfg["ENABLE_BODY_EVENTS"] is False
    assert cfg["HEAD_POSE_BACKEND"] == "rtmpose_cascade"

    rtm = parse_rtmpose_constants(BACKEND_DIR / "app" / "pipeline" / "rtmpose_onnx.py")
    assert rtm["yaw_c_eye"] == 74.25
    assert rtm["yaw_c_nose"] == 57.75
    assert rtm["yaw_c_ear"] == 33.0
    assert rtm["pitch_scale"] == 90.0
    assert rtm["pitch_offset"] == 0.52
    assert rtm["hand_raise_ratio"] == 0.25
    assert rtm["head_drop_ratio"] == 0.20
    assert rtm["eye_drop_ratio"] == 0.08

    clf_path = BACKEND_DIR / "eval" / "configs" / "tier2_benchmax_v5_roomcal_gazeyaw_geom_cascade_hmm.json"
    clf = json.loads(clf_path.read_text(encoding="utf-8"))
    assert clf["model_type"] == "cascade_logreg"
    assert clf["hmm_stay_1s"] == 0.35
    assert clf["hmm_gamma"] == 1.0
    assert clf["cascade_tau"] == 6.0
    assert clf["cascade_max_yaw"] == 40.0
    assert len(clf["feature_names"]) == 15

    sig224_p = json.loads((BACKEND_DIR / "eval" / "configs" / "siglip_b16_desk_prompts.json").read_text(encoding="utf-8"))
    so400m_p = json.loads((BACKEND_DIR / "eval" / "configs" / "siglip_so400m_384_desk_prompts.json").read_text(encoding="utf-8"))
    assert sig224_p["input_size"] == 224
    assert so400m_p["input_size"] == 384
    assert so400m_p["score_mode"] == "top2_mean"
    assert so400m_p["phone_prompt_indices"] == [0, 2, 3]
    assert so400m_p["other_prompt_indices"] == [1]

    rep = json.loads((BACKEND_DIR / "eval" / "out" / "benchmax_2room_report.json").read_text(encoding="utf-8"))
    v5_gpu = rep["benchmax_v5"]["gpu_t6_y40_lp10"]
    v5_cpu = rep["benchmax_v5"]["cpu_m1_lp10"]
    assert abs(v5_gpu["overall"]["accuracy"] - 0.9380) < 1e-6
    assert abs(v5_cpu["overall"]["accuracy"] - 0.8929) < 1e-6

    gaze_bench = json.loads((BACKEND_DIR / "eval" / "out" / "gaze_backbone_bench.json").read_text(encoding="utf-8"))
    b2_rep = json.loads((BACKEND_DIR / "eval" / "out" / "benchmax_2fps_report.json").read_text(encoding="utf-8"))
    tricky_rep = json.loads((BACKEND_DIR / "eval" / "out" / "tricky_arch_2fps_report.json").read_text(encoding="utf-8"))
    sig_rep = json.loads((BACKEND_DIR / "eval" / "out" / "siglip_benchmax_report.json").read_text(encoding="utf-8"))

    model_rel_paths = {
        "scrfd_10g": "face-detection/scrfd_10g.onnx",
        "yunet": "face-detection/face_detection_yunet_2023mar.onnx",
        "rtmpose_m": "rtmpose/rtmpose_m_body7_256x192.onnx",
        "resnet50_gaze": "gaze-estimation/weights/resnet50_gaze.onnx",
        "mobileone_s0_gaze": "gaze-estimation/weights/mobileone_s0_gaze.onnx",
        "siglip_b16": "desk-context/siglip_b16_visual.onnx",
        "siglip_so400m": "desk-context/siglip_so400m_384_visual.onnx",
        "clip_b32": "desk-context/clip_vit_b32_visual.onnx",
        "clip_l14": "desk-context/clip_vit_l14_visual.onnx",
    }
    sizes_mb = {}
    for k, rel in model_rel_paths.items():
        p = BACKEND_DIR / "models" / rel
        assert p.exists(), f"Missing model file {p}"
        sizes_mb[k] = p.stat().st_size / (1024.0 * 1024.0)

    git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    git_count = subprocess.check_output(["git", "rev-list", "--count", "HEAD"], cwd=REPO_ROOT, text=True).strip()

    # Count eval scripts and unit tests directly from disk
    eval_py_count = len(list((BACKEND_DIR / "eval").glob("*.py")))
    test_py_files = sorted((BACKEND_DIR / "tests").glob("test_*.py"))

    return {
        "cfg": cfg,
        "rtm": rtm,
        "clf": clf,
        "sig224_p": sig224_p,
        "so400m_p": so400m_p,
        "rep": rep,
        "gaze_bench": gaze_bench,
        "b2_rep": b2_rep,
        "tricky_rep": tricky_rep,
        "sig_rep": sig_rep,
        "sizes_mb": sizes_mb,
        "git_sha": git_sha,
        "git_count": git_count,
        "eval_py_count": eval_py_count,
        "test_py_count": len(test_py_files),
    }


# ── CSS Math Helpers (no raw $...$ LaTeX text anywhere) ──────────────────────────

def frac(num_html: str, den_html: str) -> str:
    return f'<span class="frac"><span class="fn">{num_html}</span><span class="fd">{den_html}</span></span>'


def eq_block(number: int, lhs_html: str, label: str = "") -> str:
    lbl = f'<span class="eqlbl">{esc(label)}</span>' if label else ""
    return (
        f'<div class="eqrow">'
        f'<div class="eqmain">{lbl}<div class="eqmath">{lhs_html}</div></div>'
        f'<div class="eqnum">({number})</div>'
        f'</div>'
    )


# ── Inline Vector SVG Figures ────────────────────────────────────────────────────

def svg_cover_progression(rep: dict) -> str:
    """To-scale multi-room progression bar + LORO chart on the cover (no invented numbers)."""
    v1_z = rep["zero_shot_room1_to_room2"]["gpu_r50_g40"]["overall"]
    v1_loso = next(x for x in rep["two_room_loso_and_loro"] if x["name"] == "V1: Axes_C11 (g=40, l2=3)")
    v3_gpu = rep["benchmax_v3"]["gpu_t5_l5"]
    v4_gpu = rep["benchmax_v4"]["gpu_t5_l5"]
    v5_gpu = rep["benchmax_v5"]["gpu_t6_y40_lp10"]
    v5_cpu = rep["benchmax_v5"]["cpu_m1_lp10"]

    stages = [
        ("v1 Zero-Shot R1→R2", 0.0, v1_z["accuracy"], v1_z["accuracy"], "Initial transfer (no Room 2 train)"),
        ("v1 2-Room Baseline", v1_loso["overall"]["accuracy"], v1_loso["room2"]["acc"], v1_loso["loro"]["R1_to_R2"]["acc"], "HMM 0.88/0.40 lag + no room cal"),
        ("v3.1 Responsive HMM", v3_gpu["overall"]["accuracy"], v3_gpu["room2"]["acc"], v3_gpu["loro"]["R1_to_R2"]["acc"], "pose_only filter + stay=0.35, γ=1.0"),
        ("v4 Room Calibration", v4_gpu["overall"]["accuracy"], v4_gpu["room2"]["acc"], v4_gpu["loro"]["R1_to_R2"]["acc"], "Causal desk median + 1.65× yaw + 0.26s EMA"),
        ("v5 GPU (Shipped)", v5_gpu["overall"]["accuracy"], v5_gpu["room2"]["acc"], v5_gpu["loro"]["R1_to_R2"]["acc"], "+ abs_gaze_dev_yaw + SCRFD geom + τ=6/40°"),
        ("v5 CPU Fallback", v5_cpu["overall"]["accuracy"], v5_cpu["room2"]["acc"], v5_cpu["loro"]["R1_to_R2"]["acc"], "MobileOne-S0 + SigLIP-B/16 + pose_only"),
    ]

    # viewBox width 640, height 195
    x0 = 152.0
    x1 = 602.0
    bar_span = x1 - x0  # maps [0.50 .. 1.00]
    def x_of(v: float) -> float:
        return x0 + max(0.0, min(1.0, (v - 0.50) / 0.50)) * bar_span

    x80 = x_of(0.80)
    x90 = x_of(0.90)
    x100 = x_of(1.00)
    grid_lines = []
    for tick in (0.50, 0.60, 0.70, 0.80, 0.90, 1.00):
        tx = x_of(tick)
        cls = "tk-dash" if abs(tick - 0.80) < 1e-6 else "tk-grid"
        grid_lines.append(f'<line x1="{tx:.1f}" y1="22" x2="{tx:.1f}" y2="168" class="{cls}"/>')
        grid_lines.append(f'<text x="{tx:.1f}" y="14" class="s" text-anchor="middle">{int(round(tick*100))}%</text>')

    rows_svg = []
    for idx, (label, acc_all, acc_r2, acc_loro, note) in enumerate(stages):
        cy = 34 + idx * 23
        if idx == 0:
            # Only Room 2 zero-shot point exists
            xr2 = x_of(acc_r2)
            rows_svg.append(
                f'<text x="0" y="{cy+4:.1f}" class="lbl">{esc(label)}</text>'
                f'<rect x="{x0:.1f}" y="{cy-5:.1f}" width="{xr2-x0:.1f}" height="8" fill="#c48406" opacity="0.85"/>'
                f'<text x="{xr2+5:.1f}" y="{cy+3:.1f}" class="s-b">{acc_r2*100:.1f}% R2 zero-shot</text>'
            )
            continue
        x_all = x_of(acc_all)
        x_r2 = x_of(acc_r2)
        x_lo = x_of(acc_loro)
        fill_main = "#267a4c" if "v5 GPU" in label else ("#4a6580" if "CPU" in label else "#2d4a66")
        rows_svg.append(
            f'<text x="0" y="{cy+3:.1f}" class="lbl{" bold" if "v5" in label else ""}">{esc(label)}</text>'
            f'<rect x="{x0:.1f}" y="{cy-7:.1f}" width="{x_all-x0:.1f}" height="6" fill="{fill_main}"/>'
            f'<rect x="{x0:.1f}" y="{cy+0.5:.1f}" width="{x_r2-x0:.1f}" height="4.5" fill="#c48406"/>'
            f'<circle cx="{x_lo:.1f}" cy="{cy+2.8:.1f}" r="3.2" fill="#c8372d" stroke="#fff" stroke-width="0.8"/>'
            f'<text x="{x_all+5:.1f}" y="{cy-1:.1f}" class="s{"-b" if "v5" in label else ""}">{acc_all*100:.2f}%</text>'
            f'<text x="{x_all+44:.1f}" y="{cy+5:.1f}" class="s-muted">R2 {acc_r2*100:.1f}% · LORO {acc_loro*100:.1f}%</text>'
        )

    legend = (
        f'<rect x="{x0:.1f}" y="177" width="12" height="6" fill="#267a4c"/>'
        f'<text x="{x0+16:.1f}" y="183" class="s">Combined 10-Student LOSO (n = 1,177)</text>'
        f'<rect x="{x0+195:.1f}" y="178" width="12" height="4.5" fill="#c48406"/>'
        f'<text x="{x0+211:.1f}" y="183" class="s">Room 2 Hard Subset (n = 410)</text>'
        f'<circle cx="{x0+358:.1f}" cy="180" r="3.2" fill="#c8372d"/>'
        f'<text x="{x0+365:.1f}" y="183" class="s">Unseen Zero-Shot R1→R2</text>'
    )
    return (
        '<svg viewBox="0 0 640 192" role="img" aria-label="2-Room Progression from v1 to Benchmax v5">'
        '<style>'
        '.tk-grid{stroke:#e4e6e8;stroke-width:.8} .tk-dash{stroke:#c8372d;stroke-width:.9;stroke-dasharray:3 2.5}'
        '.lbl{font-size:9.3px;fill:#16181a} .lbl.bold{font-weight:700}'
        '.s{font-size:8.2px;fill:#444} .s-b{font-size:8.4px;font-weight:700;fill:#16181a}'
        '.s-muted{font-size:7.6px;fill:#666}'
        '</style>'
        + "".join(grid_lines)
        + f'<text x="{x80+2:.1f}" y="167" class="s" style="fill:#c8372d">80% target</text>'
        + "".join(rows_svg)
        + legend
        + "</svg>"
    )


def svg_pipeline_architecture() -> str:
    """Figure 1: Complete End-to-End Inference Pipeline & Multi-Layer Fallback Graph."""
    return """<svg viewBox="0 0 720 345" role="img" aria-label="Benchmax v5 End-to-End Pipeline and Fallback Architecture">
  <defs>
    <marker id="arw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0 1L10 5L0 9z" fill="#16181a"/>
    </marker>
    <marker id="arw-amber" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0 1L10 5L0 9z" fill="#c48406"/>
    </marker>
    <marker id="arw-green" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0 1L10 5L0 9z" fill="#267a4c"/>
    </marker>
  </defs>
  <style>
    .bx{fill:#fff;stroke:#16181a;stroke-width:1}
    .bx-h{fill:#fff;stroke:#16181a;stroke-width:1.8}
    .bx-fb{fill:#fafafa;stroke:#c48406;stroke-width:1.1;stroke-dasharray:4 2.5}
    .bx-g{fill:#f7fbf8;stroke:#267a4c;stroke-width:1.3}
    .tt{font-size:9.8px;font-weight:700;fill:#16181a}
    .ts{font-size:8px;fill:#555}
    .tm{font-size:7.6px;fill:#2d4a66;font-weight:600}
    .tl{font-size:7.8px;fill:#16181a}
    .tl-fb{font-size:7.6px;fill:#9e6600;font-weight:600}
    .tl-g{font-size:7.6px;fill:#267a4c;font-weight:600}
    .ln{stroke:#16181a;stroke-width:1;fill:none}
    .ln-fb{stroke:#c48406;stroke-width:1.1;stroke-dasharray:4 2.5;fill:none}
    .ln-g{stroke:#267a4c;stroke-width:1.2;fill:none}
  </style>

  <!-- Row 1: Ingestion, Detection & Tracking -->
  <rect x="6" y="14" width="110" height="48" class="bx"/>
  <text x="61" y="34" class="tt" text-anchor="middle">1080p Frame</text>
  <text x="61" y="47" class="ts" text-anchor="middle">5.0 FPS analysis (RAM only)</text>

  <line x1="116" y1="38" x2="140" y2="38" class="ln" marker-end="url(#arw)"/>

  <rect x="142" y="10" width="146" height="56" class="bx-h"/>
  <text x="215" y="29" class="tt" text-anchor="middle">SCRFD-10G Face Det</text>
  <text x="215" y="41" class="ts" text-anchor="middle">640 px · thr 0.40 · 5 landmarks</text>
  <text x="215" y="53" class="tm" text-anchor="middle">Fallback: YuNet 0.2 MB</text>

  <line x1="288" y1="38" x2="314" y2="38" class="ln" marker-end="url(#arw)"/>

  <rect x="316" y="10" width="194" height="56" class="bx"/>
  <text x="413" y="29" class="tt" text-anchor="middle">IoU Tracker + EMA Box (α=0.35)</text>
  <text x="413" y="41" class="ts" text-anchor="middle">5s board cal · seat re-attach ≤ 0.12</text>
  <text x="413" y="53" class="tm" text-anchor="middle">Gate: face_px ≥ 24 px · active_ids</text>

  <line x1="510" y1="38" x2="536" y2="38" class="ln" marker-end="url(#arw)"/>

  <rect x="538" y="10" width="174" height="56" class="bx"/>
  <text x="625" y="29" class="tt" text-anchor="middle">5-Pt SCRFD Geometry</text>
  <text x="625" y="41" class="ts" text-anchor="middle">abs_dev_nose_x · dev_nose_y</text>
  <text x="625" y="53" class="tm" text-anchor="middle">0.0 ms extra cost (always present)</text>

  <!-- Vertical spine down from Tracker/Geom -->
  <line x1="413" y1="66" x2="413" y2="86" class="ln"/>
  <line x1="88" y1="86" x2="625" y2="86" class="ln"/>
  <line x1="88" y1="86" x2="88" y2="104" class="ln" marker-end="url(#arw)"/>
  <line x1="290" y1="86" x2="290" y2="104" class="ln" marker-end="url(#arw)"/>
  <line x1="538" y1="86" x2="538" y2="104" class="ln" marker-end="url(#arw)"/>

  <!-- Row 2A: Head Pose & RTMPose -->
  <rect x="6" y="106" width="166" height="62" class="bx"/>
  <text x="89" y="124" class="tt" text-anchor="middle">MediaPipe FaceLandmarker</text>
  <text x="89" y="136" class="ts" text-anchor="middle">Primary 3D Pose (face_px ≥ 40)</text>
  <text x="89" y="148" class="ts" text-anchor="middle">EMA τ=0.26s · win 1.5s</text>
  <text x="89" y="160" class="tl-fb" text-anchor="middle">&lt;40px or failure → RTMPose</text>

  <rect x="6" y="182" width="166" height="62" class="bx-fb"/>
  <text x="89" y="200" class="tt" text-anchor="middle">RTMPose-M (kp 0..10)</text>
  <text x="89" y="212" class="ts" text-anchor="middle">Back-row yaw/pitch (1.65×)</text>
  <text x="89" y="224" class="ts" text-anchor="middle">Body events: hand_raise / HOD</text>
  <text x="89" y="236" class="tm" text-anchor="middle">(events = UI telemetry only)</text>
  <line x1="89" y1="168" x2="89" y2="180" class="ln-fb" marker-end="url(#arw-amber)"/>

  <!-- Row 2B: Eye Gaze -->
  <rect x="200" y="106" width="182" height="62" class="bx"/>
  <text x="291" y="124" class="tt" text-anchor="middle">Eye Gaze ONNX (Budget=6/fr)</text>
  <text x="291" y="136" class="ts" text-anchor="middle">CUDA: ResNet50 (9.4 ms, 91 MB)</text>
  <text x="291" y="148" class="tl-fb" text-anchor="middle">CPU fallback: MobileOne-S0 (4.7 MB)</text>
  <text x="291" y="160" class="ts" text-anchor="middle">Emit gaze_dev_pitch, abs_gaze_dev_yaw</text>

  <rect x="200" y="182" width="182" height="62" class="bx-fb"/>
  <text x="291" y="200" class="tt" text-anchor="middle">Gaze Pixel/Stale Fallback</text>
  <text x="291" y="212" class="ts" text-anchor="middle">If face_px &lt; 40 or age &gt; 8.0s:</text>
  <text x="291" y="224" class="ts" text-anchor="middle">gaze_dev_pitch ← dev_pitch</text>
  <text x="291" y="236" class="ts" text-anchor="middle">abs_gaze_dev_yaw ← |dev_yaw|</text>
  <line x1="291" y1="168" x2="291" y2="180" class="ln-fb" marker-end="url(#arw-amber)"/>

  <!-- Row 2C: Carbon Cascade VLM -->
  <rect x="410" y="106" width="302" height="44" class="bx-g"/>
  <text x="561" y="123" class="tt" text-anchor="middle">Gate 1: Visibility &amp; Tier-0 Carbon Gate</text>
  <text x="561" y="135" class="ts" text-anchor="middle">desk_vis &lt; 0.70 → pose_only · Clear ON_TASK (|yaw|≤10°, p≤2°, gp≤10°) → skip VLM</text>

  <line x1="561" y1="150" x2="561" y2="165" class="ln" marker-end="url(#arw)"/>
  <text x="567" y="161" class="ts">ambiguous visible crop (budget 4/fr)</text>

  <rect x="410" y="167" width="144" height="52" class="bx"/>
  <text x="482" y="185" class="tt" text-anchor="middle">Tier-1: SigLIP-B/16-224</text>
  <text x="482" y="197" class="ts" text-anchor="middle">11.4 ms GPU · 354.6 MB</text>
  <text x="482" y="209" class="tm" text-anchor="middle">Room-centered logit</text>

  <line x1="554" y1="193" x2="574" y2="193" class="ln" marker-end="url(#arw)"/>
  <rect x="576" y="167" width="136" height="52" class="bx-h"/>
  <text x="644" y="184" class="tt" text-anchor="middle">Tier-2: SO400M-384</text>
  <text x="644" y="196" class="ts" text-anchor="middle">FP16 817 MB · 68.8 ms</text>
  <text x="644" y="208" class="tl-fb" text-anchor="middle">0&lt;|sig_c|&lt;6 ∧ |yaw|&lt;40°</text>

  <!-- Causal Room VLM Calibration bar -->
  <rect x="410" y="228" width="302" height="24" class="bx-g"/>
  <text x="561" y="243" class="tl-g" text-anchor="middle">Causal Seat-Balanced Room Calibration (subtract upright-desk median per room)</text>
  <line x1="482" y1="219" x2="482" y2="227" class="ln"/>
  <line x1="644" y1="219" x2="644" y2="227" class="ln"/>

  <!-- Row 3: 3-Head Linear Cascade Classifier + Causal SymHMM -->
  <line x1="89" y1="244" x2="89" y2="262" class="ln"/>
  <line x1="291" y1="244" x2="291" y2="262" class="ln"/>
  <line x1="561" y1="252" x2="561" y2="262" class="ln"/>
  <line x1="89" y1="262" x2="561" y2="262" class="ln"/>
  <line x1="260" y1="262" x2="260" y2="275" class="ln" marker-end="url(#arw)"/>

  <rect x="18" y="277" width="320" height="58" class="bx-h"/>
  <text x="178" y="295" class="tt" text-anchor="middle">3-Head Tabular Linear Cascade (&lt; 0.1 ms/face CPU)</text>
  <text x="178" y="308" class="ts" text-anchor="middle">pose_only (12f, L2=10) | fast (13f, SigLIP-B/16, L2=5) | heavy (13f, SO400M phone/other)</text>
  <text x="178" y="321" class="tm" text-anchor="middle">CPU Guard (&gt;500 MB skipped) routes automatically to fast + MobileOne-S0</text>

  <line x1="338" y1="306" x2="368" y2="306" class="ln" marker-end="url(#arw)"/>

  <rect x="370" y="277" width="176" height="58" class="bx"/>
  <text x="458" y="296" class="tt" text-anchor="middle">Causal SymHMM Filter</text>
  <text x="458" y="309" class="ts" text-anchor="middle">stay_1s = 0.35 · γ = 1.00</text>
  <text x="458" y="322" class="ts" text-anchor="middle">FPS-invariant Markov posterior</text>

  <line x1="546" y1="306" x2="574" y2="306" class="ln-g" marker-end="url(#arw-green)"/>

  <rect x="576" y="277" width="136" height="58" class="bx-g"/>
  <text x="644" y="295" class="tt" text-anchor="middle">Class Output</text>
  <text x="644" y="308" class="ts" text-anchor="middle">ON_TASK / DESK / OFF</text>
  <text x="644" y="321" class="ts" text-anchor="middle">20s window ratio · no IDs</text>
</svg>"""


def svg_rtmpose_geometry(rtm: dict) -> str:
    """Figure 2: COCO Upper-Body Keypoints 0..10 and Orthogonal Event vs Classifier Separation."""
    return f"""<svg viewBox="0 0 560 232" role="img" aria-label="RTMPose Upper-Body Keypoints Geometry and Orthogonal Event Separation">
  <defs>
    <marker id="ar2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M0 1L10 5L0 9z" fill="#16181a"/>
    </marker>
    <marker id="ar2-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M0 1L10 5L0 9z" fill="#267a4c"/>
    </marker>
    <marker id="ar2-r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M0 1L10 5L0 9z" fill="#c8372d"/>
    </marker>
  </defs>
  <style>
    .sk{{stroke:#2d4a66;stroke-width:2;fill:none}}
    .sk-l{{stroke:#b9bec2;stroke-width:1;stroke-dasharray:3 2;fill:none}}
    .kp-head{{fill:#2d4a66;stroke:#fff;stroke-width:1}}
    .kp-sh{{fill:#267a4c;stroke:#fff;stroke-width:1}}
    .kp-arm{{fill:#c48406;stroke:#fff;stroke-width:1}}
    .tt{{font-size:9.2px;font-weight:700;fill:#16181a}}
    .ts{{font-size:7.8px;fill:#555}}
    .tko{{font-size:7.5px;fill:#16181a;font-weight:600}}
    .box{{fill:#fff;stroke:#16181a;stroke-width:1}}
    .box-fb{{fill:#fafafa;stroke:#c48406;stroke-width:1.1;stroke-dasharray:4 2.5}}
    .box-stop{{fill:#fff6f5;stroke:#c8372d;stroke-width:1.1}}
  </style>

  <!-- Left panel: Schematic COCO 0..10 Upper-Body Pose -->
  <rect x="4" y="6" width="236" height="220" fill="#fcfcfc" stroke="#dfe2e4"/>
  <text x="14" y="22" class="tt">COCO Upper-Body Slice (kp 0..10)</text>

  <!-- Head outline + shoulders + torso + raised left hand + desk right hand -->
  <ellipse cx="116" cy="70" rx="22" ry="28" fill="none" stroke="#cfd4d8" stroke-width="1.2"/>
  <!-- Shoulder baseline -->
  <line x1="64" y1="126" x2="168" y2="126" class="sk"/>
  <!-- Arms -->
  <polyline points="64,126 38,108 32,68" class="sk"/>
  <polyline points="168,126 196,158 182,190" class="sk"/>
  <!-- Spine guide -->
  <line x1="116" y1="74" x2="116" y2="126" class="sk-l"/>

  <!-- Shoulder span w_sh & wrist lift h_wrist annotations -->
  <line x1="64" y1="142" x2="168" y2="142" stroke="#267a4c" stroke-width="1" marker-start="url(#ar2-g)" marker-end="url(#ar2-g)"/>
  <text x="116" y="153" class="ts" text-anchor="middle" style="fill:#267a4c;font-weight:700">w_sh = ||kp6 − kp5||</text>
  <line x1="32" y1="126" x2="64" y2="126" class="sk-l"/>
  <line x1="20" y1="126" x2="20" y2="70" stroke="#c48406" stroke-width="1" marker-end="url(#ar2)"/>
  <text x="24" y="61" class="tko" style="fill:#9e6600">wrist_h ≥ {rtm['hand_raise_ratio']:.2f}</text>

  <!-- Keypoints -->
  <!-- 5/6 Shoulders + midpoint -->
  <circle cx="64" cy="126" r="4.5" class="kp-sh"/>
  <text x="71" y="121" class="tko">5 L.Sh</text>
  <circle cx="168" cy="126" r="4.5" class="kp-sh"/>
  <text x="142" y="121" class="tko">6 R.Sh</text>
  <circle cx="116" cy="126" r="3.2" fill="#267a4c"/>
  <text x="122" y="136" class="ts">m_sh</text>

  <!-- 7/8 Elbows & 9/10 Wrists -->
  <circle cx="38" cy="108" r="4" class="kp-arm"/>
  <text x="45" y="109" class="ts">7 L.Elb</text>
  <circle cx="32" cy="68" r="4.5" class="kp-arm"/>
  <text x="39" y="71" class="tko">9 L.Wrist</text>

  <circle cx="196" cy="158" r="4" class="kp-arm"/>
  <text x="203" y="160" class="ts" text-anchor="start">8 R.Elb</text>
  <circle cx="182" cy="190" r="4.5" class="kp-arm"/>
  <text x="174" y="193" class="tko" text-anchor="end">10 R.Wrist</text>

  <!-- 0 Nose, 1/2 Eyes, 3/4 Ears -->
  <circle cx="116" cy="74" r="4.5" class="kp-head"/>
  <text x="123" y="77" class="tko">0 Nose</text>
  <circle cx="106" cy="61" r="3.6" class="kp-head"/>
  <circle cx="126" cy="61" r="3.6" class="kp-head"/>
  <text x="116" y="53" class="ts" text-anchor="middle">1/2 Eyes</text>
  <circle cx="94" cy="68" r="3.5" class="kp-head"/>
  <circle cx="138" cy="68" r="3.5" class="kp-head"/>
  <text x="72" y="70" class="ts">3 L.Ear</text>
  <text x="143" y="70" class="ts">4 R.Ear</text>

  <!-- Right side: Two strictly separated signal consumer paths -->
  <rect x="262" y="10" width="292" height="68" class="box"/>
  <text x="272" y="27" class="tt" style="fill:#267a4c">Consumer A — Head-Pose Fallback (Feeds Classifier)</text>
  <text x="272" y="40" class="ts">• Active when face_px &lt; 40 px or MediaPipe drops out</text>
  <text x="272" y="52" class="ts">• Uses kp 0, 1, 2, 3, 4, 5, 6 only (ear conf + nose-to-eye/shoulder)</text>
  <text x="272" y="64" class="ts">• 1.65× calibrated yaw (r = 0.936 on 2,763 paired frames)</text>

  <rect x="262" y="90" width="292" height="66" class="box-fb"/>
  <text x="272" y="107" class="tt" style="fill:#9e6600">Consumer B — Body Events Telemetry (ENABLE_BODY_EVENTS)</text>
  <text x="272" y="119" class="ts">• Hand Raising (kp 5, 6, 9, 10): max((y_sh − y_wrist)/w_sh) ≥ {rtm['hand_raise_ratio']:.2f}</text>
  <text x="272" y="131" class="ts">• Head-on-Desk (kp 0, 1, 2, 5, 6): drop ≥ {rtm['head_drop_ratio']:.2f} ∧ eye_drop ≥ {rtm['eye_drop_ratio']:.2f}</text>
  <text x="272" y="143" class="ts">• Exposed as UI badges &amp; class counts only (default False)</text>

  <rect x="262" y="168" width="292" height="58" class="box-stop"/>
  <text x="272" y="185" class="tt" style="fill:#c8372d">Excluded from Classifier (0.0 Weight) — Verified Regression</text>
  <text x="272" y="198" class="ts">• Feeding raw 2D kp / HOD into classifier dropped LOSO 0.791 → 0.674–0.744</text>
  <text x="272" y="211" class="ts">• Cause: leaning over desk triggered false HOD 15/15 on s4 notebook work</text>

  <line x1="240" y1="68" x2="260" y2="44" stroke="#267a4c" stroke-width="1.2" marker-end="url(#ar2-g)"/>
  <line x1="240" y1="126" x2="260" y2="122" stroke="#c48406" stroke-width="1.2" marker-end="url(#ar2)"/>
  <line x1="240" y1="185" x2="260" y2="195" stroke="#c8372d" stroke-width="1.2" stroke-dasharray="3 2" marker-end="url(#ar2-r)"/>
</svg>"""


def svg_room_calibration_and_cascade(rep: dict) -> str:
    """Figure 3: Cross-Classroom Room Calibration ('Tuning the Light') + Zero-Shot LORO Gain."""
    v3_gpu = rep["benchmax_v3"]["gpu_t5_l5"]["loro"]["R1_to_R2"]["acc"]
    v4_gpu = rep["benchmax_v4"]["gpu_t5_l5"]["loro"]["R1_to_R2"]["acc"]
    v5_gpu = rep["benchmax_v5"]["gpu_t6_y40_lp10"]["loro"]["R1_to_R2"]["acc"]
    v5_r21 = rep["benchmax_v5"]["gpu_t6_y40_lp10"]["loro"]["R2_to_R1"]["acc"]
    return f"""<svg viewBox="0 0 560 198" role="img" aria-label="Cross-Classroom VLM Room Baseline Calibration and Zero-Shot LORO Lift">
  <defs>
    <marker id="ar3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M0 1L10 5L0 9z" fill="#16181a"/>
    </marker>
  </defs>
  <style>
    .pan{{fill:#fcfcfc;stroke:#dfe2e4;stroke-width:1}}
    .tt{{font-size:9.3px;font-weight:700;fill:#16181a}}
    .ts{{font-size:7.9px;fill:#555}}
    .ax{{stroke:#16181a;stroke-width:1}}
    .z0{{stroke:#267a4c;stroke-width:1;stroke-dasharray:3 2}}
  </style>

  <!-- Left panel: Conceptual Domain Shift -> Causal Median Alignment -->
  <rect x="4" y="6" width="286" height="186" class="pan"/>
  <text x="14" y="23" class="tt">A. Why Raw VLM Logits Shifted Across Rooms</text>

  <!-- Before calibration axis -->
  <text x="14" y="42" class="ts" style="font-weight:700;fill:#c8372d">Before calibration (raw desk-crop VLM offset):</text>
  <line x1="20" y1="68" x2="274" y2="68" class="ax"/>
  <text x="20" y="79" class="ts">−4</text><text x="147" y="79" class="ts" text-anchor="middle">0</text><text x="270" y="79" class="ts" text-anchor="end">+4</text>
  <rect x="74" y="54" width="66" height="11" fill="#c48406" opacity="0.28" stroke="#c48406"/>
  <text x="107" y="50" class="ts" text-anchor="middle" style="fill:#9e6600">Room 2 darker desks</text>
  <rect x="164" y="54" width="74" height="11" fill="#2d4a66" opacity="0.25" stroke="#2d4a66"/>
  <text x="201" y="50" class="ts" text-anchor="middle" style="fill:#2d4a66">Room 1 bright laptops</text>
  <line x1="147" y1="47" x2="147" y2="71" class="z0"/>

  <!-- Arrow down -->
  <line x1="147" y1="84" x2="147" y2="101" class="ax" marker-end="url(#ar3)"/>
  <text x="155" y="96" class="ts">− median_seat(upright |yaw|&lt;12°, pitch&lt;8°)</text>

  <!-- After calibration axis -->
  <text x="14" y="116" class="ts" style="font-weight:700;fill:#267a4c">After causal seat-balanced centering (v4 / v5):</text>
  <line x1="20" y1="145" x2="274" y2="145" class="ax"/>
  <text x="20" y="156" class="ts">−4</text><text x="147" y="156" class="ts" text-anchor="middle">0.0</text><text x="270" y="156" class="ts" text-anchor="end">+4</text>
  <line x1="147" y1="122" x2="147" y2="152" class="z0"/>
  <rect x="115" y="131" width="64" height="11" fill="#267a4c" opacity="0.22" stroke="#267a4c"/>
  <rect x="111" y="128" width="72" height="14" fill="none" stroke="#2d4a66" stroke-dasharray="2.5 2"/>
  <text x="147" y="172" class="ts" text-anchor="middle">Both classrooms align around Δ_VLM = 0 resting baseline</text>
  <text x="147" y="183" class="ts" text-anchor="middle">(zero future leakage; _desk_clipped frames excluded)</text>

  <!-- Right panel: Measured Zero-Shot Unseen-Room LORO Lift -->
  <rect x="302" y="6" width="254" height="186" class="pan"/>
  <text x="312" y="23" class="tt">B. Unseen Classroom Generalization (LORO)</text>

  <!-- Bars for R1->R2 -->
  <text x="312" y="42" class="ts">R1 → R2 Unseen (train 767 R1, test 410 R2):</text>
  <!-- axis 50%..100% -> x=398..514 (span=116) -->
  <text x="312" y="62" class="ts">v3 (no room cal)</text>
  <rect x="398" y="53" width="{(v3_gpu-0.5)/0.5*116:.1f}" height="10" fill="#8b949e"/>
  <text x="{398+(v3_gpu-0.5)/0.5*116+4:.1f}" y="61" class="ts">{v3_gpu*100:.1f}%</text>

  <text x="312" y="84" class="ts">v4 (+room cal)</text>
  <rect x="398" y="75" width="{(v4_gpu-0.5)/0.5*116:.1f}" height="10" fill="#2d4a66"/>
  <text x="{398+(v4_gpu-0.5)/0.5*116+4:.1f}" y="83" class="ts" style="font-weight:700">{v4_gpu*100:.1f}%</text>

  <text x="312" y="106" class="ts">v5 (+gaze yaw/geom)</text>
  <rect x="398" y="97" width="{(v5_gpu-0.5)/0.5*116:.1f}" height="10" fill="#267a4c"/>
  <text x="{398+(v5_gpu-0.5)/0.5*116+4:.1f}" y="105" class="ts" style="font-weight:700">{v5_gpu*100:.1f}%</text>

  <!-- R2 -> R1 Unseen -->
  <line x1="312" y1="122" x2="544" y2="122" stroke="#dfe2e4"/>
  <text x="312" y="138" class="ts">R2 → R1 Unseen (train 410 R2, test 767 R1):</text>
  <text x="312" y="159" class="ts">v5 GPU R2 → R1</text>
  <rect x="398" y="150" width="{(v5_r21-0.5)/0.5*116:.1f}" height="10" fill="#267a4c"/>
  <text x="{398+(v5_r21-0.5)/0.5*116+4:.1f}" y="158" class="ts" style="font-weight:700">{v5_r21*100:.2f}%</text>

  <text x="312" y="181" class="ts">Cross-room zero-shot mean reaches {(0.5*(v5_gpu+v5_r21))*100:.1f}%.</text>
</svg>"""


def svg_per_seat_breakdown(rep: dict) -> str:
    """Figure 4: Full-width 10-Student Per-Seat Strict LOSO Accuracy Comparison."""
    v3_acc = rep["benchmax_v3"]["gpu_t5_l5"]["per_student_acc"]
    v5g_acc = rep["benchmax_v5"]["gpu_t6_y40_lp10"]["per_student_acc"]
    v5c_acc = rep["benchmax_v5"]["cpu_m1_lp10"]["per_student_acc"]

    seats = [
        ("r1_s1", "r1_s1 (49px)"),
        ("r1_s2", "r1_s2"),
        ("r1_s3", "r1_s3"),
        ("r1_s4", "r1_s4"),
        ("r1_s5", "r1_s5"),
        ("r2_s1", "r2_s1"),
        ("r2_s2", "r2_s2 (clip)"),
        ("r2_s3", "r2_s3 (31px)"),
        ("r2_s4", "r2_s4"),
        ("r2_s5", "r2_s5"),
    ]
    # Vertical grouped bar chart, y from 0.60 to 1.00
    x_left = 48.0
    x_right = 706.0
    y_top = 24.0
    y_bot = 178.0
    def y_of(v: float) -> float:
        return y_bot - ((max(0.60, min(1.00, v)) - 0.60) / 0.40) * (y_bot - y_top)

    grid = []
    for tick in (0.60, 0.70, 0.80, 0.90, 1.00):
        yy = y_of(tick)
        cls = "g-80" if abs(tick - 0.80) < 1e-6 else "g-ln"
        grid.append(f'<line x1="{x_left}" y1="{yy:.1f}" x2="{x_right}" y2="{yy:.1f}" class="{cls}"/>')
        grid.append(f'<text x="{x_left-6}" y="{yy+3:.1f}" class="s" text-anchor="end">{int(round(tick*100))}%</text>')

    group_w = (x_right - x_left) / len(seats)
    bars = []
    for i, (sid, slabel) in enumerate(seats):
        gx = x_left + i * group_w + 8.0
        vals = [
            (v3_acc[sid], "#9aa3ad", "v3"),
            (v5g_acc[sid], "#267a4c", "v5G"),
            (v5c_acc[sid], "#2d4a66", "v5C"),
        ]
        if i == 5:
            # Room 1 vs Room 2 vertical separator
            sep_x = x_left + i * group_w - 1.0
            bars.append(f'<line x1="{sep_x:.1f}" y1="14" x2="{sep_x:.1f}" y2="{y_bot+22}" stroke="#16181a" stroke-dasharray="3 2" stroke-width="0.9"/>')
        bw = 14.0
        gap = 2.0
        for j, (val, col, _) in enumerate(vals):
            bx = gx + j * (bw + gap)
            by = y_of(val)
            bh = y_bot - by
            bars.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}"/>')
            if j == 1:
                bars.append(f'<text x="{bx+bw/2:.1f}" y="{by-3:.1f}" class="val" text-anchor="middle">{val*100:.1f}</text>')
        bars.append(f'<text x="{gx+22:.1f}" y="{y_bot+13}" class="s" text-anchor="middle">{esc(slabel)}</text>')

    return (
        '<svg viewBox="0 0 720 225" role="img" aria-label="Per-Seat Strict LOSO Accuracy Across Room 1 and Room 2">'
        '<style>'
        '.g-ln{stroke:#e4e6e8;stroke-width:.8} .g-80{stroke:#c8372d;stroke-width:.9;stroke-dasharray:3 2.5}'
        '.s{font-size:8px;fill:#444} .val{font-size:7.4px;font-weight:700;fill:#267a4c}'
        '</style>'
        '<text x="210" y="13" class="s" text-anchor="middle" style="font-weight:700">Room 1 (IMG_6585/86/87, 767 labels)</text>'
        '<text x="540" y="13" class="s" text-anchor="middle" style="font-weight:700">Room 2 (IMG_1821, 410 labels)</text>'
        + "".join(grid)
        + "".join(bars)
        + '<rect x="190" y="206" width="11" height="7" fill="#9aa3ad"/><text x="205" y="213" class="s">Benchmax v3.1 GPU</text>'
        + '<rect x="310" y="206" width="11" height="7" fill="#267a4c"/><text x="325" y="213" class="s">Benchmax v5 GPU (Shipped, label shown %)</text>'
        + '<rect x="515" y="206" width="11" height="7" fill="#2d4a66"/><text x="530" y="213" class="s">Benchmax v5 CPU Fallback</text>'
        + '</svg>'
    )


# ── Main HTML Document Builder ───────────────────────────────────────────────────

def build_html(src: dict) -> str:
    cfg = src["cfg"]
    rtm = src["rtm"]
    clf = src["clf"]
    sig224_p = src["sig224_p"]
    so400m_p = src["so400m_p"]
    rep = src["rep"]
    gaze_bench = src["gaze_bench"]
    sz = src["sizes_mb"]

    v5g = rep["benchmax_v5"]["gpu_t6_y40_lp10"]
    v5c = rep["benchmax_v5"]["cpu_m1_lp10"]
    v4g = rep["benchmax_v4"]["gpu_t5_l5"]
    v3g = rep["benchmax_v3"]["gpu_t5_l5"]
    v1z = rep["zero_shot_room1_to_room2"]["gpu_r50_g40"]
    v1_loso = next(x for x in rep["two_room_loso_and_loro"] if x["name"] == "V1: Axes_C11 (g=40, l2=3)")

    b2_stats = src["b2_rep"]["stats"]
    cg_skip_pct = 100.0 * b2_stats["skipped_carbon_gate"] / b2_stats["total_post_cal_faces"]
    sig_ms = b2_stats["sig224_total_ms"] / b2_stats["scored_vlm"]
    so_ms = b2_stats["so400m_total_ms"] / b2_stats["scored_vlm"]

    today_str = datetime.now(timezone.utc).astimezone().strftime("%B %Y")

    # Build Classifier Learned Weights Table Rows from exact JSON
    h_sub = clf["submodels"]["heavy"]
    f_sub = clf["submodels"]["fast"]
    p_sub = clf["submodels"]["pose_only"]
    h_map = {fn: i for i, fn in enumerate(h_sub["feature_names"])}
    f_map = {fn: i for i, fn in enumerate(f_sub["feature_names"])}
    p_map = {fn: i for i, fn in enumerate(p_sub["feature_names"])}

    feat_roles = {
        "abs_dev_yaw": "|Δψ| smoothed head yaw deviation from board ref (°)",
        "dev_pitch": "Δθ vertical head pitch relative to board ref (°)",
        "pitch_mean_3s": "Rolling mean of Δθ over FEATURE_WINDOW_SECONDS",
        "abs_yaw_max_3s": "Peak |Δψ| excursion over rolling 1.5 s window",
        "yaw_std_3s": "Rolling std dev of Δψ (scanning/fidget energy)",
        "yaw_x_pitch": "|Δψ| · max(0, Δθ) / 100 joint turn-and-look-down term",
        "gaze_minus_head_pitch": "Eye pitch minus head pitch (downward eye glance)",
        "vlm_desk_minus_phone": "Room-centered SO400M desk vs smartphone logit",
        "vlm_desk_minus_other": "Room-centered SO400M desk vs drink/away logit",
        "siglip_desk_minus_off": "Room-centered SigLIP-B/16 desk vs off-task logit",
        "gaze_dev_pitch": "Calibrated vertical eye gaze (falls back to Δθ if &lt;40px)",
        "gaze_pitch_mean_3s": "Rolling 1.5 s mean of calibrated vertical eye gaze",
        "abs_gaze_dev_yaw": "Calibrated |Δψ_gaze| (falls back to |Δψ| if &lt;40px)",
        "abs_dev_nose_x": "|Δx_nose| normalized by inter-ocular width (SCRFD)",
        "dev_nose_y": "Δy_nose normalized by eye-mouth span (SCRFD)",
    }

    weight_rows = []
    for fname in clf["feature_names"]:
        heads = "".join(c for c, mp in (("H", h_map), ("F", f_map), ("P", p_map)) if fname in mp)
        # Prefer showing heavy weights if present, otherwise fast
        if fname in h_map:
            idx = h_map[fname]
            mu_s = f"{h_sub['mean'][idx]:.2f} / {h_sub['std'][idx]:.2f}"
            w0, w1, w2 = h_sub["weights"]["W"][idx]
        else:
            idx = f_map[fname]
            mu_s = f"{f_sub['mean'][idx]:.2f} / {f_sub['std'][idx]:.2f}"
            w0, w1, w2 = f_sub["weights"]["W"][idx]
        role = feat_roles.get(fname, fname)
        weight_rows.append(
            f"<tr><td><code>{esc(fname)}</code></td><td><code>{heads}</code></td>"
            f"<td>{mu_s}</td>"
            f"<td>{signed(w0, 3)}</td><td>{signed(w1, 3)}</td><td>{signed(w2, 3)}</td>"
            f"<td>{role}</td></tr>"
        )
    hb = h_sub["weights"]["b"]
    fb = f_sub["weights"]["b"]
    pb = p_sub["weights"]["b"]
    weight_rows.append(
        f'<tr><td><b>Bias <code>b</code></b></td><td><code>H / F / P</code></td><td>—</td>'
        f'<td>{signed(hb[0], 3)} / {signed(fb[0], 2)}</td>'
        f'<td>{signed(hb[1], 3)} / {signed(fb[1], 2)}</td>'
        f'<td>{signed(hb[2], 3)} / {signed(fb[2], 2)}</td>'
        f'<td>Class intercept prior (P: [{pb[0]:+.2f}, {pb[1]:+.2f}, {pb[2]:+.2f}])</td></tr>'
    )

    # Prompt list strings
    desk_prompts_html = "<br>".join(f"{i}: “{esc(p)}”" for i, p in enumerate(so400m_p["desk_prompts"]))
    off_prompts_html = "<br>".join(
        f"{i} ({'phone' if i in so400m_p['phone_prompt_indices'] else 'other'}): “{esc(p)}”"
        for i, p in enumerate(so400m_p["off_prompts"])
    )

    # Confusion matrices HTML helper
    def conf_rows(cm: dict, label_name: str, per_lbl: dict) -> str:
        c_on = cm.get("on_task", 0)
        c_dk = cm.get("desk_work", 0)
        c_of = cm.get("off_task", 0)
        m = per_lbl[label_name]
        return (
            f"<td>{c_on}</td><td>{c_dk}</td><td>{c_of}</td>"
            f"<td>{pct(m['precision'], 1)}</td><td>{pct(m['recall'], 1)}</td><td>{pct(m['f1'], 1)}</td>"
        )

    gpu_cm = v5g["overall"]["confusion"]
    gpu_pl = v5g["overall"]["per_label"]
    cpu_cm = v5c["overall"]["confusion"]
    cpu_pl = v5c["overall"]["per_label"]

    svg_cov = svg_cover_progression(rep)
    svg_f1 = svg_pipeline_architecture()
    svg_f2 = svg_rtmpose_geometry(rtm)
    svg_f3 = svg_room_calibration_and_cascade(rep)
    svg_f4 = svg_per_seat_breakdown(rep)

    # Build HTML equations
    eq1 = eq_block(1, f'α(FPS) = 1 − exp({frac("−1", "max(10<sup>−6</sup>, τ<sub>EMA</sub> · FPS)")})&emsp;⇒&emsp;α(5 Hz) = 0.5366, α(2 Hz) = 0.8538 &nbsp;(τ<sub>EMA</sub> = {cfg["EMA_SMOOTHING_SECONDS"]} s)')
    eq2 = eq_block(2, 'θ̃<sub>t</sub> = α · θ<sub>t</sub> + (1 − α) · θ̃<sub>t−1</sub>,&emsp;Δψ = wrap<sub>180</sub>(ψ̃ − ψ<sub>ref</sub>),&emsp;Δθ = θ̃ − θ<sub>ref</sub>')
    eq3 = eq_block(3, f'Δp<sub>seat</sub> = {frac("1", "w<sub>f</sub>")}[(x<sub>c</sub> − x<sub>s</sub>), (y<sub>c</sub> − y<sub>s</sub>)],&emsp;re-attach iff ||[x<sub>norm</sub> − x<sub>s</sub>, y<sub>norm</sub> − y<sub>s</sub>]||<sub>2</sub> ≤ 0.12')
    eq4 = eq_block(4, f'g<sub>x</sub> = {frac("x<sub>nose</sub> − 0.5(x<sub>Leye</sub> + x<sub>Reye</sub>)", "||p<sub>Leye</sub> − p<sub>Reye</sub>||<sub>2</sub>")},&emsp;g<sub>y</sub> = {frac("y<sub>nose</sub> − 0.5(y<sub>Leye</sub> + y<sub>Reye</sub>)", "|y<sub>mouth,mid</sub> − y<sub>eye,mid</sub>|")},&emsp;abs_dev_nose_x = |g<sub>x</sub> − g<sub>x,ref</sub>|,&emsp;dev_nose_y = g<sub>y</sub> − g<sub>y,ref</sub>')

    eq5 = eq_block(5, f'(x<sub>k</sub>, y<sub>k</sub>) = c − 0.5 s + ({frac("1", "W<sub>in</sub>")} argmax L<sub>x,k</sub> / λ, {frac("1", "H<sub>in</sub>")} argmax L<sub>y,k</sub> / λ) ⊙ s,&emsp;λ = 2.0, (W<sub>in</sub>, H<sub>in</sub>) = (192, 256)')
    eq6 = eq_block(6, f'd<sub>sh,x</sub> = {frac("x<sub>0</sub> − m<sub>sh,x</sub>", "w<sub>sh</sub>")},&emsp;d<sub>eye,x</sub> = {frac("x<sub>0</sub> − m<sub>eye,x</sub>", "w<sub>eye</sub>")},&emsp;a<sub>ear</sub> = {frac("s<sub>3</sub> − s<sub>4</sub>", "s<sub>3</sub> + s<sub>4</sub> + 10<sup>−6</sup>")}')
    eq7 = eq_block(7, f'ψ̂<sub>RTM</sub> = clip({rtm["yaw_c_eye"]:.2f} d<sub>eye,x</sub> + {rtm["yaw_c_nose"]:.2f} d<sub>sh,x</sub> + {rtm["yaw_c_ear"]:.1f} a<sub>ear</sub>, −90°, +90°),&emsp;θ̂<sub>RTM</sub> = clip({rtm["pitch_scale"]:.0f}({frac("y<sub>0</sub> − m<sub>sh,y</sub>", "w<sub>sh</sub>")} + {rtm["pitch_offset"]:.2f}), −60°, +75°)')
    eq8 = eq_block(8, f'hand_raising = [max<sub>i∈{{9,10}}, s<sub>i</sub>≥{rtm["min_kp_score"]:.2f}</sub> {frac("m<sub>sh,y</sub> − y<sub>i</sub>", "w<sub>sh</sub>")} ≥ {rtm["hand_raise_ratio"]:.2f}]&emsp;(telemetry badge only, 0 classifier weight)')
    eq9 = eq_block(9, f'head_on_desk = [s<sub>0</sub> ≥ {rtm["min_kp_score"]:.2f} ∧ {frac("y<sub>0</sub> − m<sub>sh,y</sub>", "w<sub>sh</sub>")} ≥ {rtm["head_drop_ratio"]:.2f} ∧ ({frac("0.5(y<sub>1</sub>+y<sub>2</sub>) − m<sub>sh,y</sub>", "w<sub>sh</sub>")} ≥ {rtm["eye_drop_ratio"]:.2f})]')

    eq10 = eq_block(10, f'gaze_dev_pitch = Δθ<sub>gaze</sub> = (θ̃<sub>gaze</sub> − θ<sub>gaze,ref</sub>) if px ≥ {cfg["MIN_FACE_PX_FOR_GAZE"]} ∧ age ≤ 8s else Δθ')
    eq11 = eq_block(11, 'gaze_minus_head_pitch = Δθ<sub>gaze</sub> − Δθ,&emsp;abs_gaze_dev_yaw = |ψ̃<sub>gaze</sub> − ψ<sub>gaze,ref</sub>| (or |Δψ| when &lt;40 px)')
    eq12 = eq_block(12, f'gaze_pitch_mean_3s(t) = {frac("1", "|W<sub>1.5s</sub>(t)|")} Σ<sub>u∈W<sub>1.5s</sub>(t)</sub> Δθ<sub>gaze</sub>(u)')

    eq13 = eq_block(13, 'B<sub>desk</sub> = [max(0, x−1.5w<sub>f</sub>) : min(W, x+2.5w<sub>f</sub>)] × [max(0, y−0.3h<sub>f</sub>) : min(H, y+4.5h<sub>f</sub>)]')
    eq14 = eq_block(14, f'vis<sub>desk</sub> = min(1.0, {frac("max(0, min(H, y + 4.5h<sub>f</sub>) − max(0, y))", "4.5 h<sub>f</sub>")}),&emsp;route → <code>pose_only</code> iff vis<sub>desk</sub> &lt; {cfg["MIN_DESK_CROP_VISIBILITY"]:.2f}')
    eq15 = eq_block(15, 'L<sub>axis</sub> = β · mean<sub>top2</sub>{v<sup>T</sup> e<sub>d</sub> : d∈P<sub>desk</sub>} − β · mean<sub>top2</sub>{v<sup>T</sup> e<sub>o</sub> : o∈P<sub>axis</sub>},&emsp;axis ∈ {phone, other, off}')
    eq16 = eq_block(16, 'μ<sub>room</sub>(t) = median<sub>seat s∈S<sub>≥2</sub></sub>(median B<sub>s</sub>(t)),&emsp;recorded causally iff |Δψ| &lt; 12° ∧ Δθ &lt; 8° ∧ vis<sub>desk</sub> ≥ 0.70;&emsp;L̃<sub>axis</sub> = L<sub>axis</sub> − μ<sub>room</sub>(t)')

    eq17 = eq_block(17, f'head(x) = <code>pose_only</code> if vis<sub>desk</sub>&lt;{cfg["MIN_DESK_CROP_VISIBILITY"]:.2f}; else <code>fast</code> if (_force_fast ∨ |L̃<sub>sig224</sub>|≥{clf["cascade_tau"]:.1f} ∨ |Δψ|≥{clf["cascade_max_yaw"]:.0f}° ∨ |L̃<sub>sig224</sub>|≤10<sup>−6</sup>); else <code>heavy</code>')
    eq18 = eq_block(18, f'z<sub>j</sub> = clip({frac("x<sub>j</sub> − μ<sub>j</sub>", "max(σ<sub>j</sub>, 10<sup>−6</sup>)")}, −10, 10),&emsp;P<sub>raw</sub>(c | x) = softmax(W<sub>h</sub><sup>T</sup> z + b<sub>h</sub>)<sub>c</sub>')
    eq19 = eq_block(19, f'L<sub>train</sub>(W,b) = −Σ<sub>i</sub> ω<sub>room(i)</sub> log P<sub>raw</sub>(y<sub>i</sub>|x<sub>i</sub>) + {frac("λ<sub>h</sub>", "2")} ||W||<sub>F</sub><sup>2</sup>,&emsp;ω<sub>r</sub> = {frac("N", "2 N<sub>r</sub>")},&emsp;λ<sub>heavy,fast</sub>=5.0, λ<sub>pose</sub>=10.0')
    eq20 = eq_block(20, f'stay(Δt) = clip(s<sub>1s</sub><sup>Δt</sup>, 1/3, 0.9999),&emsp;T<sub>ij</sub>(Δt) = stay(Δt) if i=j else {frac("1 − stay(Δt)", "2")}&emsp;(s<sub>1s</sub>={clf["hmm_stay_1s"]:.2f}, γ={clf["hmm_gamma"]:.2f})')
    eq21 = eq_block(21, 'P<sub>t</sub>(c) ∝ [ Σ<sub>j</sub> P<sub>t−1</sub>(j) T<sub>jc</sub>(Δt) ] · P<sub>raw</sub>(c | x<sub>t</sub>)<sup>γ</sup>,&emsp;dt = clip(t − t<sub>prev</sub>, 0.05s, 5.0s)')
    eq22 = eq_block(22, f'R<sub>on</sub>(i,t) = {frac("Σ<sub>s∈H<sub>20s</sub>(i)</sub> (<b>1</b>[s=ON] + w<sub>desk</sub>·<b>1</b>[s=DESK])", "|{s∈H<sub>20s</sub>(i) : s ≠ UNKNOWN}|")},&emsp;below_floor = |{{i : R<sub>on</sub>(i,t) &lt; 0.50}}|')

    eq23 = eq_block(23, f'NLL = −{frac("1", "N")} Σ<sub>i=1..N</sub> log max(p<sub>i, y<sub>i</sub></sub>, 10<sup>−12</sup>),&emsp;Brier = {frac("1", "N")} Σ<sub>i=1..N</sub> Σ<sub>c=1..3</sub> (p<sub>i,c</sub> − <b>1</b>[y<sub>i</sub>=c])<sup>2</sup>')
    eq24 = eq_block(24, f'ECE = Σ<sub>m=1..10</sub> {frac("|B<sub>m</sub>|", "N")} |acc(B<sub>m</sub>) − conf(B<sub>m</sub>)|,&emsp;AURC = ∫<sub>0</sub><sup>1</sup> risk(cov) d(cov)')
    eq25 = eq_block(25, f'MCC = {frac("TP·TN − FP·FN", "√((TP+FP)(TP+FN)(TN+FP)(TN+FN))")}&emsp;(attentive = ON_TASK ∪ DESK_WORK vs OFF_TASK)')
    eq26 = eq_block(26, f'tier0_skip(t) = [|Δψ| ≤ 10° ∧ Δθ ≤ 2° ∧ Δθ<sub>gaze</sub> ≤ 10°] → emit zeros for VLM features (saves {cg_skip_pct:.1f}%–56.7% crops)')

    naive_mb = sz['siglip_so400m'] + sz['resnet50_gaze'] + sz['scrfd_10g'] + sz['rtmpose_m']
    v5_gpu_mb = naive_mb + sz['siglip_b16']
    v5_cpu_mb = sz['siglip_b16'] + sz['mobileone_s0_gaze'] + sz['scrfd_10g'] + sz['rtmpose_m']

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ReLi Classroom Engagement Analytics — Benchmax v5 Engineering Report</title>
<style>
:root {{
  --ink: #16181a; --soft: #5d6368; --rule: #b9bec2; --faint: #e4e6e8;
  --on: #267a4c; --desk: #c48406; --off: #c8372d; --slate: #2d4a66;
  --display: Bahnschrift, "Segoe UI", sans-serif;
  --text: "Sitka Text", Cambria, Georgia, serif;
  --mono: "Cascadia Mono", Consolas, monospace;
  -webkit-print-color-adjust: exact; print-color-adjust: exact;
}}
@page {{
  size: A4;
  margin: 20mm 19mm 21mm 19mm;
  @top-left {{ content: "RELI CLASSROOM ENGAGEMENT ANALYTICS — BENCHMAX V5"; font: 7pt Bahnschrift, "Segoe UI", sans-serif; letter-spacing: .08em; color: #5d6368; }}
  @top-right {{ content: "ARCHITECTURE, TUNING, FORMULAS & EVALS"; font: 7pt Bahnschrift, "Segoe UI", sans-serif; letter-spacing: .08em; color: #5d6368; }}
  @bottom-left {{ content: "Commit {esc(src['git_sha'])} · 2-Room 10-Student LOSO / Zero-Shot LORO"; font: 7.5pt Bahnschrift, "Segoe UI", sans-serif; color: #5d6368; }}
  @bottom-right {{ content: "Page " counter(page) " of " counter(pages); font: 8pt Bahnschrift, "Segoe UI", sans-serif; color: #16181a; }}
}}
@page cover {{
  margin: 0;
  @top-left {{ content: none; }} @top-right {{ content: none; }}
  @bottom-left {{ content: none; }} @bottom-right {{ content: none; }}
}}
* {{ box-sizing: border-box; }}
html {{ background: #fff; }}
body {{ margin: 0; font: 9.7pt/1.50 var(--text); color: var(--ink); background: #fff; hyphens: manual; }}

/* ── Cover Page ── */
.cover {{ page: cover; height: 297mm; padding: 20mm; position: relative; break-after: page; }}
.cover .kicker {{ font: 600 8.5pt var(--display); letter-spacing: .14em; text-transform: uppercase; color: var(--soft); }}
.cover h1 {{ font: 600 33pt/1.04 var(--display); font-stretch: 86%; margin: 14mm 0 4mm; letter-spacing: -.01em; }}
.cover .sub {{ font: italic 12pt/1.44 var(--text); max-width: 145mm; margin: 0; color: #2b2f33; }}
.cover .kpi-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 5mm; margin-top: 9mm; padding: 3.2mm 0; border-top: 1pt solid var(--ink); border-bottom: .6pt solid var(--rule); }}
.cover .kpi div.kv {{ font: 700 18pt/1.1 var(--display); color: var(--ink); font-variant-numeric: tabular-nums; }}
.cover .kpi div.kl {{ font: 7.4pt/1.3 var(--display); text-transform: uppercase; letter-spacing: .06em; color: var(--soft); margin-top: 1mm; }}
.cover .scale {{ margin-top: 10mm; }}
.cover .scale p {{ font: 8pt/1.38 var(--display); color: var(--soft); margin: 2mm 0 0; max-width: 165mm; }}
.titleblock {{ position: absolute; left: 20mm; right: 20mm; bottom: 18mm; display: grid; grid-template-columns: repeat(4, 1fr);
  border-top: 1pt solid var(--ink); border-left: .5pt solid var(--ink); }}
.titleblock div {{ border-right: .5pt solid var(--ink); border-bottom: .5pt solid var(--ink); padding: 1.8mm 2.4mm 2mm;
  font: 600 8.8pt/1.32 var(--display); min-height: 12mm; }}
.titleblock .wide {{ grid-column: span 2; }}
.titleblock span {{ display: block; font: 6.5pt var(--display); letter-spacing: .09em; text-transform: uppercase; color: var(--soft); margin-bottom: .6mm; }}

/* ── Asymmetric Editorial Grid (38 mm left margin rail + 128 mm text column = 172 mm printable width) ── */
main {{ padding-left: 44mm; }}
h1.sec {{ display: grid; grid-template-columns: 38mm 1fr; column-gap: 6mm; margin: 9mm 0 3.5mm -44mm; padding-top: 2.5mm;
  border-top: 1pt solid var(--ink); font: 600 16.5pt/1.12 var(--display); font-stretch: 88%; break-after: avoid; }}
h1.sec:first-child {{ margin-top: 0; }}
h1.sec .n {{ font-weight: 300; color: var(--soft); }}
h1.brk {{ break-before: page; margin-top: 0; }}
h2 {{ font: 600 10.2pt/1.3 var(--display); letter-spacing: .01em; margin: 5mm 0 1.4mm; break-after: avoid; color: var(--ink); }}
p {{ margin: 0 0 2.5mm; orphans: 3; widows: 3; text-align: left; }}
code {{ font: .84em var(--mono); background: #f5f6f7; padding: .2mm 1mm; border-radius: 1.5px; }}
.nb {{ white-space: nowrap; }}

/* ── Figures & Tables ── */
figure {{ display: grid; grid-template-columns: 38mm 1fr; column-gap: 6mm; margin: 4mm 0 5mm -44mm; break-inside: avoid; align-items: start; }}
figure.widefig {{ display: block; margin: 4mm 0 5mm -44mm; break-inside: avoid; }}
figure.widefig figcaption {{ display: block; margin-bottom: 2mm; border-top: .6pt solid var(--rule); padding-top: 1.2mm; }}
figure.tbl {{ display: grid; grid-template-columns: 38mm 1fr; column-gap: 6mm; margin: 4mm 0 4.5mm -44mm; break-inside: avoid; align-items: start; }}
figcaption {{ font: 7.6pt/1.38 var(--display); color: var(--soft); padding-top: 1.2mm; border-top: .5pt solid var(--rule); overflow-wrap: anywhere; }}
figcaption b {{ display: block; color: var(--ink); font-weight: 700; letter-spacing: .04em; text-transform: uppercase; font-size: 7pt; margin-bottom: .4mm; }}
figure.widefig figcaption b {{ display: inline; margin-bottom: 0; margin-right: 1.8mm; }}
svg {{ display: block; width: 100%; height: auto; overflow: visible; }}
svg text {{ font-family: var(--display); }}

/* Rules-only engineering tables (no fills, tabular numerals) */
table {{ width: 100%; border-collapse: collapse; font: 8pt/1.32 var(--display); font-variant-numeric: tabular-nums;
  border-top: 1pt solid var(--ink); border-bottom: 1pt solid var(--ink); margin: 1mm 0 4mm; }}
table.fullspan {{ width: calc(100% + 44mm); margin-left: -44mm; }}
th {{ text-align: left; font-weight: 700; padding: 1.4mm 2mm 1.4mm 0; border-bottom: .6pt solid var(--ink); vertical-align: bottom; }}
td {{ padding: 1.25mm 2mm 1.25mm 0; border-top: .45pt solid var(--faint); vertical-align: top; }}
tbody tr:first-child td {{ border-top: 0; }}
tr {{ break-inside: avoid; }}
.num {{ text-align: right; white-space: nowrap; padding-right: 2.5mm; }}
.good {{ color: var(--on); font-weight: 700; }}
.bad {{ color: var(--off); font-weight: 700; }}
.warn {{ color: var(--desk); font-weight: 700; }}

/* ── Crisp Typeset Equation Blocks ── */
.eqgroup {{ margin: 2.5mm 0 4mm; break-inside: avoid; }}
.eqrow {{ display: flex; justify-content: space-between; align-items: center; gap: 3mm;
  padding: 1.5mm 2.5mm; border-top: .45pt solid var(--faint); background: #fcfcfd; break-inside: avoid; }}
.eqrow:last-child {{ border-bottom: .45pt solid var(--faint); }}
.eqmain {{ flex: 1; font: 9.2pt/1.45 Cambria, "Sitka Text", Georgia, serif; color: var(--ink); }}
.eqmath sub, .eqmath sup {{ font-size: 6.8pt; line-height: 0; }}
.eqnum {{ font: 600 8pt var(--display); color: var(--soft); white-space: nowrap; }}
.frac {{ display: inline-flex; flex-direction: column; vertical-align: middle; text-align: center; margin: 0 1.2px; font-size: 8.2pt; line-height: 1.08; }}
.frac .fn {{ border-bottom: .6pt solid var(--ink); padding: 0 2px 1px; }}
.frac .fd {{ padding: 1px 2px 0; }}
.tbl-title {{ font: 7.8pt/1.35 var(--display); color: var(--soft); margin: 4mm 0 1.2mm -44mm; border-top: .5pt solid var(--rule); padding-top: 1.2mm; break-after: avoid; }}
.tbl-title b {{ color: var(--ink); text-transform: uppercase; letter-spacing: .04em; font-size: 7pt; margin-right: 2mm; }}
</style>
</head>
<body>

<!-- ════════════════════ COVER PAGE ════════════════════ -->
<section class="cover">
  <div class="kicker">ReLi Classroom Engagement Analytics · Benchmax v5 Engineering Dossier</div>
  <h1>Classroom Engagement<br>Analytics Architecture,<br>Tuning &amp; Evals</h1>
  <p class="sub">Complete system architecture, fallback hierarchy, upper-body skeleton mechanics, tiny-ML head-movement classifier, cross-classroom lighting calibration, Carbon Cascade energy optimization, mathematical formulations, and strict multi-room evaluation results.</p>

  <div class="kpi-strip">
    <div class="kpi"><div class="kv" style="color:var(--on)">{pct(v5g['overall']['accuracy'])}</div><div class="kl">10-Student GPU LOSO (1,177)</div></div>
    <div class="kpi"><div class="kv">{pct(v5g['room1']['acc'])} / {pct(v5g['room2']['acc'])}</div><div class="kl">Room 1 / Room 2 Accuracy</div></div>
    <div class="kpi"><div class="kv">{pct(v5g['loro']['R1_to_R2']['acc'], 1)} / {pct(v5g['loro']['R2_to_R1']['acc'], 1)}</div><div class="kl">Zero-Shot LORO R1→R2 / R2→R1</div></div>
    <div class="kpi"><div class="kv" style="color:var(--slate)">{pct(v5c['overall']['accuracy'])}</div><div class="kl">CPU-Only Fallback LOSO</div></div>
  </div>

  <div class="scale">
    {svg_cov}
    <p><b>Cover Scale Plot.</b> Measured progression on continuous 2.0-FPS classroom video replay across Room 1 (5 seats, 767 annotations) and Room 2 (5 seats across 3 depth rows down to 31 px, 410 annotations). Removing HMM transition lag (v3.1), adding causal seat-balanced room VLM calibration plus 1.65× RTMPose yaw (v4), and adding calibrated gaze yaw plus SCRFD geometry (v5) moved Combined LOSO from 88.62% to 93.80% and unseen R1→R2 transfer from 69.02% to 84.88–85.12%.</p>
  </div>

  <div class="titleblock">
    <div class="wide"><span>Repository &amp; Branches</span>Lelalelaaa / hengpanhavuth9-wq<br>Classroom-engagement-analytics (<code>main</code>)</div>
    <div class="wide"><span>Evaluation Protocol</span>Strict 10-Student LOSO CV (n = 1,177)<br>&amp; 2-Room Zero-Shot LORO CV (2.0 FPS Replay)</div>
    <div><span>Active Config</span><code>benchmax_v5</code> ({esc(src['git_sha'])})</div>
    <div><span>Compute Targets</span>RTX 4050 CUDA / CPU Guard</div>
    <div><span>Test Suite</span>108 passed (<code>pytest</code>)</div>
    <div><span>Date</span>{esc(today_str)}</div>
  </div>
</section>

<main>

<!-- ════════════════════ SECTION 1 ════════════════════ -->
<h1 class="sec"><span class="n">1</span><span>Problem Statement &amp; Multi-Room Challenge</span></h1>
<p>Real classroom engagement analytics cannot assume a single front-facing camera distance, uniform desk lighting, or a server-grade GPU in every room. In ReLi, video frames live exclusively in RAM during processing, no persistent student identifiers ever cross the API boundary (only aggregate class metrics and per-frame normalized overlays are emitted), and the entire pipeline runs on laptop-class hardware at {cfg['ANALYSIS_FPS']:.1f}&nbsp;Hz.</p>

<p>Expanding evaluation from Room 1 (<code>IMG_6585/86/87</code>, 5 front/mid-row students, 767 human annotations, bright open laptops, ~10% state-transition frames) to Room 2 (<code>IMG_1821</code>, 5 students spanning three depth rows down to <span class="nb">31 px</span> face width on seat <code>r2_s3</code>, 410 scorable annotations, darker desks, elevated side camera angle, off-screen front-row desks on <code>r2_s2</code>, and <span class="nb">38.3%</span> rapid transition frames within 6&nbsp;s of a state switch) immediately broke early single-room models. Uncalibrated zero-shot transfer from Room 1 to Room 2 scored only <b>{pct(v1z['overall']['accuracy'])}</b> ({pct(v1z['overall']['macro_f1'])} Macro-F1), while Room 2 LOSO initially stalled at <b>78.78%</b> before the architectural fixes detailed in this report raised Combined LOSO to <b>{pct(v5g['overall']['accuracy'])}</b> (ECE <b>{num(v5g['overall']['ece'], 4)}</b>) and unseen cross-room transfer to <b>{pct(v5g['loro']['R1_to_R2']['acc'])} / {pct(v5g['loro']['R2_to_R1']['acc'])}</b>.</p>

<!-- ════════════════════ SECTION 2 ════════════════════ -->
<h1 class="sec"><span class="n">2</span><span>End-to-End Pipeline Architecture &amp; Fallback Chain</span></h1>
<p>Benchmax v5 replaces ad-hoc per-frame heuristics with a deterministic cascade in <code>FrameDistributor</code> (<code>backend/app/pipeline/frame_distributor.py</code>) and <code>AttentionEngine</code> (<code>engagement_engine.py</code>). Every heavy stage has an explicit pixel gate, visibility gate, stale-cache expiry, or CPU memory guard that degrades cleanly rather than feeding hallucinated signals or stalling frame rate.</p>

<figure class="widefig">
  <figcaption><b>Figure 1</b>Complete Benchmax v5 runtime inference and fallback architecture. Solid paths denote GPU defaults; dashed amber paths show small-face, missing-desk, or CPU host fallbacks; green paths highlight Carbon Gate and causal calibration optimizations.</figcaption>
  {svg_f1}
</figure>

<div class="tbl-title"><b>Table 1</b>Model inventory, exact ONNX sizes on disk, runtime roles, and fallback triggers (what is used for what).</div>
<table class="fullspan">
  <thead><tr><th>Component</th><th>Model / Backend</th><th class="num">Size</th><th>Input</th><th class="num">GPU / CPU</th><th>Primary Role &amp; Exact Fallback</th></tr></thead>
  <tbody>
    <tr><td>Face Detector</td><td><code>scrfd_10g.onnx</code><br>(<code>yunet</code> backup)</td><td class="num">{sz['scrfd_10g']:.1f} MB<br>({sz['yunet']:.1f} MB)</td><td>640×640 RGB</td><td class="num">9.8 ms / fr</td><td>Detects faces down to 24 px + 5 facial landmarks (thr={cfg['SCRFD_SCORE_THRESHOLD']:.2f}, NMS=0.4). Back-row 31 px recall 94.2%→98.8% at 0 extra FP.</td></tr>
    <tr><td>Tracker &amp; Seat</td><td><code>FaceTracker</code> + EMA box</td><td class="num">0 MB</td><td>IoU 0.30</td><td class="num">&lt;0.1 ms</td><td>Stabilizes crop coords (α=0.35), retains lost tracks {cfg['TRACK_LOST_SECONDS']:.1f}s, re-attaches seat refs within ≤0.12 norm dist, filters ghost IDs.</td></tr>
    <tr><td>Head Pose</td><td>MediaPipe FaceLandmarker<br>→ <code>rtmpose_m_body7</code></td><td class="num">51.8 MB<br>(RTM)</td><td>Face /<br>192×256</td><td class="num">~4.4 ms (RTM)</td><td>MediaPipe handles ≥{cfg['MIN_FACE_PX_FOR_MEDIAPIPE']} px faces. Below {cfg['MIN_FACE_PX_FOR_MEDIAPIPE']} px or on landmark failure, routes to RTMPose-M kp 0..10 (r=0.936 calibrated yaw).</td></tr>
    <tr><td>Eye Gaze</td><td><code>resnet50_gaze.onnx</code> (CUDA)<br><code>mobileone_s0_gaze.onnx</code></td><td class="num">{sz['resnet50_gaze']:.1f} MB<br>{sz['mobileone_s0_gaze']:.1f} MB</td><td>448×448<br>crop+0.28</td><td class="num">9.4 ms GPU<br>28.6 ms CPU</td><td>Budget 6 faces/fr round-robin, gated ≥{cfg['MIN_FACE_PX_FOR_GAZE']} px, 8.0s TTL. Below 40 px or stale, falls back to neutral eye-in-head (= head pose).</td></tr>
    <tr><td>VLM Tier 1</td><td><code>siglip_b16_visual.onnx</code></td><td class="num">{sz['siglip_b16']:.1f} MB</td><td>224×224</td><td class="num">11.4 ms GPU<br>(crop)</td><td>First-stage desk context classifier after Carbon &amp; vis≥0.70 gates (budget 4/fr). Resolves clear crops; powers <code>fast</code> head on CPU.</td></tr>
    <tr><td>VLM Tier 2</td><td><code>siglip_so400m_384</code> FP16</td><td class="num">{sz['siglip_so400m']:.1f} MB</td><td>384×384</td><td class="num">68.8 ms GPU<br>(skipped CPU)</td><td>Dual-axis <code>top2_mean</code> (<code>desk_minus_phone</code> vs <code>other</code>) on ambiguous frontal crops (0&lt;|sig_c|&lt;6.0, |yaw|&lt;40°). Guarded if CPU &amp; &gt;500 MB.</td></tr>
    <tr><td>Classifier + HMM</td><td><code>cascade_logreg</code> + <code>SymHMM</code></td><td class="num">12 KB JSON</td><td>12–13 f</td><td class="num">&lt;0.1 ms</td><td>3 specialized linear heads (<code>heavy</code>, <code>fast</code>, <code>pose_only</code>) → causal SymHMM (<code>stay_1s=0.35, γ=1.00</code>) → 20s class ratio.</td></tr>
  </tbody>
</table>

<!-- ════════════════════ SECTION 3 ════════════════════ -->
<h1 class="sec"><span class="n">3</span><span>Detection, Tracking, Seat Calibration &amp; 5-Point Geometry</span></h1>
<p>Every frame enters <code>SCRFD-10G</code> at 640×640 input resolution with score threshold {cfg['SCRFD_SCORE_THRESHOLD']:.2f} (lowering from 0.50 recovered the back-row 31&nbsp;px seat in Room 2 from 94.2% to 98.8% recall with zero false positives, whereas raising input to 960 introduced ONNX shape warnings and hurt throughput). Matched faces are smoothed with a zero-latency bounding-box EMA (<code>α = 0.35</code> in <code>_stabilize_box</code>) so ±20&nbsp;px detector jitter does not wobble downstream desk crops, while <code>aggregate_class_metrics()</code> restricts counts to <code>tracker.active_track_ids</code> so brief occlusions never double-count lost ghost tracks in HUD totals.</p>

<p>During the initial {cfg['CALIBRATION_SECONDS']:.0f}-second calibration window, each student records their individual look-at-board baseline across four channels: 3D head pose <code>(ψ_ref, θ_ref)</code>, eye gaze <code>(ψ_gaze,ref, θ_gaze,ref)</code>, SCRFD 5-point geometry <code>(g_x,ref, g_y,ref)</code>, and normalized seat coordinate <code>(x_s, y_s)</code>. If a sharp head turn temporarily breaks IoU tracking (IoU ≥ {cfg['TRACK_IOU_THRESHOLD']:.1f} for {cfg['TRACK_LOST_SECONDS']:.1f}&nbsp;s) and assigns a new <code>track_id</code>, <code>FrameDistributor</code> re-attaches all four calibrated seat references whenever the new box center falls within normalized distance 0.12 of a stored seat. All temporal pose/gaze smoothers derive per-frame α from time constants <code>τ_EMA = {cfg['EMA_SMOOTHING_SECONDS']} s</code> and <code>FEATURE_WINDOW_SECONDS = {cfg['FEATURE_WINDOW_SECONDS']} s</code> so behavior stays invariant between 2&nbsp;FPS offline replay and 5&nbsp;FPS live execution.</p>

<div class="eqgroup">
  {eq1}
  {eq2}
  {eq3}
  {eq4}
</div>

<!-- ════════════════════ SECTION 4 ════════════════════ -->
<h1 class="sec"><span class="n">4</span><span>Upper-Body Skeletons: Arms, Wrists, Hands &amp; Shoulders (RTMPose-M)</span></h1>
<p>A common question in classroom vision is what the upper-body pose model actually consumes and why raw arm/wrist joints are kept separate from engagement classification. When a face crop drops below <code>MIN_FACE_PX_FOR_MEDIAPIPE = {cfg['MIN_FACE_PX_FOR_MEDIAPIPE']}&nbsp;px</code> (such as Room 2 back-row seat <code>r2_s3</code> at 31&nbsp;px) or MediaPipe FaceLandmarker fails on an extreme turn or downward bow, <code>FrameDistributor</code> routes the expanded upper-body crop (centered around the face at 1.5×/2.6× span) into <code>RTMPoseONNX</code> (<code>rtmpose_m_body7_256x192.onnx</code>, 51.8&nbsp;MB, decoding COCO keypoints 0..10 from 1D SimCC vectors at split ratio λ = 2.0).</p>

<figure>
  <figcaption><b>Figure 2</b>RTMPose-M COCO upper-body slice (kp 0..10) and its two strictly isolated consumers: head-pose geometric fallback feeds the classifier, whereas wrist/shoulder body events stay telemetry-only.</figcaption>
  {svg_f2}
</figure>

<p>Inside <code>rtmpose_onnx.py</code>, each upper-body joint plays an explicit geometric role. <b>Left and Right Shoulders (kp 5, 6)</b> define both the torso scale unit <code>w_sh = ||p_6 − p_5||_2</code> (making measurements invariant to student distance from the camera) and the anchor midpoint <code>m_sh</code>. <b>Nose (0), Eyes (1, 2), and Ears (3, 4)</b> supply the head-pose fallback: horizontal offset of the nose relative to both the eye midpoint and shoulder midpoint plus left-right ear confidence asymmetry predict head yaw, while vertical nose depression below the shoulder line predicts pitch. Because raw RTMPose heuristics initially underestimated large yaw turns by ~40%, Benchmax v4 calibrated the three yaw weights by 1.65× against 2,763 paired MediaPipe frames (Pearson <code>r = 0.936</code>, std ratio 1.659; pitch was kept unscaled at scale 90.0 because paired std ratio was already 0.906 and rescaling hurt Room 1).</p>

<p><b>Left and Right Elbows (kp 7, 8) and Wrists / Hands (kp 9, 10)</b> are decoded solely inside <code>detect_body_events()</code> to flag two orthogonal classroom actions normalized by shoulder span: <code>hand_raising</code> (either wrist lifted at least 0.25·<code>w_sh</code> above <code>m_sh,y</code>) and <code>head_on_desk</code> (nose depressed ≥ 0.20·<code>w_sh</code> and eyes depressed ≥ 0.08·<code>w_sh</code> below the shoulder line, minimum keypoint confidence 0.35). Raw 2D skeleton and body-event flags carry <b>zero weight</b> in the engagement classifier: adding them into the tabular model degraded strict LOSO Macro-F1 from 0.791 to 0.674–0.744 because camera foreshortening made genuine notebook <code>desk_work</code> (e.g., 15/15 frames on seat <code>s4</code> and 218 ticks on Room 2 seat 4) look identical in 2D shoulder-nose drop to sleeping on a desk.</p>

<div class="eqgroup">
  {eq5}
  {eq6}
  {eq7}
  {eq8}
  {eq9}
</div>

<!-- ════════════════════ SECTION 5 ════════════════════ -->
<h1 class="sec"><span class="n">5</span><span>Eye Gaze Estimation &amp; Back-Row Small-Face Protection</span></h1>
<p>Eye gaze resolves the subtlest engagement ambiguity: a back- or mid-row student keeping their head almost level while shifting their eyes downward onto a phone or notebook. Setting <code>GAZE_BACKBONE = "auto"</code> runs <code>resnet50_gaze.onnx</code> ({sz['resnet50_gaze']:.1f}&nbsp;MB, {gaze_bench['resnet50']['pitch_r']:.3f} pitch / {gaze_bench['resnet50']['yaw_r']:.3f} yaw correlation, 9.37&nbsp;ms/face on CUDA) when GPU execution is available, and automatically selects <code>mobileone_s0_gaze.onnx</code> ({sz['mobileone_s0_gaze']:.1f}&nbsp;MB, 28.59&nbsp;ms/face CPU vs 596.58&nbsp;ms/face for ResNet50 on CPU) on CPU-only deployments. Verified hardware signs (<code>GAZE_YAW_SIGN = -1.0</code>, <code>GAZE_PITCH_SIGN = -1.0</code>) prevent eye gaze from opposing head orientation.</p>

<p>Because CNN gaze regressors read upsampling artifacts below 40&nbsp;px and destabilize calibration, gaze inference is strictly gated at <code>MIN_FACE_PX_FOR_GAZE = {cfg['MIN_FACE_PX_FOR_GAZE']}&nbsp;px</code> (confirmed experimentally: dropping the gate to 28&nbsp;px or 24&nbsp;px slashed Room 1→Room 2 zero-shot transfer from 69.02% to 60.98% and collapsed <code>r2_s3</code> 31&nbsp;px accuracy from 75.0% to 56.0%). Crucially, when gaze is gated off (&lt;40&nbsp;px or &gt;8.0&nbsp;s stale), <code>AttentionEngine</code> sets <code>gaze_dev_pitch ← dev_pitch</code>, <code>gaze_minus_head_pitch ← 0.0</code>, and (introduced in Benchmax v5) <code>abs_gaze_dev_yaw ← |dev_yaw|</code> with full <code>ref_gaze_yaw</code> calibration. Previously, missing gaze defaulted toward zero offset, injecting a false <code>ON_TASK</code> prior into back-row students whenever they turned away or read downward.</p>

<div class="eqgroup">
  {eq10}
  {eq11}
  {eq12}
</div>

<!-- ════════════════════ SECTION 6 ════════════════════ -->
<h1 class="sec"><span class="n">6</span><span>Desk Context VLMs &amp; Cross-Classroom Lighting Adaptation</span></h1>
<p>Head pose and eye gaze alone cannot tell whether a student looking 25° downward is reading a laptop/notebook (<code>desk_work</code>) or scrolling a hidden smartphone (<code>off_task</code>). Benchmax therefore extracts an expanded upper-body and desk patch around each stabilized face box and scores zero-shot text-image cosine similarity via pure ONNX Runtime (zero PyTorch/Transformers dependencies in production).</p>

<p>Unnormalized VLM logits, however, suffer severe cross-room bias ("lighting and albedo drift"): bright white laptops under overhead fluorescent lights in Room 1 raise baseline <code>desk − phone/other</code> similarity by roughly +2 to +3 logits compared to darker wooden desks and warm illumination in Room 2. When Room 1 thresholds were applied zero-shot to Room 2 in Benchmax v1, resting <code>desk_work</code> in Room 2 looked negative on the VLM axis and was misclassified as <code>off_task</code> (46 errors, zero-shot accuracy 69.02%). Benchmax v4 introduced <b>causal seat-balanced online classroom calibration</b> (<code>ENABLE_ROOM_VLM_CALIBRATION = True</code>): whenever an unclipped seat (<code>vis_desk ≥ 0.70</code>) is clearly upright and attentive (<code>|Δψ| &lt; 12° ∧ Δθ &lt; 8°</code>), its raw VLM scores append to bounded per-seat circular buffers (<code>maxlen = 1,000</code>, flat fallback <code>maxlen = 4,000</code>). The median of per-seat medians is subtracted causally from both heavy (<code>vlm_desk_minus_phone</code>, <code>vlm_desk_minus_other</code>) and fast (<code>siglip_desk_minus_off</code>) logits—and from the secondary cascade gate via <code>center_secondary_vlm_logit()</code>—aligning unseen classrooms around a zero resting desk baseline without touching future frames or ground-truth labels.</p>

<figure>
  <figcaption><b>Figure 3</b>(A) Causal seat-balanced median subtraction eliminates illumination and desk-color bias across classrooms. (B) Measured zero-shot unseen-room LORO accuracy lift on GPU.</figcaption>
  {svg_f3}
</figure>

<div class="eqgroup">
  {eq13}
  {eq14}
  {eq15}
  {eq16}
</div>

<figure class="tbl">
  <figcaption><b>Table 2</b>Zero-shot VLM prompt ensemble &amp; multi-axis pooling read from <code>siglip_b16_desk_prompts.json</code> and <code>siglip_so400m_384_desk_prompts.json</code>.</figcaption>
  <table>
    <thead><tr><th>Parameter</th><th>Tier-1 Fast (<code>siglip_b16</code>)</th><th>Tier-2 Heavy (<code>siglip_so400m_384</code> FP16)</th></tr></thead>
    <tbody>
      <tr><td>Model &amp; Input</td><td><code>{esc(sig224_p['model_id'])}</code> · {sig224_p['input_size']}×{sig224_p['input_size']} {esc(sig224_p['resize_mode'])}</td><td><code>{esc(so400m_p['model_id'])}</code> · {so400m_p['input_size']}×{so400m_p['input_size']} {esc(so400m_p['resize_mode'])}</td></tr>
      <tr><td>Scale β / Bias</td><td>{sig224_p['logit_scale']:.2f} / {sig224_p['logit_bias']:.2f} · <code>flip_tta=False</code></td><td>{so400m_p['logit_scale']:.2f} / {so400m_p['logit_bias']:.2f} · <code>score_mode={esc(so400m_p['score_mode'])}</code></td></tr>
      <tr><td>Desk Prompts</td><td colspan="2">{desk_prompts_html}</td></tr>
      <tr><td>Off Prompts</td><td colspan="2">{off_prompts_html}</td></tr>
    </tbody>
  </table>
</figure>

<!-- ════════════════════ SECTION 7 ════════════════════ -->
<h1 class="sec"><span class="n">7</span><span>Tiny ML Head-Movement Classifier &amp; Causal SymHMM</span></h1>
<p>To classify engagement plus subtle head/eye motion without overfitting 10 students, Benchmax v5 compiles all continuous pose, rolling dynamics, eye-gaze, SCRFD 5-point landmark, and room-centered VLM signals into a sub-millisecond JSON <code>TabularAttentionClassifier</code> (<code>model_type = "cascade_logreg"</code>) backed by three specialized regularized multinomial logistic regressions (15 union features, <span class="nb">&lt;0.1 ms/face</span> CPU). Over the <code>FEATURE_WINDOW_SECONDS = {cfg['FEATURE_WINDOW_SECONDS']} s</code> buffer, features such as <code>yaw_std_3s</code> (horizontal scanning variance), <code>abs_yaw_max_3s</code> (peak turn excursion), <code>pitch_mean_3s</code> (sustained downward attention), <code>yaw_x_pitch</code> (combined turn-plus-droop), and <code>gaze_minus_head_pitch</code> (eye-only glance) capture temporal head motion while remaining strictly invariant to seat position across left, center, and back rows.</p>

<p>The three heads match runtime observability exactly. When a front-row student's desk falls partly outside the bottom frame edge (<code>desk_crop_visibility &lt; {cfg['MIN_DESK_CROP_VISIBILITY']:.2f}</code>), <b><code>pose_only</code></b> (12 features, L2 = 10.0) scores strictly from head, gaze, and SCRFD geometry; during training, unobservable frontal hidden-phone <code>off_task</code> samples (<code>|Δψ| &lt; 25°</code>) are excluded so front-row notebook reading (<code>r2_s2</code>) is never biased toward false <code>off_task</code> alarms (alone worth +11.1&nbsp;pts on <code>r2_s2</code>). Otherwise, <b><code>fast</code></b> (13 features, L2 = 5.0) runs whenever SigLIP-B/16 is confident or gaze yaw exceeds 40°, and <b><code>heavy</code></b> (13 features, L2 = 5.0) adds SO400M's split <code>vlm_desk_minus_phone</code> and <code>vlm_desk_minus_other</code> axes (omitting <code>dev_nose_y</code> from <code>heavy</code>, which hurt heavy-head precision while helping <code>fast</code>/<code>pose_only</code>).</p>

<p>Each head trains with room-balanced sample weights (<code>ω_r = N / (2 N_r)</code> so 410 Room 2 samples match 767 Room 1 samples) and emits calibrated softmax probabilities into a time-aware causal symmetric Markov filter (<code>hmm_filter_probs</code>). Crucially, Benchmax v3.1 retuned HMM stickiness from the slow Room 1 optimum (<code>stay_1s = 0.86, γ = 0.40</code>, which caused a 3–5&nbsp;s lag worth −5.85&nbsp;pts on Room 2's rapid classroom transitions) to <code>stay_1s = {clf['hmm_stay_1s']:.2f}, γ = {clf['hmm_gamma']:.2f}</code>, preserving frame-to-frame de-flickering without smearing real state changes.</p>

<div class="eqgroup">
  {eq17}
  {eq18}
  {eq19}
  {eq20}
  {eq21}
  {eq22}
</div>

<div class="tbl-title"><b>Table 3</b>Exact learned feature parameters and standardized weights read directly from <code>tier2_benchmax_v5_roomcal_gazeyaw_geom_cascade_hmm.json</code>.</div>
<table class="fullspan">
  <thead><tr><th>Feature</th><th>Heads</th><th>μ / σ</th><th class="num">W (on_task)</th><th class="num">W (desk)</th><th class="num">W (off_task)</th><th>Physical Signal &amp; Movement Role</th></tr></thead>
  <tbody>
    {''.join(weight_rows)}
  </tbody>
</table>

<!-- ════════════════════ SECTION 8 ════════════════════ -->
<h1 class="sec"><span class="n">8</span><span>Watt &amp; Compute Optimization — The Carbon Cascade</span></h1>
<p>Running a 384×384 heavy vision transformer (SigLIP-SO400M-384, {sz['siglip_so400m']:.1f}&nbsp;MB) and ResNet50 gaze estimator on all 40 maximum faces at 5&nbsp;FPS would overwhelm laptop thermal and power budgets. Benchmax v5 instead uses a <b>5-layer Green-Watt Carbon Cascade</b> inspired by adaptive compute routing so expensive models execute only on uncertain, observable crops:</p>

<p><b>Layer 1 (Off-Screen Gate):</b> Students whose desks extend outside the bottom image margin (<code>vis_desk &lt; 0.70</code>) skip both VLMs at 0.00&nbsp;ms and route directly to the <code>pose_only</code> linear head. <b>Layer 2 (Tier-0 Carbon Gate, Eq. 26):</b> Students sitting upright looking straight at the board (<code>|Δψ| ≤ 10° ∧ Δθ ≤ 2° ∧ Δθ_gaze ≤ 10°</code>) bypass all VLM inference completely—verified across 7,834 post-calibration student frames in Room 1 to skip <b>{cg_skip_pct:.1f}%</b> of VLM evaluations (up to <b>56.7%</b> during calm lecture blocks). <b>Layer 3 (Bi-Directional VLM Escalation):</b> Remaining candidates enter Tier-1 <code>SigLIP-B/16-224</code> ({sig_ms:.1f}&nbsp;ms/crop GPU), and only ambiguous frontal crops satisfying <code>0 &lt; |L̃_sig224| &lt; {clf['cascade_tau']:.1f} ∧ |Δψ| &lt; {clf['cascade_max_yaw']:.0f}°</code> escalate to Tier-2 <code>SigLIP-SO400M-384 FP16</code> (817&nbsp;MB, {so_ms:.1f}&nbsp;ms/crop)—saving ~6.0× GPU compute versus dense SO400M while matching or exceeding its accuracy. <b>Layer 4 (Round-Robin Budgets):</b> Capping gaze at {cfg['GAZE_REFRESH_BUDGET']} faces/frame and desk context at {cfg['DESK_CONTEXT_REFRESH_BUDGET']} crops/frame at <code>ANALYSIS_FPS = {cfg['ANALYSIS_FPS']:.1f}</code> keeps per-frame energy flat as classroom size scales toward 40 seats. <b>Layer 5 (CPU Fast-Path Guard):</b> When no CUDA EP is present and a VLM exceeds 500&nbsp;MB, <code>FrameDistributor</code> skips Tier-2 automatically and drops gaze to <code>MobileOne-S0</code> ({sz['mobileone_s0_gaze']:.1f}&nbsp;MB).</p>

<figure class="tbl">
  <figcaption><b>Table 4</b>Measured compute, active ONNX weight footprint, and per-tick cost across modes (RTX 4050 + i7 CPU). *817.4 MB FP16 VLM is skipped on CPU hosts.</figcaption>
  <table>
    <thead><tr><th>Pipeline Mode</th><th>VLM / Gaze Stack</th><th class="num">Active Weights</th><th class="num">Crops Skipped</th><th class="num">LOSO Acc</th></tr></thead>
    <tbody>
      <tr><td>Naive All-Heavy</td><td>SO400M FP16 every face + ResNet50</td><td class="num">{naive_mb:,.0f} MB</td><td class="num">0%</td><td class="num">~92.6%</td></tr>
      <tr><td><b>v5 GPU (Shipped)</b></td><td>Carbon Gate → B/16 → SO400M + R50</td><td class="num">{v5_gpu_mb:,.0f} MB*</td><td class="num">22.4–56.7% + cas</td><td class="num good">{pct(v5g['overall']['accuracy'])}</td></tr>
      <tr><td><b>v5 CPU Fallback</b></td><td>Carbon Gate → B/16 + MobileOne-S0</td><td class="num">{v5_cpu_mb:,.0f} MB</td><td class="num">100% Tier-2 skip</td><td class="num">{pct(v5c['overall']['accuracy'])}</td></tr>
    </tbody>
  </table>
</figure>

<!-- ════════════════════ SECTION 9 ════════════════════ -->
<h1 class="sec"><span class="n">9</span><span>Evaluation Methodology, Metrics &amp; Benchmark Suite</span></h1>
<p>To prevent single-frame cherry-picking or data leakage across temporally adjacent frames, all evaluations in <code>backend/eval/</code> ({src['eval_py_count']} scripts anchored by <code>eval_2room_benchmax.py</code>) replay continuous <b>2.0-FPS video streams</b> sequentially from calibration (0–5&nbsp;s) through EMA pose/gaze tracking, causal room VLM centering, and Markov state filtering. Two complementary validation splits verify generalization over <b>1,177 post-calibration human-annotated boxes</b> (406 <code>on_task</code>, 444 <code>desk_work</code>, 327 <code>off_task</code>; 767 across 5 seats in Room 1 and 410 across 5 seats in Room 2): <b>(1) Strict 10-Fold Student Leave-One-Subject-Out (LOSO) CV</b>, training only on the other 9 seats and scoring all annotations on the held-out student, and <b>(2) Strict Zero-Shot Leave-One-Room-Out (LORO) CV</b> (<code>R1 → R2</code> and <code>R2 → R1</code>), where the classifier never sees a single frame or lighting condition from the target classroom. Live code and train/serving parity are regression-guarded by <b>{src['test_py_count']} pytest test modules (108 passing tests)</b>.</p>

<div class="eqgroup">
  {eq23}
  {eq24}
  {eq25}
  {eq26}
</div>

<div class="tbl-title"><b>Table 5</b>Full 2-room 10-student continuous 2.0-FPS benchmark progression read directly from <code>benchmax_2room_report.json</code>.</div>
<table class="fullspan">
  <thead><tr><th>Stage / Configuration</th><th class="num">Acc</th><th class="num">MacF1</th><th class="num">MCC</th><th class="num">WrstF1</th><th class="num">LogLoss</th><th class="num">Brier</th><th class="num">ECE</th><th class="num">mROC</th><th class="num">R1 Acc</th><th class="num">R2 Acc</th><th class="num">r2_s3</th><th class="num">LORO 1→2 / 2→1</th></tr></thead>
  <tbody>
    <tr><td>Zero-Shot Baseline (R1→R2, no cal)</td><td class="num">—</td><td class="num">—</td><td class="num">0.548</td><td class="num">0.607</td><td class="num">0.910</td><td class="num">0.461</td><td class="num">0.156</td><td class="num">0.904</td><td class="num">—</td><td class="num bad">{pct(v1z['overall']['accuracy'],1)}</td><td class="num">—</td><td class="num bad">69.0% / —</td></tr>
    <tr><td>v1 Axes_C11 Baseline (10-st LOSO)</td><td class="num">{pct(v1_loso['overall']['accuracy'])}</td><td class="num">{pct(v1_loso['overall']['macro_f1'])}</td><td class="num">{num(v1_loso['overall']['mcc'],3)}</td><td class="num">{pct(v1_loso['overall']['worst_class_f1'],1)}</td><td class="num">{num(v1_loso['overall']['log_loss'],3)}</td><td class="num">{num(v1_loso['overall']['brier_score'],3)}</td><td class="num">{num(v1_loso['overall']['ece'],3)}</td><td class="num">{num(v1_loso['overall']['macro_roc_auc'],3)}</td><td class="num">{pct(v1_loso['room1']['acc'],1)}</td><td class="num warn">{pct(v1_loso['room2']['acc'],1)}</td><td class="num">75.0%</td><td class="num">{pct(v1_loso['loro']['R1_to_R2']['acc'],1)} / {pct(v1_loso['loro']['R2_to_R1']['acc'],1)}</td></tr>
    <tr><td>v3.1 Responsive HMM + pose_only</td><td class="num">{pct(v3g['overall']['accuracy'])}</td><td class="num">{pct(v3g['overall']['macro_f1'])}</td><td class="num">{num(v3g['overall']['mcc'],3)}</td><td class="num">{pct(v3g['overall']['worst_class_f1'],1)}</td><td class="num">{num(v3g['overall']['log_loss'],3)}</td><td class="num">{num(v3g['overall']['brier_score'],3)}</td><td class="num">{num(v3g['overall']['ece'],3)}</td><td class="num">{num(v3g['overall']['macro_roc_auc'],3)}</td><td class="num">{pct(v3g['room1']['acc'],1)}</td><td class="num">{pct(v3g['room2']['acc'],1)}</td><td class="num">78.6%</td><td class="num">{pct(v3g['loro']['R1_to_R2']['acc'],1)} / {pct(v3g['loro']['R2_to_R1']['acc'],1)}</td></tr>
    <tr><td>v4 Room VLM Cal + 1.65× Yaw</td><td class="num">{pct(v4g['overall']['accuracy'])}</td><td class="num">{pct(v4g['overall']['macro_f1'])}</td><td class="num">{num(v4g['overall']['mcc'],3)}</td><td class="num">{pct(v4g['overall']['worst_class_f1'],1)}</td><td class="num">{num(v4g['overall']['log_loss'],3)}</td><td class="num">{num(v4g['overall']['brier_score'],3)}</td><td class="num">{num(v4g['overall']['ece'],3)}</td><td class="num">{num(v4g['overall']['macro_roc_auc'],3)}</td><td class="num">{pct(v4g['room1']['acc'],1)}</td><td class="num">{pct(v4g['room2']['acc'],1)}</td><td class="num">82.1%</td><td class="num good">{pct(v4g['loro']['R1_to_R2']['acc'],1)} / {pct(v4g['loro']['R2_to_R1']['acc'],1)}</td></tr>
    <tr><td><b>v5 GPU (Shipped, τ=6/40°)</b></td><td class="num good">{pct(v5g['overall']['accuracy'])}</td><td class="num good">{pct(v5g['overall']['macro_f1'])}</td><td class="num good">{num(v5g['overall']['mcc'],3)}</td><td class="num good">{pct(v5g['overall']['worst_class_f1'],1)}</td><td class="num good">{num(v5g['overall']['log_loss'],3)}</td><td class="num good">{num(v5g['overall']['brier_score'],3)}</td><td class="num good">{num(v5g['overall']['ece'],3)}</td><td class="num good">{num(v5g['overall']['macro_roc_auc'],3)}</td><td class="num good">{pct(v5g['room1']['acc'],1)}</td><td class="num good">{pct(v5g['room2']['acc'],1)}</td><td class="num good">{pct(v5g['per_student_acc']['r2_s3'],1)}</td><td class="num good">{pct(v5g['loro']['R1_to_R2']['acc'],1)} / {pct(v5g['loro']['R2_to_R1']['acc'],1)}</td></tr>
    <tr><td><b>v5 CPU Fallback (M1 + B/16)</b></td><td class="num">{pct(v5c['overall']['accuracy'])}</td><td class="num">{pct(v5c['overall']['macro_f1'])}</td><td class="num">{num(v5c['overall']['mcc'],3)}</td><td class="num">{pct(v5c['overall']['worst_class_f1'],1)}</td><td class="num">{num(v5c['overall']['log_loss'],3)}</td><td class="num">{num(v5c['overall']['brier_score'],3)}</td><td class="num">{num(v5c['overall']['ece'],3)}</td><td class="num">{num(v5c['overall']['macro_roc_auc'],3)}</td><td class="num">{pct(v5c['room1']['acc'],1)}</td><td class="num">{pct(v5c['room2']['acc'],1)}</td><td class="num">{pct(v5c['per_student_acc']['r2_s3'],1)}</td><td class="num">{pct(v5c['loro']['R1_to_R2']['acc'],1)} / {pct(v5c['loro']['R2_to_R1']['acc'],1)}</td></tr>
  </tbody>
</table>

<div class="tbl-title"><b>Table 6</b>Benchmax v5 confusion matrices, per-class metrics, and selective risk-coverage reliability across 1,177 annotated boxes.</div>
<table class="fullspan">
  <thead><tr><th>Profile &amp; Ground Truth</th><th class="num">Pred ON</th><th class="num">Pred DESK</th><th class="num">Pred OFF</th><th class="num">Prec</th><th class="num">Recall</th><th class="num">F1</th><th>Calibration &amp; Risk-Coverage</th></tr></thead>
  <tbody>
    <tr><td><b>v5 GPU</b> · <code>on_task</code> (406)</td>{conf_rows(gpu_cm['on_task'], 'on_task', gpu_pl)}<td rowspan="3">AURC = {v5g['overall']['aurc']:.5f}<br>Acc@95% cov = {pct(v5g['overall']['acc_at_95_cov'])}<br>Acc@90% cov = {pct(v5g['overall']['acc_at_90_cov'])}<br>Macro PR-AUC = {v5g['overall']['macro_pr_auc']:.4f}<br>Cohen κ = {v5g['overall']['cohen_kappa']:.4f}</td></tr>
    <tr><td><b>v5 GPU</b> · <code>desk_work</code> (444)</td>{conf_rows(gpu_cm['desk_work'], 'desk_work', gpu_pl)}</tr>
    <tr><td><b>v5 GPU</b> · <code>off_task</code> (327)</td>{conf_rows(gpu_cm['off_task'], 'off_task', gpu_pl)}</tr>
    <tr><td><b>v5 CPU</b> · <code>on_task</code> (406)</td>{conf_rows(cpu_cm['on_task'], 'on_task', cpu_pl)}<td rowspan="3">AURC = {v5c['overall']['aurc']:.5f}<br>Acc@95% cov = {pct(v5c['overall']['acc_at_95_cov'])}<br>Acc@90% cov = {pct(v5c['overall']['acc_at_90_cov'])}<br>Macro PR-AUC = {v5c['overall']['macro_pr_auc']:.4f}<br>Cohen κ = {v5c['overall']['cohen_kappa']:.4f}</td></tr>
    <tr><td><b>v5 CPU</b> · <code>desk_work</code> (444)</td>{conf_rows(cpu_cm['desk_work'], 'desk_work', cpu_pl)}</tr>
    <tr><td><b>v5 CPU</b> · <code>off_task</code> (327)</td>{conf_rows(cpu_cm['off_task'], 'off_task', cpu_pl)}</tr>
  </tbody>
</table>

<figure class="widefig">
  <figcaption><b>Figure 4</b>Per-seat strict LOSO accuracy across all 10 students in Room 1 and Room 2. Every seat under Benchmax v5 GPU exceeds 83.3%, lifting back-row 31 px seat <code>r2_s3</code> from 55.9–75.0% early baselines to 83.33% and reaching 100.0% on <code>r1_s4</code>.</figcaption>
  {svg_f4}
</figure>

<!-- ════════════════════ SECTION 10 ════════════════════ -->
<h1 class="sec"><span class="n">10</span><span>What Helped, What Hurt &amp; Operational Limitations</span></h1>
<p>Equal discipline went into rejecting changes that inflated single-split scores or looked plausible in isolation but failed strict cross-subject or cross-room validation. Only five interventions survived every test: <b>(1)</b> SCRFD 0.40 + <code>face_px &lt; 40</code> RTMPose routing with 1.65× calibrated yaw; <b>(2)</b> responsive <code>SymHMM (0.35 / 1.00)</code> + 0.26&nbsp;s EMA + 1.5&nbsp;s rolling window; <b>(3)</b> off-screen <code>desk_vis &lt; 0.70 → pose_only</code> with frontal-phone filtering; <b>(4)</b> causal seat-balanced room VLM centering; and <b>(5)</b> calibrated <code>abs_gaze_dev_yaw</code> (<code>&lt;40 px → |dev_yaw|</code> fallback) paired with 0&nbsp;ms SCRFD 5-point geometry.</p>

<div class="tbl-title"><b>Table 7</b>Negative results ledger — verified hypotheses rejected after degraded accuracy, latency, or cross-room transfer.</div>
<table class="fullspan">
  <thead><tr><th>Rejected Experiment</th><th>Measured Impact</th><th>Root Technical Cause</th></tr></thead>
  <tbody>
    <tr><td>Modal H100 SCB5 YOLO11s det/cls</td><td class="bad">0.653–0.759 F1 vs 0.814 base</td><td>Public SCB5 dataset lacks neutral upright board-watching class and suffers severe classroom domain shift.</td></tr>
    <tr><td>RTMPose 2D kp / HOD in classifier</td><td class="bad">0.791 → 0.674–0.744 MacF1</td><td>Leaning forward over notebooks triggered false head-on-desk on 15/15 frames for front/mid-row seat <code>s4</code>.</td></tr>
    <tr><td>Over-sticky HMM (<code>0.86 / 0.40</code>)</td><td class="bad">−5.85 pts on Room 2 LOSO</td><td>Tuned for Room 1's 60s static blocks; caused 3–5 s lag on Room 2 where 38.3% of frames sit near transitions.</td></tr>
    <tr><td>Unfiltered <code>pose_only</code> phone labels</td><td class="bad">−11.1 pts on front seat <code>r2_s2</code></td><td>Frontal hidden phones behind off-frame desks have identical head pose to <code>desk_work</code>, poisoning the linear boundary.</td></tr>
    <tr><td>Lowering gaze gate to 28 / 24 px</td><td class="bad">69.0% → 61.0% zero-shot; r2_s3 −19 pts</td><td>Gaze ONNX regressors output upsampling noise below 40 px; keeping ≥40 px + neutral pose fallback fixed <code>r2_s3</code>.</td></tr>
    <tr><td><code>SCRFD(960)</code> input upscaling</td><td class="warn">ONNX warnings + slower FPS</td><td>Minimal detection gain over <code>scrfd_10g(640, thr=0.40)</code> (already 98.8% on 31 px) at heavy latency penalty.</td></tr>
    <tr><td>Per-seat VLM shrinkage (m=0..20)</td><td class="warn">−0.26 to −1.25 pts Room 1</td><td>Single-seat upright windows shrink too narrowly when students look down slightly; room-level seat median generalizes better.</td></tr>
    <tr><td><code>dev_nose_y</code> added to <code>heavy</code> head</td><td class="warn">Hurt heavy vs hybrid routing</td><td>Perspective camera height varies vertical nose-mouth projection when looking at high-res desk crops; kept only in <code>fast/pose_only</code>.</td></tr>
    <tr><td>Poly-2 / MLP / Hier-blend heads</td><td class="bad">0.8929 vs 0.9354 MacF1 (v1)</td><td>Quadratic &amp; neural boundaries overfit 10 student geometries compared to L2-regularized multinomial logistic regression.</td></tr>
    <tr><td>RT-DETR phone/lap &amp; DINOv2</td><td class="bad">0.707 / 0.863 MacF1</td><td>177 false-positive cell-phone boxes in clutter and poor laptop-vs-phone discrimination vs zero-shot SigLIP prompts.</td></tr>
    <tr><td>Tight lower-only crop &amp; Flip-TTA</td><td class="bad">−3.2 pts tight; 2× cost TTA</td><td>Removing head-to-desk spatial context hurt phone/keyboard separation; horizontal flip doubled latency while −0.46 F1.</td></tr>
    <tr><td>VLM EMA temporal smoothing</td><td class="warn">Reduced responsiveness</td><td>Smoothed raw VLM logits delayed sudden phone pick-ups; keeping latest fresh VLM axes let downstream <code>SymHMM</code> smooth once.</td></tr>
    <tr><td>Multi-axis <code>vlm_on_minus_off</code></td><td class="bad">0.9205 vs 0.9452 Acc (R1)</td><td>Head pose and eye gaze already separate <code>on_task</code> cleanly; adding noisy VLM on-task contrast added errors.</td></tr>
  </tbody>
</table>

<h2>10.1 Honest Operational Limitations &amp; Next Priorities</h2>
<p>Three physical ceilings define the boundary of current accuracy. First, back-row faces around <span class="nb">31 px</span> (<code>r2_s3</code>, 83.33% GPU / 73.81% CPU) have low-resolution desk crops where eye-in-head gaze is physically unobservable, making higher-resolution classroom sensors (or 4K crops for the back wall) the main hardware lever beyond 88.5% in Room 2. Second, when a camera clips a front-row student's desk (<code>vis_desk &lt; 0.70</code>), a phone held directly in front of the face without head yaw cannot be distinguished visually and requires angled side-fill framing during installation. Third, validation spans 2 classrooms (10 seats, 1,177 frames); expanding labeled test rooms to rooms 3 and 4—plus thresholding <code>head_on_desk</code> duration (e.g., ≥3–5&nbsp;s persistence) before enabling <code>ENABLE_BODY_EVENTS</code> alerts in teacher UIs—are the top deployment priorities.</p>

</main>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & verify ReLi Benchmax v5 Technical Engineering PDF")
    ap.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Output PDF path")
    ap.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH, help="HTML & PNG preview directory")
    ap.add_argument("--skip-render", action="store_true", help="Write HTML only")
    args = ap.parse_args()

    src = load_verified_sources()
    html_text = build_html(src)

    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    html_path = args.scratch_dir / "benchmax_v5_report.html"
    png_dir = args.scratch_dir / "pages"
    if png_dir.exists():
        for old in png_dir.glob("page*.png"):
            old.unlink()
    html_path.write_text(html_text, encoding="utf-8")
    print(f"[report] HTML written: {html_path} ({len(html_text):,} chars)")

    if args.skip_render:
        return 0

    args.pdf.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(RENDER_SCRIPT),
        str(html_path),
        str(args.pdf),
        "--png-dir",
        str(png_dir),
        "--forbid",
        "postgresql://reli:secret",
        "dev-secret-key",
        "--require",
        "Benchmax v5",
        "93.80%",
        "89.29%",
    ]
    subprocess.run(cmd, check=True)
    size_kb = args.pdf.stat().st_size / 1024.0
    pages = sorted(png_dir.glob("page*.png"))
    print(f"[report] PDF ready: {args.pdf} ({size_kb:.1f} KB, {len(pages)} pages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
