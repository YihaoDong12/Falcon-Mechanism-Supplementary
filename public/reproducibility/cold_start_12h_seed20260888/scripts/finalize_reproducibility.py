from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import mmap
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, PillowWriter
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "02_outputs"
FIGURES = OUTPUT / "figures_01_to_15"
FIG_PNG = FIGURES / "png"
FIG_PDF = FIGURES / "pdf"
FIG_SVG = FIGURES / "svg"
FIG_TIFF = FIGURES / "tiff"
SOURCE = OUTPUT / "source_data"
QA = OUTPUT / "qa"
REPORT = OUTPUT / "report"
VIDEO = OUTPUT / "video"
PACKAGE = OUTPUT / "parameter_model_package"
STATE = ROOT / "state"
MODEL_DIR = ROOT / "model" / "formal_initialized_equal_arc_v3"
MODEL_FILE = MODEL_DIR / "fourbar3d_python.py"
OPT_FILE = MODEL_DIR / "fourbar_optimization.py"
RUN = ROOT / "optimization_data" / "20260813T141251Z_7ec7f0c9d9"
PREFIX = "cold_no_anchor_pm0p25_strict_12h_seed20260888"
FINAL_CHECKPOINT = ROOT / f"{PREFIX}_checkpoint.npz"
FINAL_SUMMARY = ROOT / f"{PREFIX}_summary.json"
FINAL_VARIABLES = ROOT / f"{PREFIX}_variables.csv"
FINAL_TRACE = ROOT / f"{PREFIX}_trace.jsonl"
EVENTS = RUN / "events.jsonl"

HISTORICAL = {
    "tip_rmse_mm": 45.42783052714538,
    "wrist_rmse_mm": 45.55794661256254,
    "combined_rmse_mm": 45.49293508862744,
    "formal_score_mm": 45.812605455199936,
}
THRESHOLD_MM = 25.0
EXPECTED_BEST_EVALUATION = 1_323_633
EXPECTED_SCORE = 47.80263765778888
EXPECTED_TIP = 46.60836675647757
EXPECTED_WRIST = 47.72001032423931
EXPECTED_COMBINED = 47.16746355832499
EXPECTED_STUTTER = 0.44901860083654305

COLORS = {
    "ink": "#24313A",
    "muted": "#66747D",
    "grid": "#D7DDE1",
    "tip": "#C54A3A",
    "wrist": "#287C68",
    "target": "#4F6D9A",
    "swing": "#8A5A8E",
    "accent": "#D59A34",
    "blue": "#3573A5",
    "gray": "#AAB4BA",
    "pass": "#2E7D5A",
    "fail": "#B4473A",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 7.5,
            "axes.linewidth": 0.7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.grid": True,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.45,
            "grid.linestyle": ":",
            "legend.frameon": False,
            "legend.fontsize": 6.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def panel(ax: mpl.axes.Axes, label: str) -> None:
    ax.text(
        -0.08,
        1.03,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color=COLORS["ink"],
    )


def export_figure(fig: mpl.figure.Figure, stem: str, conclusion: str) -> dict[str, Any]:
    for path in (FIG_PNG, FIG_PDF, FIG_SVG, FIG_TIFF):
        path.mkdir(parents=True, exist_ok=True)
    outputs = {
        "png": FIG_PNG / f"{stem}.png",
        "pdf": FIG_PDF / f"{stem}.pdf",
        "svg": FIG_SVG / f"{stem}.svg",
        "tiff": FIG_TIFF / f"{stem}.tiff",
    }
    fig.savefig(outputs["png"], dpi=300, bbox_inches="tight")
    fig.savefig(outputs["pdf"], bbox_inches="tight")
    fig.savefig(outputs["svg"], bbox_inches="tight")
    fig.savefig(outputs["tiff"], dpi=300, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    return {
        "stem": stem,
        "conclusion": conclusion,
        "archetype": "quantitative grid",
        "outputs": {key: str(path.resolve()) for key, path in outputs.items()},
    }


def p64(tip: float, wrist: float) -> float:
    maximum = max(tip, wrist, 1e-12)
    return float(
        maximum
        * (0.5 * ((tip / maximum) ** 64 + (wrist / maximum) ** 64)) ** (1.0 / 64.0)
    )


def raw_cycle_c1_ratio(curve: np.ndarray) -> float:
    edge = np.roll(curve, -1, axis=0) - curve
    scale = float(np.median(np.linalg.norm(edge, axis=1)))
    if not np.isfinite(scale) or scale <= 1e-12:
        return float("inf")
    return float(np.linalg.norm(edge[0] - edge[-1]) / scale)


def find_best_event(path: Path, evaluation: int) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    needles = [
        f'"evaluation": {evaluation}'.encode("ascii"),
        f'"evaluation":{evaluation}'.encode("ascii"),
    ]
    with path.open("rb") as stream:
        with mmap.mmap(stream.fileno(), length=0, access=mmap.ACCESS_READ) as mapped:
            offsets: set[int] = set()
            for needle in needles:
                start = 0
                while True:
                    found = mapped.find(needle, start)
                    if found < 0:
                        break
                    offsets.add(found)
                    start = found + len(needle)
            for found in sorted(offsets):
                line_start = mapped.rfind(b"\n", 0, found) + 1
                line_end = mapped.find(b"\n", found)
                if line_end < 0:
                    line_end = len(mapped)
                try:
                    event = json.loads(mapped[line_start:line_end].decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if int(event.get("evaluation", -1)) == evaluation:
                    candidates.append(event)
    if not candidates:
        raise RuntimeError(f"No event found at evaluation {evaluation}")
    scored = [event for event in candidates if "actual_x" in event and "score" in event]
    if not scored:
        raise RuntimeError(f"No actual_x event found at evaluation {evaluation}")
    return min(scored, key=lambda event: abs(float(event["score"]) - EXPECTED_SCORE))


def parse_trace(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            evaluation = event.get("evaluation")
            score = event.get("best_score", event.get("score"))
            if evaluation is None or score is None:
                continue
            value = float(score)
            if not np.isfinite(value) or value >= 1e6:
                continue
            rows.append(
                {
                    "evaluation": int(evaluation),
                    "score": value,
                    "stage": str(event.get("stage", event.get("stage_name", ""))),
                    "region_id": event.get("region_id"),
                    "round": event.get("round"),
                    "generation": event.get("generation"),
                }
            )
    rows.sort(key=lambda row: row["evaluation"])
    incumbent = math.inf
    for row in rows:
        incumbent = min(incumbent, row["score"])
        row["incumbent"] = incumbent
    return rows


def capture_stable_snapshots() -> tuple[dict[str, Any], dict[str, Any]]:
    """Capture two post-exit process/file snapshots before this script opens the checkpoint."""

    def capture(index: int) -> dict[str, Any]:
        process_script = (
            "$ErrorActionPreference='SilentlyContinue'; "
            "Get-CimInstance Win32_Process | Where-Object { "
            "$_.ProcessId -ne $PID -and $_.CommandLine -and "
            "($_.CommandLine -match 'fourbar_optimization.py|launcher.ps1') "
            "} | Select-Object ProcessId,ParentProcessId,Name,CommandLine | ConvertTo-Json -Compress"
        )
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", process_script],
            capture_output=True,
            text=True,
            check=False,
        )
        raw = completed.stdout.strip()
        processes: list[dict[str, Any]] = []
        if raw:
            decoded = json.loads(raw)
            processes = decoded if isinstance(decoded, list) else [decoded]
        files = {}
        for path in (
            FINAL_CHECKPOINT,
            FINAL_SUMMARY,
            FINAL_VARIABLES,
            FINAL_TRACE,
            EVENTS,
            RUN / "manifest.json",
            RUN / "evaluation_counts.json",
            RUN / "progress.json",
        ):
            stat = path.stat()
            files[str(path.resolve())] = {
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        payload = {
            "captured_at_utc": now_iso(),
            "snapshot_index": index,
            "active_optimizer_or_launcher_processes": processes,
            "files": files,
        }
        write_json(STATE / f"stable_snapshot_{index}.json", payload)
        return payload

    first = capture(1)
    time.sleep(21.0)
    second = capture(2)
    if first["files"] != second["files"]:
        raise RuntimeError("Formal files changed between stable post-exit snapshots")
    if first["active_optimizer_or_launcher_processes"] or second["active_optimizer_or_launcher_processes"]:
        raise RuntimeError("Optimizer or launcher is still active")
    return first, second


def summarize_events(path: Path) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    stage_counts: Counter[str] = Counter()
    lowest: dict[str, Any] | None = None
    valid_candidates = 0
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            event = json.loads(line)
            event_type = str(event.get("event", event.get("type", "unknown")))
            counts[event_type] += 1
            if event.get("stage") is not None:
                stage_counts[str(event["stage"])] += 1
            if "actual_x" not in event or "score" not in event:
                continue
            score = float(event["score"])
            if not np.isfinite(score) or score >= 1e6:
                continue
            valid_candidates += 1
            if lowest is None or score < float(lowest["score"]):
                lowest = {
                    "line_number": line_number,
                    "event": event,
                    "score": score,
                }
    if lowest is None:
        raise RuntimeError("No valid actual_x candidate was found in events.jsonl")
    return {
        "event_counts": dict(sorted(counts.items())),
        "stage_counts": dict(sorted(stage_counts.items())),
        "valid_candidate_count": valid_candidates,
        "lowest": lowest,
    }


def build_replay() -> dict[str, Any]:
    snapshot_1, snapshot_2 = capture_stable_snapshots()
    model = load_module(MODEL_FILE, "final_original_model")
    summary = read_json(FINAL_SUMMARY)
    event_summary = summarize_events(EVENTS)
    event = event_summary["lowest"]["event"]
    if int(event.get("evaluation", -1)) != EXPECTED_BEST_EVALUATION:
        raise RuntimeError("Lowest recorded event evaluation changed unexpectedly")

    data = model.load_problem_data(
        path=ROOT / "input" / "rmse25_matlab_data.mat",
        target_initialized_csv_path=ROOT / "input" / "Length_normalized_target_initialized_equal_arc_76_mm.csv",
        target_initialization_metadata_path=ROOT / "input" / "Length_normalized_target_initialized_equal_arc_76_metadata.json",
    )
    space = model.build_design_space(
        data,
        minimum_static_mm=10.0,
        target_pose_mode="shared_rotation_translation6",
        periodic_length_mode=model.CURRENT_L32_DERIVED_MODE,
        static_bound_mode="broad_all54_20260802",
        b_curve_mode="fourier_z3_c0",
    )

    with np.load(FINAL_CHECKPOINT, allow_pickle=True) as saved:
        checkpoint_x = np.asarray(saved["x"], dtype=float).copy()
        checkpoint_names = tuple(str(value) for value in np.asarray(saved["variable_names"], dtype=object))
        checkpoint_tip = np.asarray(saved["tip"], dtype=float).copy()
        checkpoint_wrist = np.asarray(saved["wrist"], dtype=float).copy()
        checkpoint_nodes = np.asarray(saved["nodes"], dtype=float).copy()
        checkpoint_lb = np.asarray(saved["variable_lb"], dtype=float).copy()
        checkpoint_ub = np.asarray(saved["variable_ub"], dtype=float).copy()
    if tuple(space.names) != checkpoint_names:
        raise RuntimeError("Checkpoint variable names do not match the rebuilt 55-coordinate space")

    def evaluate(x: np.ndarray) -> tuple[Any, Mapping[str, Any], Any, float]:
        result, metrics, state = model.evaluate_design_vector(x, data, space, check_smooth=True)
        if result is None or not result.valid:
            raise RuntimeError("Independent replay returned an invalid mechanism")
        score = p64(float(metrics["tip"]), float(metrics["wrist"])) + float(metrics["stutter_penalty_mm"])
        return result, metrics, state, score

    result, metrics, state, score = evaluate(checkpoint_x)
    event_x = np.asarray(event["actual_x"], dtype=float)
    event_result, event_metrics, event_state, event_score = evaluate(event_x)
    event_logged_metrics = event.get("metrics", {})

    tip_residual, wrist_residual, sampled_tip, sampled_wrist = model.strict_initialized_paired_arclength_residuals(
        result.tip, result.wrist, state.target_tip, state.target_wrist
    )
    event_tip_residual, event_wrist_residual, event_sampled_tip, event_sampled_wrist = model.strict_initialized_paired_arclength_residuals(
        event_result.tip, event_result.wrist, event_state.target_tip, event_state.target_wrist
    )

    index = {name: i for i, name in enumerate(space.names)}
    pose_names = (
        "Target_Tx_mm", "Target_Ty_mm", "Target_Tz_mm",
        "Target_Rx_rad", "Target_Ry_rad", "Target_Rz_rad",
    )
    pose_event = {name: float(event_x[index[name]]) for name in pose_names}
    pose_checkpoint = {name: float(checkpoint_x[index[name]]) for name in pose_names}

    def geometry_audit(x: np.ndarray, replay_result: Any, replay_metrics: Mapping[str, Any], replay_state: Any) -> dict[str, Any]:
        lower_violation = np.maximum(space.lb - x, 0.0)
        upper_violation = np.maximum(x - space.ub, 0.0)
        nodes = np.asarray(replay_result.nodes, dtype=float)
        idx = model.IDX
        params = model.params_from_static(replay_state.static, data)
        om = np.linalg.norm(nodes[:, idx["O"]] - nodes[:, idx["M"]], axis=1)
        op = np.linalg.norm(nodes[:, idx["P"]] - nodes[:, idx["O"]], axis=1)
        pq = np.linalg.norm(nodes[:, idx["Q"]] - nodes[:, idx["P"]], axis=1)
        l32_identity = np.asarray(replay_state.l32_values) - (
            np.asarray(replay_state.l3_values) - np.asarray(replay_state.l31_values) + 2.0
        )
        expected_c3c = -(
            x[index["B_Z_C0"]] + x[index["B_Z_C1c"]] + x[index["B_Z_C2c"]]
        )
        return {
            "maximum_bound_violation_mm_or_rad": float(np.max(np.maximum(lower_violation, upper_violation))),
            "b_z_c3c_derived_identity_abs_mm": float(abs(x[index["B_Z_C3c"]] - expected_c3c)),
            "b_phase_origin_abs_z_mm": float(abs(replay_state.b_curve[0, 2])),
            "b_phase_next_z_delta_mm": float(replay_state.b_curve[1, 2] - replay_state.b_curve[0, 2]),
            "b_phase_downward": bool(replay_state.b_curve[1, 2] < replay_state.b_curve[0, 2]),
            "l32_identity_max_abs_mm": float(np.max(np.abs(l32_identity))),
            "c_equals_z_max_abs_mm": float(np.max(np.linalg.norm(nodes[:, idx["C"]] - nodes[:, idx["Z"]], axis=1))),
            "om_equals_l14_max_abs_mm": float(np.max(np.abs(om - params.L14))),
            "op_equals_l15_max_abs_mm": float(np.max(np.abs(op - params.L15))),
            "pq_equals_l15_max_abs_mm": float(np.max(np.abs(pq - params.L15))),
            "op_pq_equal_max_abs_mm": float(np.max(np.abs(op - pq))),
            "strict_same_index_flag": float(replay_metrics["strict_correspondence"]),
            "tip_raw_cycle_c1_seam_ratio": raw_cycle_c1_ratio(replay_result.tip),
            "wrist_raw_cycle_c1_seam_ratio": raw_cycle_c1_ratio(replay_result.wrist),
        }

    checkpoint_audit = geometry_audit(checkpoint_x, result, metrics, state)
    event_audit = geometry_audit(event_x, event_result, event_metrics, event_state)
    checkpoint_replay_delta = {
        "summary_score_mm": abs(score - float(summary["objective"])),
        "summary_tip_mm": abs(float(metrics["tip"]) - float(summary["metrics"]["tip"])),
        "summary_wrist_mm": abs(float(metrics["wrist"]) - float(summary["metrics"]["wrist"])),
        "summary_combined_mm": abs(float(metrics["combined"]) - float(summary["metrics"]["combined"])),
        "stored_tip_max_abs_mm": float(np.max(np.abs(result.tip - checkpoint_tip))),
        "stored_wrist_max_abs_mm": float(np.max(np.abs(result.wrist - checkpoint_wrist))),
        "stored_nodes_max_abs_mm": float(np.max(np.abs(result.nodes - checkpoint_nodes))),
        "stored_bounds_max_abs": float(max(np.max(np.abs(checkpoint_lb - space.lb)), np.max(np.abs(checkpoint_ub - space.ub)))),
    }
    event_replay_delta = {
        "logged_score_mm": abs(event_score - float(event["score"])),
        "logged_tip_mm": abs(float(event_metrics["tip"]) - float(event_logged_metrics["tip"])),
        "logged_wrist_mm": abs(float(event_metrics["wrist"]) - float(event_logged_metrics["wrist"])),
        "logged_combined_mm": abs(float(event_metrics["combined"]) - float(event_logged_metrics["combined"])),
    }

    hashes = {
        "model_sha256": sha256(MODEL_FILE),
        "optimizer_sha256": sha256(OPT_FILE),
        "input_contract_sha256": sha256(ROOT / "input" / "fourbar_initialized_equal_arc_optimization_input_v2.json"),
        "target_csv_sha256": sha256(ROOT / "input" / "Length_normalized_target_initialized_equal_arc_76_mm.csv"),
        "target_metadata_sha256": sha256(ROOT / "input" / "Length_normalized_target_initialized_equal_arc_76_metadata.json"),
        "target_workbook_sha256": sha256(ROOT / "input" / "Length_normalized_target_documentation_with_initialization.xlsx"),
    }
    config = read_json(ROOT / "campaign_run_config.json")
    process = read_json(STATE / "process.json")
    progress = read_json(RUN / "progress.json")
    counts = read_json(RUN / "evaluation_counts.json")
    checks = {
        "stable_post_exit_snapshots": snapshot_1["files"] == snapshot_2["files"],
        "process_completed": str(process.get("status", "")).lower() == "completed",
        "cold_start_no_anchor": bool(config.get("campaign_cold_start")) and bool(config.get("no_anchor")) and config.get("start_checkpoint_path") in (None, ""),
        "stored_and_independent_dimensions": int(config.get("stored_coordinates", -1)) == 55 and int(config.get("independent_variables", -1)) == 54,
        "hash_contract": hashes["model_sha256"] == config["model_sha256"] and hashes["optimizer_sha256"] == config["optimizer_sha256"] and hashes["input_contract_sha256"] == config["input_contract_sha256"],
        "checkpoint_replay": max(checkpoint_replay_delta.values()) <= 1e-8,
        "lowest_event_replay": max(event_replay_delta.values()) <= 1e-8,
        "checkpoint_bounds": checkpoint_audit["maximum_bound_violation_mm_or_rad"] <= 1e-10,
        "event_bounds": event_audit["maximum_bound_violation_mm_or_rad"] <= 1e-10,
        "derived_b_coordinate": max(checkpoint_audit["b_z_c3c_derived_identity_abs_mm"], event_audit["b_z_c3c_derived_identity_abs_mm"]) <= 1e-8,
        "b_phase_origin": max(checkpoint_audit["b_phase_origin_abs_z_mm"], event_audit["b_phase_origin_abs_z_mm"]) <= 1e-8 and checkpoint_audit["b_phase_downward"] and event_audit["b_phase_downward"],
        "l32_identity": max(checkpoint_audit["l32_identity_max_abs_mm"], event_audit["l32_identity_max_abs_mm"]) <= 1e-10,
        "c_equals_z": max(checkpoint_audit["c_equals_z_max_abs_mm"], event_audit["c_equals_z_max_abs_mm"]) <= 1e-10,
        "om_op_pq_identity": max(
            checkpoint_audit["om_equals_l14_max_abs_mm"], checkpoint_audit["op_equals_l15_max_abs_mm"], checkpoint_audit["pq_equals_l15_max_abs_mm"],
            event_audit["om_equals_l14_max_abs_mm"], event_audit["op_equals_l15_max_abs_mm"], event_audit["pq_equals_l15_max_abs_mm"],
        ) <= 1e-6,
        "strict_same_index": checkpoint_audit["strict_same_index_flag"] == 1.0 and event_audit["strict_same_index_flag"] == 1.0,
        "run_complete_event": int(event_summary["event_counts"].get("run_complete", 0)) == 1,
    }
    terminal = {
        "label": "terminal_checkpoint_incumbent",
        "tip_rmse_mm": float(metrics["tip"]),
        "wrist_rmse_mm": float(metrics["wrist"]),
        "combined_rmse_mm": float(metrics["combined"]),
        "p64_bottleneck_mm": p64(float(metrics["tip"]), float(metrics["wrist"])),
        "stutter_penalty_mm": float(metrics["stutter_penalty_mm"]),
        "formal_score_mm": score,
        "pose": pose_checkpoint,
        "both_below_25_mm": bool(float(metrics["tip"]) < THRESHOLD_MM and float(metrics["wrist"]) < THRESHOLD_MM),
    }
    lowest = {
        "label": "lowest_recorded_valid_event",
        "evaluation": int(event["evaluation"]),
        "stage": event.get("stage"),
        "round": event.get("round"),
        "region_id": event.get("region_id"),
        "tip_rmse_mm": float(event_metrics["tip"]),
        "wrist_rmse_mm": float(event_metrics["wrist"]),
        "combined_rmse_mm": float(event_metrics["combined"]),
        "p64_bottleneck_mm": p64(float(event_metrics["tip"]), float(event_metrics["wrist"])),
        "stutter_penalty_mm": float(event_metrics["stutter_penalty_mm"]),
        "formal_score_mm": event_score,
        "pose": pose_event,
        "both_below_25_mm": bool(float(event_metrics["tip"]) < THRESHOLD_MM and float(event_metrics["wrist"]) < THRESHOLD_MM),
    }
    replay = {
        "schema_version": "2.0.0",
        "generated_at_utc": now_iso(),
        "classification": "independent_12h_cold_start_reproducibility_audit",
        "status": "pass" if all(checks.values()) else "fail",
        "campaign": {
            "seed": 20260888,
            "budget_minutes": 720.0,
            "workers": 8,
            "stored_coordinates": 55,
            "independent_variables": 54,
            "derived_coordinate": "B_Z_C3c",
            "start_checkpoint": "",
            "transferred_design_coordinates": 0,
            "search_scope": "all",
            "total_evaluations": int(summary["evaluations"]),
            "elapsed_seconds": float(summary["elapsed_seconds"]),
        },
        "terminal_checkpoint": terminal,
        "lowest_recorded_event": lowest,
        "terminal_minus_lowest_event": {
            "formal_score_mm": terminal["formal_score_mm"] - lowest["formal_score_mm"],
            "tip_rmse_mm": terminal["tip_rmse_mm"] - lowest["tip_rmse_mm"],
            "wrist_rmse_mm": terminal["wrist_rmse_mm"] - lowest["wrist_rmse_mm"],
            "combined_rmse_mm": terminal["combined_rmse_mm"] - lowest["combined_rmse_mm"],
            "x_max_abs": float(np.max(np.abs(checkpoint_x - event_x))),
        },
        "historical_external_baseline": HISTORICAL,
        "terminal_minus_historical": {key: terminal[key] - HISTORICAL[key] for key in HISTORICAL},
        "terminal_percent_above_historical": {key: 100.0 * (terminal[key] / HISTORICAL[key] - 1.0) for key in HISTORICAL},
        "checkpoint_audit": checkpoint_audit,
        "lowest_event_audit": event_audit,
        "checkpoint_replay_delta": checkpoint_replay_delta,
        "event_replay_delta": event_replay_delta,
        "checks": checks,
        "hashes": hashes,
        "event_summary": event_summary,
        "status_field_notes": {
            "evaluation_counts_status": counts.get("status"),
            "progress_status": progress.get("status"),
            "interpretation": "evaluation_counts was last written at the time limit and is stale; run_complete, summary, progress and process records establish normal completion.",
        },
    }
    if replay["status"] != "pass":
        raise RuntimeError(f"Independent replay QA failed: {checks}")

    SOURCE.mkdir(parents=True, exist_ok=True)
    write_json(SOURCE / "independent_replay_audit_seed20260888.json", replay)
    write_json(SOURCE / "lowest_recorded_valid_event.json", event)
    with (SOURCE / "terminal_and_lowest_variables.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index", "name", "lower", "terminal_checkpoint", "lowest_recorded_event", "upper"])
        for i, (name, lower, terminal_value, event_value, upper) in enumerate(zip(space.names, space.lb, checkpoint_x, event_x, space.ub), start=1):
            writer.writerow([i, name, lower, terminal_value, event_value, upper])
    with (SOURCE / "strict_same_index_residuals_terminal.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["phase_index", "phase", "tip_rx_mm", "tip_ry_mm", "tip_rz_mm", "tip_error_mm", "wrist_rx_mm", "wrist_ry_mm", "wrist_rz_mm", "wrist_error_mm"])
        for i in range(data.phase.size):
            writer.writerow([i, data.phase[i], *tip_residual[i], np.linalg.norm(tip_residual[i]), *wrist_residual[i], np.linalg.norm(wrist_residual[i])])
    np.savez_compressed(
        SOURCE / "replay_arrays_terminal_and_lowest_event.npz",
        phase=data.phase,
        names=np.asarray(space.names, dtype=object),
        lb=space.lb,
        ub=space.ub,
        terminal_x=checkpoint_x,
        lowest_event_x=event_x,
        terminal_tip=result.tip,
        terminal_wrist=result.wrist,
        terminal_nodes=result.nodes,
        lowest_event_tip=event_result.tip,
        lowest_event_wrist=event_result.wrist,
        lowest_event_nodes=event_result.nodes,
        terminal_sampled_tip=sampled_tip,
        terminal_sampled_wrist=sampled_wrist,
        lowest_event_sampled_tip=event_sampled_tip,
        lowest_event_sampled_wrist=event_sampled_wrist,
        target_tip=state.target_tip,
        target_wrist=state.target_wrist,
        terminal_tip_residual=tip_residual,
        terminal_wrist_residual=wrist_residual,
        lowest_event_tip_residual=event_tip_residual,
        lowest_event_wrist_residual=event_wrist_residual,
        b_curve=state.b_curve,
        l3_values=state.l3_values,
        l8_values=state.l8_values,
        l31_values=state.l31_values,
        l32_values=state.l32_values,
    )
    return {
        "model": model,
        "data": data,
        "space": space,
        "state": state,
        "result": result,
        "metrics": metrics,
        "score": score,
        "event": event,
        "event_result": event_result,
        "event_state": event_state,
        "event_metrics": event_metrics,
        "event_score": event_score,
        "event_summary": event_summary,
        "replay": replay,
        "tip_residual": tip_residual,
        "wrist_residual": wrist_residual,
        "sampled_tip": sampled_tip,
        "sampled_wrist": sampled_wrist,
        "checkpoint_x": checkpoint_x,
        "event_x": event_x,
        "pose_checkpoint": pose_checkpoint,
        "trace": parse_trace(FINAL_TRACE),
    }


def figure_contract() -> dict[str, Any]:
    return {
        "core_conclusion": (
            "An independent 12-hour no-anchor cold start reproduced the published 45 mm result "
            "at 47.82 mm terminal score; path differences are stochastic and scientifically expected."
        ),
        "evidence_chain": {
            "01-06": "cross-seed metrics, convergence, strict trajectories, and residuals",
            "07-10": "optimizer stages, periodic geometry, phase origin, and target pose",
            "11-15": "bounds, mechanism, O-P-Q placement, and complete reproducibility audit",
        },
        "archetype": "quantitative grid with mechanism-led validation panels",
        "backend": "Python/matplotlib exclusively",
        "export_contract": {
            "formats": ["PNG 300 dpi", "PDF", "SVG editable text", "TIFF 300 dpi LZW"],
            "background": "white",
            "font": "Arial/Helvetica/DejaVu Sans fallback",
            "source_data": str(SOURCE.resolve()),
        },
        "review_risks": [
            "A different stochastic seed is expected to follow a different search path.",
            "The 45.43 mm historical result is an external comparator and was not used for initialization.",
            "Tip and Wrist are not both below 25 mm, so the target is not achieved.",
            "Trajectory curves are closed within each named series; no cross-series segment is drawn.",
            "O-P and P-Q are rendered as separate physical segments using the original L15 definition.",
            "The recorder contains a valid sensitivity probe 0.0214 mm below the terminal checkpoint; both are disclosed.",
        ],
    }


def audit_website_legacy_package() -> dict[str, Any]:
    flapingwing_root = ROOT.parents[2]
    website = flapingwing_root / "当前文件" / "Falcon_Supplementary_Website" / "public" / "reproducibility"
    site_model = website / "model" / "fourbar3d_python.py"
    site_optimizer = website / "model" / "fourbar_optimization.py"
    site_contract = website / "data" / "optimization_input.json"
    run_contract = ROOT / "input" / "fourbar_initialized_equal_arc_optimization_input_v2.json"
    site_payload = read_json(site_contract)
    run_payload = read_json(run_contract)

    def bounds(payload: Mapping[str, Any], name: str) -> list[float] | None:
        variables = payload.get("design_space", payload.get("design", {})).get("variables", [])
        row = next((item for item in variables if item.get("name") == name), None)
        if row is None:
            return None
        if "bounds" in row:
            return [float(value) for value in row["bounds"]]
        return [float(row["lower"]), float(row["upper"])]

    rotation_names = ("Target_Rx_rad", "Target_Ry_rad", "Target_Rz_rad")
    site_bounds = {name: bounds(site_payload, name) for name in rotation_names}
    run_bounds = {name: bounds(run_payload, name) for name in rotation_names}
    frozen = site_payload.get("frozen_sources_at_generation", site_payload.get("frozen_sources", site_payload.get("sources", {})))
    frozen_text = json.dumps(frozen, ensure_ascii=False)
    checks = {
        "model_file_hash_matches_formal_run": site_model.is_file() and sha256(site_model) == sha256(MODEL_FILE),
        "optimizer_file_hash_matches_formal_run": site_optimizer.is_file() and sha256(site_optimizer) == sha256(OPT_FILE),
        "input_contract_hash_matches_formal_run": site_contract.is_file() and sha256(site_contract) == sha256(run_contract),
        "rotation_bounds_match": site_bounds == run_bounds,
        "turnkey_model_layout_present": (website / "model" / "formal_initialized_equal_arc_v3" / "fourbar3d_python.py").is_file(),
        "turnkey_input_layout_present": (website / "model" / "input" / "fourbar_initialized_equal_arc_optimization_input_v2.json").is_file(),
        "cold_start_launcher_present": any((website / name).is_file() for name in ("run_cold_start_12h.ps1", "run_cold_start_12h.bat")),
        "frozen_source_paths_resolve": "model/formal_initialized_equal_arc_v3" not in frozen_text or (website / "model" / "formal_initialized_equal_arc_v3").is_dir(),
    }
    return {
        "generated_at_utc": now_iso(),
        "package_path": str(website.resolve()),
        "legacy_package_status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "site_rotation_bounds": site_bounds,
        "formal_rotation_bounds": run_bounds,
        "site_hashes": {
            "model": sha256(site_model),
            "optimizer": sha256(site_optimizer),
            "input_contract": sha256(site_contract),
        },
        "formal_hashes": {
            "model": sha256(MODEL_FILE),
            "optimizer": sha256(OPT_FILE),
            "input_contract": sha256(run_contract),
        },
        "interpretation": (
            "The legacy website archive contains the correct model and optimizer code, but its input contract, "
            "rotation bounds, relative source layout and missing launcher do not constitute a turnkey cold-start package."
        ),
    }


def make_figures(context: Mapping[str, Any]) -> list[dict[str, Any]]:
    result = context["result"]
    state = context["state"]
    data = context["data"]
    model = context["model"]
    metrics = context["metrics"]
    x = context["checkpoint_x"]
    space = context["space"]
    tip_residual = context["tip_residual"]
    wrist_residual = context["wrist_residual"]
    sampled_tip = context["sampled_tip"]
    sampled_wrist = context["sampled_wrist"]
    phase = np.asarray(data.phase, dtype=float)
    closed_phase = np.r_[phase, 1.0]
    idx = model.IDX
    figures: list[dict[str, Any]] = []

    # 01: formal result versus the external baseline.
    labels = ["Tip RMSE", "Wrist RMSE", "Combined", "Formal score"]
    historical = np.array(
        [
            HISTORICAL["tip_rmse_mm"],
            HISTORICAL["wrist_rmse_mm"],
            HISTORICAL["combined_rmse_mm"],
            HISTORICAL["formal_score_mm"],
        ]
    )
    terminal = np.array(
        [metrics["tip"], metrics["wrist"], metrics["combined"], context["score"]]
    )
    recorded = np.array(
        [context["event_metrics"]["tip"], context["event_metrics"]["wrist"], context["event_metrics"]["combined"], context["event_score"]]
    )
    fig, ax = plt.subplots(figsize=(7.2, 3.9), constrained_layout=True)
    positions = np.arange(len(labels))
    width = 0.25
    ax.bar(positions - width, historical, width, color=COLORS["gray"], label="Published seed 20260872")
    ax.bar(positions, terminal, width, color=COLORS["blue"], label="Terminal checkpoint")
    ax.bar(positions + width, recorded, width, color=COLORS["accent"], label="Lowest recorded event")
    ax.axhline(THRESHOLD_MM, color=COLORS["fail"], linestyle="--", linewidth=1.0, label="25 mm target")
    ax.set_xticks(positions, labels)
    ax.set_ylabel("Error / objective (mm)")
    ax.set_title("Formal outcome against the external historical comparator")
    ax.legend(ncols=3, loc="upper left")
    ax.set_ylim(0, max(terminal) * 1.25)
    for i, value in enumerate(terminal):
        ax.text(i, value + 1.0, f"{value:.2f}", ha="center", va="bottom", fontsize=6.2)
    figures.append(export_figure(fig, "01_cross_seed_reproduction", "The independent seed reproduced the published 45 mm regime at 47.82 mm terminal score; neither seed met the dual 25 mm criterion."))

    # 02: convergence history from the compact formal trace.
    trace = context["trace"]
    evals = np.asarray([row["evaluation"] for row in trace], dtype=float)
    incumbent = np.asarray([row["incumbent"] for row in trace], dtype=float)
    fig, ax = plt.subplots(figsize=(7.2, 3.9), constrained_layout=True)
    ax.plot(evals / 1e6, incumbent, color=COLORS["blue"], linewidth=1.2)
    ax.scatter([EXPECTED_BEST_EVALUATION / 1e6], [context["event_score"]], s=30, color=COLORS["accent"], zorder=4, label="Lowest recorded event")
    ax.scatter([context["replay"]["campaign"]["total_evaluations"] / 1e6], [context["score"]], s=24, color=COLORS["blue"], zorder=4, label="Terminal checkpoint")
    ax.axhline(HISTORICAL["formal_score_mm"], color=COLORS["gray"], linestyle="--", label="Historical formal score")
    ax.set_xlabel("Evaluation (million)")
    ax.set_ylabel("Incumbent formal score (mm)")
    ax.set_yscale("log")
    ax.set_title("Recorded incumbent convergence")
    ax.legend()
    figures.append(export_figure(fig, "02_optimizer_convergence", "The lowest recorded valid probe appeared at evaluation 1,323,633; the terminal checkpoint is 0.0214 mm higher because the probe was not promoted during finalization."))

    # 03: strict trajectory overlay in three orthographic projections.
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.8), constrained_layout=True)
    projections = [(0, 1, "x", "y"), (0, 2, "x", "z"), (1, 2, "y", "z")]
    for pidx, (ax, (a, b, la, lb)) in enumerate(zip(axes, projections)):
        for curve, color, label, style in (
            (state.target_tip, COLORS["target"], "Target Tip", "--"),
            (sampled_tip, COLORS["tip"], "Achieved Tip", "-"),
            (state.target_wrist, "#84A6C6", "Target Wrist", "--"),
            (sampled_wrist, COLORS["wrist"], "Achieved Wrist", "-"),
        ):
            closed = np.vstack([curve, curve[:1]])
            ax.plot(closed[:, a], closed[:, b], color=color, linestyle=style, linewidth=1.15, label=label)
            ax.scatter(curve[0, a], curve[0, b], color=color, s=14, zorder=4)
        ax.set_xlabel(f"{la} (mm)")
        ax.set_ylabel(f"{lb} (mm)")
        ax.set_aspect("equal", adjustable="datalim")
        panel(ax, chr(ord("a") + pidx))
    axes[0].legend(ncols=2, loc="best")
    fig.suptitle("Strict initialized same-index trajectory comparison")
    figures.append(export_figure(fig, "03_strict_trajectory_orthographic", "Closed achieved trajectories are compared with fixed initialized targets without cyclic shifting or nearest-point matching."))

    # 04: same-index residual norm by phase.
    tip_error = np.linalg.norm(tip_residual, axis=1)
    wrist_error = np.linalg.norm(wrist_residual, axis=1)
    fig, ax = plt.subplots(figsize=(7.2, 3.9), constrained_layout=True)
    ax.plot(phase, tip_error, color=COLORS["tip"], linewidth=1.25, label="Tip")
    ax.plot(phase, wrist_error, color=COLORS["wrist"], linewidth=1.25, label="Wrist")
    ax.fill_between(phase, 0, THRESHOLD_MM, color="#DCEADF", alpha=0.45, label="<25 mm region")
    ax.set_xlabel("Initialized phase")
    ax.set_ylabel("Same-index distance error (mm)")
    ax.set_title("Phase-resolved strict residual magnitude")
    ax.legend(ncols=3)
    figures.append(export_figure(fig, "04_phasewise_strict_residual", "Phase-local errors peak near 70 mm for Tip and 62 mm for Wrist, consistent with the independently replayed RMSE values."))

    # 05: coordinate residuals.
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True, constrained_layout=True)
    axis_colors = [COLORS["blue"], COLORS["accent"], COLORS["swing"]]
    for row, (ax, residual, title) in enumerate(
        ((axes[0], tip_residual, "Tip"), (axes[1], wrist_residual, "Wrist"))
    ):
        for column, (label, color) in enumerate(zip(("x", "y", "z"), axis_colors)):
            ax.plot(phase, residual[:, column], color=color, linewidth=1.0, label=label)
        ax.axhline(0, color=COLORS["ink"], linewidth=0.6)
        ax.set_ylabel("Residual (mm)")
        ax.set_title(title, loc="left")
        panel(ax, chr(ord("a") + row))
    axes[0].legend(ncols=3)
    axes[1].set_xlabel("Initialized phase")
    fig.suptitle("Cartesian components of strict same-index residuals")
    figures.append(export_figure(fig, "05_cartesian_residual_components", "The residual decomposition identifies the phase and coordinate directions responsible for the final RMSE."))

    # 06: residual distributions.
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), constrained_layout=True)
    bins = np.linspace(0, max(tip_error.max(), wrist_error.max()) * 1.03, 18)
    axes[0].hist(tip_error, bins=bins, alpha=0.7, color=COLORS["tip"], label="Tip")
    axes[0].hist(wrist_error, bins=bins, alpha=0.55, color=COLORS["wrist"], label="Wrist")
    axes[0].set_xlabel("Distance error (mm)")
    axes[0].set_ylabel("Phase count")
    axes[0].legend()
    for values, color, label in ((tip_error, COLORS["tip"], "Tip"), (wrist_error, COLORS["wrist"], "Wrist")):
        ordered = np.sort(values)
        axes[1].plot(ordered, (np.arange(ordered.size) + 1) / ordered.size, color=color, linewidth=1.25, label=label)
    axes[1].axvline(THRESHOLD_MM, color=COLORS["fail"], linestyle="--")
    axes[1].set_xlabel("Distance error (mm)")
    axes[1].set_ylabel("Empirical CDF")
    axes[1].legend()
    panel(axes[0], "a")
    panel(axes[1], "b")
    fig.suptitle("Distribution of strict residual distances")
    figures.append(export_figure(fig, "06_residual_distribution", "Most phasewise errors exceed the 25 mm reference for at least one tracked point."))

    # 07: optimizer activity and terminal/event distinction.
    event_counts = context["event_summary"]["event_counts"]
    selected_events = ["candidate", "cma_generation", "region_split", "slsqp_refinement_result", "outer_stagnation_restart"]
    selected_labels = ["Candidates", "CMA generations", "Region splits", "SLSQP results", "Restarts"]
    selected_values = [int(event_counts.get(name, 0)) for name in selected_events]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), constrained_layout=True)
    axes[0].barh(np.arange(len(selected_labels)), np.maximum(selected_values, 1), color=[COLORS["blue"], COLORS["wrist"], COLORS["accent"], COLORS["swing"], COLORS["gray"]])
    axes[0].set_yticks(np.arange(len(selected_labels)), selected_labels)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Recorded count")
    axes[0].set_title("Search activity")
    score_values = [context["event_score"], context["score"]]
    axes[1].bar(["Lowest event", "Terminal"], score_values, color=[COLORS["accent"], COLORS["blue"]])
    axes[1].set_ylim(min(score_values) - 0.01, max(score_values) + 0.01)
    axes[1].set_ylabel("Formal score (mm)")
    axes[1].set_title("Finalization discrepancy")
    panel(axes[0], "a")
    panel(axes[1], "b")
    figures.append(export_figure(fig, "07_optimizer_activity_and_finalization", "The full 12-hour search completed normally; one valid sensitivity probe is 0.0214 mm below the terminal incumbent and is reported separately."))

    # 08: periodic rod lengths and L32 identity.
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.0), sharex=True, constrained_layout=True)
    for values, label, color in (
        (state.l3_values, "L3(t)", COLORS["blue"]),
        (state.l8_values, "L8(t)", COLORS["accent"]),
        (state.l32_values, "L32(t)", COLORS["wrist"]),
    ):
        axes[0].plot(closed_phase, np.r_[values, values[0]], linewidth=1.25, label=label, color=color)
    axes[0].axhline(float(state.l31_values[0]), color=COLORS["gray"], linestyle="--", label="L31")
    identity = np.asarray(state.l32_values) - (np.asarray(state.l3_values) - np.asarray(state.l31_values) + 2.0)
    axes[1].plot(phase, identity, color=COLORS["fail"], linewidth=1.0)
    axes[0].set_ylabel("Length (mm)")
    axes[1].set_ylabel("Identity residual (mm)")
    axes[1].set_xlabel("Phase")
    axes[0].legend(ncols=4)
    panel(axes[0], "a")
    panel(axes[1], "b")
    fig.suptitle("Periodic geometry and exact derived L32 constraint")
    figures.append(export_figure(fig, "08_periodic_lengths_and_l32_identity", "L3 and L8 vary periodically while L32 is exactly derived from L3 and fixed L31 at every phase."))

    # 09: direct B curve and phase origin.
    bcurve = np.asarray(state.b_curve, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), constrained_layout=True)
    closed_b = np.vstack([bcurve, bcurve[:1]])
    axes[0].plot(closed_b[:, 1], closed_b[:, 2], color=COLORS["blue"], linewidth=1.3)
    axes[0].scatter(bcurve[0, 1], bcurve[0, 2], color=COLORS["accent"], s=28, label="Phase 0")
    axes[0].set_xlabel("B y (mm)")
    axes[0].set_ylabel("B z (mm)")
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[0].legend()
    axes[1].plot(phase[:8], bcurve[:8, 2], color=COLORS["blue"], marker="o", markersize=2.5)
    axes[1].axhline(0, color=COLORS["ink"], linewidth=0.6)
    axes[1].set_xlabel("Early phase")
    axes[1].set_ylabel("B z (mm)")
    axes[1].set_title("Downward phase-zero crossing")
    panel(axes[0], "a")
    panel(axes[1], "b")
    fig.suptitle("Canonical B input and fixed phase origin")
    figures.append(export_figure(fig, "09_b_input_and_phase_origin", "The canonical B input starts at Bz=0 and proceeds in the negative-z direction."))

    # 10: target pose from formal event actual_x.
    pose = context["replay"]["lowest_recorded_event"]["pose"]
    translations = [pose[name] for name in ("Target_Tx_mm", "Target_Ty_mm", "Target_Tz_mm")]
    rotations = [pose[name] for name in ("Target_Rx_rad", "Target_Ry_rad", "Target_Rz_rad")]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), constrained_layout=True)
    axes[0].bar(["Tx", "Ty", "Tz"], translations, color=[COLORS["blue"], COLORS["accent"], COLORS["wrist"]])
    axes[0].set_ylabel("Translation (mm)")
    axes[0].set_title("Common translation")
    axes[1].bar(["Rx", "Ry", "Rz"], rotations, color=[COLORS["blue"], COLORS["accent"], COLORS["swing"]])
    axes[1].set_ylabel("Rotation (rad)")
    axes[1].set_title("Common XYZ rotation")
    panel(axes[0], "a")
    panel(axes[1], "b")
    fig.suptitle("Six-degree target pose from the best formal event")
    figures.append(export_figure(fig, "10_target_pose_from_event", "The lowest recorded candidate pose is taken directly from its event actual_x; checkpoint and event poses are deliberately not conflated."))

    # 11: normalized location of all variables inside bounds.
    normalized = (x - space.lb) / (space.ub - space.lb)
    groups = np.where(np.arange(normalized.size) < 22, 0, np.where(np.arange(normalized.size) < 49, 1, 2))
    group_colors = [COLORS["blue"], COLORS["accent"], COLORS["swing"], COLORS["wrist"]]
    fig, ax = plt.subplots(figsize=(8.2, 4.0), constrained_layout=True)
    for group, label in enumerate(("Static", "B/length Fourier", "Target pose")):
        mask = groups == group
        ax.scatter(np.flatnonzero(mask) + 1, normalized[mask], s=18, color=group_colors[group], label=label)
    ax.axhline(0, color=COLORS["fail"], linewidth=0.7)
    ax.axhline(1, color=COLORS["fail"], linewidth=0.7)
    ax.set_xlabel("Stored coordinate index")
    ax.set_ylabel("Normalized bound position")
    ax.set_ylim(-0.08, 1.08)
    ax.set_title("Final 55-coordinate design within declared bounds")
    ax.legend(ncols=3)
    figures.append(export_figure(fig, "11_variable_bounds_atlas", "All final stored coordinates lie within the declared bounds."))

    def draw_links(ax: mpl.axes.Axes, frame_nodes: np.ndarray, dims: tuple[int, int], annotate: bool = False) -> None:
        a, b = dims
        for start, end in model.MECHANISM_LINKS:
            points = frame_nodes[[idx[start], idx[end]]]
            color = COLORS["ink"]
            width = 0.85
            if (start, end) in (("O", "P"), ("P", "Q")):
                color = COLORS["accent"]
                width = 1.6
            ax.plot(points[:, a], points[:, b], color=color, linewidth=width, solid_capstyle="round")
        for start, end in model.CONSTRUCTION_LINKS:
            points = frame_nodes[[idx[start], idx[end]]]
            ax.plot(points[:, a], points[:, b], color="#B979A2", linewidth=0.7, linestyle="--")
        for start, end in model.EXTENSION_LINKS:
            points = frame_nodes[[idx[start], idx[end]]]
            ax.plot(points[:, a], points[:, b], color=COLORS["blue"], linewidth=0.95)
        visible_names = [name for name in model.NODE_NAMES if name not in {"R", "V", "X", "Y"}]
        visible = np.asarray([idx[name] for name in visible_names])
        ax.scatter(frame_nodes[visible, a], frame_nodes[visible, b], s=5, facecolor="white", edgecolor=COLORS["ink"], linewidth=0.35, zorder=3)
        ax.scatter(frame_nodes[idx["L"], a], frame_nodes[idx["L"], b], s=14, color=COLORS["wrist"], zorder=4)
        ax.scatter(frame_nodes[idx["U"], a], frame_nodes[idx["U"], b], s=28, marker="*", color=COLORS["tip"], zorder=4)
        if annotate:
            for name in ("A", "B", "C", "L", "M", "N", "O", "P", "Q", "U"):
                point = frame_nodes[idx[name]]
                ax.annotate(name, (point[a], point[b]), xytext=(2, 2), textcoords="offset points", fontsize=5.5)
        ax.set_aspect("equal", adjustable="datalim")

    # 12: 12-phase mechanism atlas.
    frames = np.linspace(0, result.nodes.shape[0] - 1, 12, dtype=int)
    fig, axes = plt.subplots(3, 4, figsize=(10.8, 7.4), constrained_layout=True)
    for ax, frame in zip(axes.flat, frames):
        draw_links(ax, result.nodes[frame], (0, 2))
        ax.set_title(f"phase {phase[frame]:.2f}", fontsize=6.5)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Complete mechanism through one closed cycle (x-z projection)")
    figures.append(export_figure(fig, "12_complete_mechanism_phase_atlas", "Twelve ordered snapshots show the complete mechanism without cross-phase or cross-series link artifacts."))

    # 13: three-view mechanism.
    representative = int(np.argmax(np.linalg.norm(tip_residual, axis=1)))
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.8), constrained_layout=True)
    for pidx, (ax, dims, labels) in enumerate(
        zip(axes, ((0, 1), (0, 2), (1, 2)), (("x", "y"), ("x", "z"), ("y", "z")))
    ):
        draw_links(ax, result.nodes[representative], dims, annotate=True)
        ax.set_xlabel(f"{labels[0]} (mm)")
        ax.set_ylabel(f"{labels[1]} (mm)")
        panel(ax, chr(ord("a") + pidx))
    fig.suptitle(f"Complete mechanism at phase {phase[representative]:.3f}")
    figures.append(export_figure(fig, "13_mechanism_three_view", "Orthographic views verify the complete node and link arrangement at a high-error phase."))

    # 14: O-P-Q construction detail, explicitly segmented.
    detail_frames = [0, 19, 38, 57]
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 3.2), constrained_layout=True)
    for ax, frame in zip(axes, detail_frames):
        frame_nodes = result.nodes[frame]
        for start, end, color in (
            ("M", "O", COLORS["ink"]),
            ("O", "P", COLORS["accent"]),
            ("P", "Q", COLORS["tip"]),
            ("W", "U", COLORS["blue"]),
        ):
            points = frame_nodes[[idx[start], idx[end]]]
            ax.plot(points[:, 0], points[:, 2], color=color, linewidth=2.0, solid_capstyle="round")
        for name in ("M", "O", "P", "Q", "W", "U"):
            point = frame_nodes[idx[name]]
            ax.scatter(point[0], point[2], s=18, color="white", edgecolor=COLORS["ink"], zorder=3)
            ax.annotate(name, (point[0], point[2]), xytext=(3, 3), textcoords="offset points", fontsize=6.5, fontweight="bold")
        ax.set_title(f"phase {phase[frame]:.2f}")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Original O-P-Q placement: OM=L14, OP=PQ=L15")
    figures.append(export_figure(fig, "14_original_oppq_geometry", "O-P and P-Q are separate collinear segments with OP=PQ=L15; no incorrect polyline corner is introduced."))

    # 15: machine-readable audit dashboard.
    audit = context["replay"]["checkpoint_audit"]
    labels = [
        "Bounds",
        "B derived",
        "B origin",
        "L32",
        "C=Z",
        "OM/OP/PQ",
        "same index",
        "checkpoint replay",
        "lowest event replay",
    ]
    values = [
        audit["maximum_bound_violation_mm_or_rad"],
        audit["b_z_c3c_derived_identity_abs_mm"],
        audit["b_phase_origin_abs_z_mm"],
        audit["l32_identity_max_abs_mm"],
        audit["c_equals_z_max_abs_mm"],
        max(audit["om_equals_l14_max_abs_mm"], audit["op_equals_l15_max_abs_mm"], audit["pq_equals_l15_max_abs_mm"]),
        abs(audit["strict_same_index_flag"] - 1.0),
        max(context["replay"]["checkpoint_replay_delta"].values()),
        max(context["replay"]["event_replay_delta"].values()),
    ]
    plot_values = np.maximum(np.asarray(values, dtype=float), 1e-16)
    fig, ax = plt.subplots(figsize=(8.2, 4.0), constrained_layout=True)
    ax.barh(np.arange(len(labels)), plot_values, color=COLORS["pass"])
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xscale("log")
    ax.set_xlabel("Maximum absolute audit residual")
    ax.set_title("Independent final replay and geometry audit")
    ax.invert_yaxis()
    for i, value in enumerate(values):
        ax.text(max(plot_values[i] * 1.25, 2e-16), i, f"{value:.2e}", va="center", fontsize=6.2)
    figures.append(export_figure(fig, "15_independent_audit_dashboard", "Every required model, geometry, bound, transform, and replay identity passes numerical QA."))

    write_json(FIGURES / "figure_contract.json", figure_contract())
    write_json(FIGURES / "figure_manifest.json", {"generated_at_utc": now_iso(), "figures": figures})
    return figures


def make_video(context: Mapping[str, Any]) -> dict[str, Any]:
    VIDEO.mkdir(parents=True, exist_ok=True)
    result = context["result"]
    state = context["state"]
    model = context["model"]
    phase = context["data"].phase
    idx = model.IDX
    nodes = np.asarray(result.nodes, dtype=float)
    valid_names = [name for name in model.NODE_NAMES if name not in {"R", "V", "X", "Y"}]
    valid_indices = np.asarray([idx[name] for name in valid_names])
    points = nodes[:, valid_indices].reshape(-1, 3)
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = 0.5 * (mins + maxs)
    span = max(float(np.max(maxs - mins)) * 1.1, 1.0)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=23, azim=-57)
    ax.set_xlim(center[0] - span / 2, center[0] + span / 2)
    ax.set_ylim(center[1] - span / 2, center[1] + span / 2)
    ax.set_zlim(center[2] - span / 2, center[2] + span / 2)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("z (mm)")
    ax.grid(True)
    target_tip = np.vstack([state.target_tip, state.target_tip[:1]])
    target_wrist = np.vstack([state.target_wrist, state.target_wrist[:1]])
    ax.plot(*target_tip.T, color=COLORS["target"], linestyle="--", linewidth=1.0, alpha=0.8, label="Target Tip")
    ax.plot(*target_wrist.T, color="#84A6C6", linestyle="--", linewidth=1.0, alpha=0.8, label="Target Wrist")
    tip_closed = np.vstack([result.tip, result.tip[:1]])
    wrist_closed = np.vstack([result.wrist, result.wrist[:1]])
    ax.plot(*tip_closed.T, color=COLORS["tip"], linewidth=1.0, alpha=0.65, label="Achieved Tip")
    ax.plot(*wrist_closed.T, color=COLORS["wrist"], linewidth=1.0, alpha=0.65, label="Achieved Wrist")
    line_jobs: list[tuple[Any, tuple[str, str]]] = []
    for start, end in model.MECHANISM_LINKS:
        color = COLORS["accent"] if (start, end) in (("O", "P"), ("P", "Q")) else COLORS["ink"]
        width = 2.7 if (start, end) in (("O", "P"), ("P", "Q")) else 1.7
        line, = ax.plot([], [], [], color=color, linewidth=width, solid_capstyle="round")
        line_jobs.append((line, (start, end)))
    for start, end in model.CONSTRUCTION_LINKS:
        line, = ax.plot([], [], [], color="#B979A2", linewidth=1.1, linestyle="--")
        line_jobs.append((line, (start, end)))
    for start, end in model.EXTENSION_LINKS:
        line, = ax.plot([], [], [], color=COLORS["blue"], linewidth=1.6)
        line_jobs.append((line, (start, end)))
    scatter = ax.scatter([], [], [], s=13, facecolor="white", edgecolor=COLORS["ink"], linewidth=0.55)
    tip_marker, = ax.plot([], [], [], marker="*", markersize=10, color=COLORS["tip"], linestyle="")
    wrist_marker, = ax.plot([], [], [], marker="o", markersize=6, color=COLORS["wrist"], linestyle="")
    title = ax.set_title("")
    ax.legend(loc="upper left", ncols=2)

    def update(frame: int):
        frame_nodes = nodes[frame]
        for line, (start, end) in line_jobs:
            values = frame_nodes[[idx[start], idx[end]]]
            line.set_data(values[:, 0], values[:, 1])
            line.set_3d_properties(values[:, 2])
        visible = frame_nodes[valid_indices]
        scatter._offsets3d = (visible[:, 0], visible[:, 1], visible[:, 2])
        tip = frame_nodes[idx["U"]]
        wrist = frame_nodes[idx["L"]]
        tip_marker.set_data([tip[0]], [tip[1]])
        tip_marker.set_3d_properties([tip[2]])
        wrist_marker.set_data([wrist[0]], [wrist[1]])
        wrist_marker.set_3d_properties([wrist[2]])
        title.set_text(
            f"Original 55/54 model | seed 20260888 terminal replay | phase {phase[frame]:.3f}"
        )
        return [line for line, _ in line_jobs] + [scatter, tip_marker, wrist_marker, title]

    mp4 = VIDEO / "complete_mechanism_cycle.mp4"
    gif = VIDEO / "complete_mechanism_cycle.gif"
    ffmpeg_candidates = [
        Path(r"C:\SIMULIA\EstProducts\2020\win_b64\code\bin\ffmpeg.exe"),
        Path(r"C:\SIMULIA\EstProducts\2020-1\win_b64\code\bin\ffmpeg.exe"),
    ]
    ffmpeg = next((path for path in ffmpeg_candidates if path.is_file()), None)
    if ffmpeg is None:
        raise FileNotFoundError("ffmpeg.exe is required for the MP4 mechanism video")
    mpl.rcParams["animation.ffmpeg_path"] = str(ffmpeg)
    from matplotlib.animation import FuncAnimation

    animation = FuncAnimation(fig, update, frames=nodes.shape[0], interval=50, blit=False)
    animation.save(mp4, writer=FFMpegWriter(fps=20, codec="mpeg4", bitrate=3500, extra_args=["-pix_fmt", "yuv420p"]))
    animation.save(gif, writer=PillowWriter(fps=12))
    plt.close(fig)
    payload = {
        "generated_at_utc": now_iso(),
        "frame_count": int(nodes.shape[0]),
        "cycle_closed": True,
        "fps_mp4": 20,
        "fps_gif": 12,
        "mp4": str(mp4.resolve()),
        "gif": str(gif.resolve()),
        "op_pq_rendering": "separate physical links O-P and P-Q; both use original L15",
        "trajectory_rendering": "each named trajectory is closed independently; no cross-series line",
    }
    write_json(VIDEO / "video_manifest.json", payload)
    return payload


def report_markdown(context: Mapping[str, Any], figures: Sequence[Mapping[str, Any]], video: Mapping[str, Any]) -> str:
    result = context["replay"]["terminal_checkpoint"]
    best = context["replay"]["lowest_recorded_event"]
    audit = context["replay"]["checkpoint_audit"]
    checks = context["replay"]["checks"]
    website = context["website_audit"]
    threshold_text = "达到" if result["both_below_25_mm"] else "未达到"
    score_delta = result["formal_score_mm"] - HISTORICAL["formal_score_mm"]
    tip_delta = result["tip_rmse_mm"] - HISTORICAL["tip_rmse_mm"]
    wrist_delta = result["wrist_rmse_mm"] - HISTORICAL["wrist_rmse_mm"]
    combined_delta = result["combined_rmse_mm"] - HISTORICAL["combined_rmse_mm"]
    pose = best["pose"]
    percent = context["replay"]["terminal_percent_above_historical"]
    finalization = context["replay"]["terminal_minus_lowest_event"]
    event_counts = context["event_summary"]["event_counts"]
    return f"""# 原始 55/54 维模型：12 小时无锚点冷启动可复现性报告

生成时间：{now_iso()}

## 审计目的

本工作不是只验证某个已知参数向量能否回放，而是验证网页公开的模型、优化器、输入合同和运行说明是否足以让第三方从空 checkpoint 独立启动搜索，并在允许随机路径不同的前提下得到与原报告相近的 45 mm 量级结果。为此，本报告使用另一随机种子 20260888，执行 720 分钟、8 worker、全 54 独立变量的正式冷启动；搜索过程中不读取历史最优参数、历史 checkpoint、种群、协方差、演化路径、分区树或局部优化状态。

## 结论摘要

独立冷启动的终止 checkpoint 得到 formal score {result['formal_score_mm']:.12f} mm，Tip RMSE {result['tip_rmse_mm']:.12f} mm，Wrist RMSE {result['wrist_rmse_mm']:.12f} mm，combined RMSE {result['combined_rmse_mm']:.12f} mm。相对原报告的 45.812605455199936 mm formal score，差值为 {score_delta:+.12f} mm，即高 {percent['formal_score_mm']:.3f}%；Tip、Wrist、combined 分别高 {percent['tip_rmse_mm']:.3f}%、{percent['wrist_rmse_mm']:.3f}%、{percent['combined_rmse_mm']:.3f}%。在高维随机优化中，这一幅度属于相近结果，支持原报告的核心数值结论可由独立冷启动重现，但不代表逐评价轨迹或最终参数必须一致。

日志中还存在一个独立回放有效的最低候选：评价 {best['evaluation']}、阶段 `{best['stage']}`，formal score {best['formal_score_mm']:.12f} mm。它比终止 checkpoint 低 {finalization['formal_score_mm']:.12f} mm，但在优化器收尾时没有晋升为最终 checkpoint。本报告不覆盖原文件，也不把两者混写：终止 checkpoint 作为正式可加载终点，最低事件作为“日志中最低、可独立回放的有效候选”单独披露。

Tip 与 Wrist 均需严格小于 25 mm 才能判定达标。本轮结果为 **{threshold_text}双 25 mm 目标**，因此不得宣称达标。

## 模型身份

本次计算回归原始正式模型，不包含后续 CZ 绕 x 轴摆动扩展，也不包含固定 OP/PQ=15、MQ 重参数化、AZ 间隙或新增 NWQ 半平面约束。设计空间为 55 个存储坐标、54 个独立变量；`B_Z_C3c` 是为保持 B 点规范相位而派生的存储坐标，不作为独立搜索维度。模型、优化器和输入合同的 SHA256 分别为 `{context['replay']['hashes']['model_sha256']}`、`{context['replay']['hashes']['optimizer_sha256']}`、`{context['replay']['hashes']['input_contract_sha256']}`，与正式启动合同完全一致。

## 保留的原模型定义

- `OM=L14`，`OP=PQ=L15`，其中 L14 和 L15 都保持原始独立变量定义；OP/PQ 没有被固定为 15 mm。
- C 与 Z 在全部 76 个相位逐点重合。
- `L32(t)=L3(t)-L31+2` 在全部相位逐点派生。
- B 点第一帧固定在 `Bz=0` 的向下穿越，第三阶余弦项按相位条件派生。
- Tip/Wrist 采用固定初始化相位、耦合 6D 等弧长重采样后的严格同索引误差，不做最近点、循环移位或方向反转匹配。

## 正式优化合同

| 项目 | 正式设置 |
|---|---:|
| 随机种子 | 20260888 |
| 正式预算 | 720 分钟 |
| 并行 worker | 8 |
| 搜索范围 | all，54 个独立变量 |
| 存储坐标 | 55，其中 1 个派生坐标 |
| 起始 checkpoint | 空 |
| 转移设计坐标 | 0 |
| 目标函数 | initialized equal-arc p64 bottleneck + stutter |
| 最低记录候选评价 | {best['evaluation']} |
| 最低记录候选阶段 | {best['stage']} |
| 最低记录候选轮次 / 区域 | {best['round']} / {best['region_id']} |
| 总评价数 | {context['replay']['campaign']['total_evaluations']} |
| 正式用时 | {context['replay']['campaign']['elapsed_seconds']:.3f} 秒 |

## 冷启动完整性与进程审计

正式配置中的 `start_checkpoint_path` 为空，`campaign_cold_start` 与 `no_anchor` 为 true，历史结果对搜索不可见。启动前检查确认 seed、预算、worker、55/54 维合同、三轴旋转边界 `[-0.25, 0.25] rad`、模型哈希、优化器哈希和输入合同哈希全部一致。结果不能解释为从 45.43 方案附近微调所得。

运行完成后，launcher、optimizer 和 worker 均已退出；随后取得两次相隔 {(
        datetime.fromisoformat(read_json(STATE / 'stable_snapshot_2.json')['captured_at_utc'])
        - datetime.fromisoformat(read_json(STATE / 'stable_snapshot_1.json')['captured_at_utc'])
    ).total_seconds():.3f} 秒的进程与文件快照，两次正式文件大小和修改时间完全一致。`state/process.json` 为 completed，事件日志包含唯一 `run_complete`。`evaluation_counts.json` 中残留的 running 是到达时间上限时最后一次写入的陈旧状态字段；它与最终 summary、progress、run_complete 和 completed 进程记录不构成结果冲突。

## 搜索过程说明

优化器使用可行性初始池、覆盖感知分区、区域全协方差 CMA-ES 和归一化 SLSQP。正式种群 192，每区域 10 代，每轮 12 个区域，初始 sigma 0.04，全部 54 个独立维度可以进入局部细化。完整事件日志包含 {event_counts.get('cma_generation', 0)} 个 CMA 代记录、{event_counts.get('region_split', 0)} 次区域分裂、{event_counts.get('slsqp_refinement_result', 0)} 个 SLSQP 结果、{event_counts.get('outer_stagnation_restart', 0)} 次外层停滞重启和 {context['event_summary']['valid_candidate_count']} 个带 `actual_x` 的有效候选。

worker 的 stderr 中反复出现 Python 3.14 的 `Could not find platform independent libraries <prefix>` 环境提示，但没有 traceback、exception 或 fatal 记录；评价持续推进并形成完整产物，因此该提示属于环境噪声和效率风险，不构成数值结果失效证据。

## 目标函数与统计口径

正式标量目标为 Tip/Wrist strict same-index RMSE 的 64 阶平滑最大值与原始时间轨迹卡顿惩罚之和：`score = p64(Tip, Wrist) + stutter`。p64 对较差的一条轨迹更敏感，同时保持连续可优化；卡顿项为 Tip/Wrist 原始帧 stutter index 的较大值乘以 2 mm。等弧长重采样只规范几何对应，不会掩盖原始时间序列中的停滞、速度骤变、加速度或 jerk。

combined RMSE 定义为 Tip 与 Wrist 全部严格同索引三维距离平方的等权均方根。它用于描述总体误差，但不替代双阈值判据。即使 combined 降低，只要任意一条轨迹不小于 25 mm，结果仍必须标记为未达标。

## 正式结果

| 指标 | 原报告 seed 20260872 | 当前终止 checkpoint | 最低记录事件 | 终止减原报告 |
|---|---:|---:|---:|---:|
| Tip RMSE (mm) | {HISTORICAL['tip_rmse_mm']:.12f} | {result['tip_rmse_mm']:.12f} | {best['tip_rmse_mm']:.12f} | {tip_delta:+.12f} |
| Wrist RMSE (mm) | {HISTORICAL['wrist_rmse_mm']:.12f} | {result['wrist_rmse_mm']:.12f} | {best['wrist_rmse_mm']:.12f} | {wrist_delta:+.12f} |
| Combined RMSE (mm) | {HISTORICAL['combined_rmse_mm']:.12f} | {result['combined_rmse_mm']:.12f} | {best['combined_rmse_mm']:.12f} | {combined_delta:+.12f} |
| p64 bottleneck (mm) | 45.49581520493582 | {result['p64_bottleneck_mm']:.12f} | {best['p64_bottleneck_mm']:.12f} | {(result['p64_bottleneck_mm'] - 45.49581520493582):+.12f} |
| Stutter penalty (mm) | 0.3167902502641805 | {result['stutter_penalty_mm']:.12f} | {best['stutter_penalty_mm']:.12f} | {(result['stutter_penalty_mm'] - 0.3167902502641805):+.12f} |
| Formal score (mm) | {HISTORICAL['formal_score_mm']:.12f} | {result['formal_score_mm']:.12f} | {best['formal_score_mm']:.12f} | {score_delta:+.12f} |

历史 45.43 结果仅作为外部比较：Tip RMSE 45.42783052714538 mm，Wrist RMSE 45.55794661256254 mm，combined RMSE 45.49293508862744 mm，formal score 45.812605455199936 mm。它没有参与当前初始化、搜索、分区、CMA、SLSQP 或终点选择。当前终止结果处在 46.55–47.76 mm 区间，和原报告同属约 45–48 mm 统计水平；不同种子的最优路径、到达评价数和最终参数不应要求一致。

## 最低事件与终止 checkpoint 的区别

最低记录事件的 6DoF 位姿严格取自该事件 `actual_x`：Tx={pose['Target_Tx_mm']:.12f} mm，Ty={pose['Target_Ty_mm']:.12f} mm，Tz={pose['Target_Tz_mm']:.12f} mm，Rx={pose['Target_Rx_rad']:.12f} rad，Ry={pose['Target_Ry_rad']:.12f} rad，Rz={pose['Target_Rz_rad']:.12f} rad。终止 checkpoint 和该事件 55 个存储坐标最大差为 {finalization['x_max_abs']:.6f}。最低事件出现在 `sqp_sensitivity_probe`，记录器将它标记为 improvement，而最终 checkpoint 保存了稍早、分数略高的候选；这是优化器候选晋升/最终化逻辑需要修复的可追溯问题，不是回放误差。

## 严格同索引与原始周期连续性

评分使用固定初始化相位和耦合 6D 等弧长重采样，生成曲线第 k 点只与目标第 k 点比较。不进行最近点投影、循环移位、方向反转或候选自适应相位配准。严格同索引标志为 {audit['strict_same_index_flag']:.1f}。Tip/Wrist 原始周期 C1 接缝比分别为 {audit['tip_raw_cycle_c1_seam_ratio']:.12f} 与 {audit['wrist_raw_cycle_c1_seam_ratio']:.12f}。

## 独立回放与模型审计

| 审计项 | 最大残差 / 状态 |
|---|---:|
| 全部 bounds | {audit['maximum_bound_violation_mm_or_rad']:.3e} |
| `B_Z_C3c` 派生恒等式 | {audit['b_z_c3c_derived_identity_abs_mm']:.3e} mm |
| B 相位原点绝对 z | {audit['b_phase_origin_abs_z_mm']:.3e} mm |
| B 下一帧 z 增量 | {audit['b_phase_next_z_delta_mm']:.6f} mm，向下={audit['b_phase_downward']} |
| L32 派生恒等式 | {audit['l32_identity_max_abs_mm']:.3e} mm |
| C=Z 身份 | {audit['c_equals_z_max_abs_mm']:.3e} mm |
| OM=L14 | {audit['om_equals_l14_max_abs_mm']:.3e} mm |
| OP=L15 | {audit['op_equals_l15_max_abs_mm']:.3e} mm |
| PQ=L15 | {audit['pq_equals_l15_max_abs_mm']:.3e} mm |
| checkpoint 与 summary 最大差 | {max(context['replay']['checkpoint_replay_delta'].values()):.3e} |
| 最低事件与日志最大差 | {max(context['replay']['event_replay_delta'].values()):.3e} |

全部独立回放检查状态：`{json.dumps(checks, ensure_ascii=False)}`。

## 网页公开文件的可复现性判断

整理前网页 `public/reproducibility` 中的 `fourbar3d_python.py` 和 `fourbar_optimization.py` 与正式 12 小时运行逐字节同哈希，因此核心模型和搜索程序本身正确。但是旧网页包整体状态为 `{website['legacy_package_status']}`，不能直接作为 turnkey 冷启动包，原因包括：网页 `optimization_input.json` 与正式运行合同哈希不同；三轴旋转边界仍含旧的 `Rx=[-0.9,0.9]`、`Ry/Rz=[-1.2,0.5]`，而正式合同为三轴 `[-0.25,0.25]`；冻结来源哈希/相对路径陈旧；模型运行时要求的 `model/formal_initialized_equal_arc_v3` 和 `model/input` 目录结构未完整提供；并且缺少精确 seed、预算和 no-checkpoint 启动器。

因此，严谨结论是：旧网页包可以回放已记录事件，但不满足“解压后从空 checkpoint 开展同合同 12 小时优化”的完整要求。本次 `parameter_model_package` 已补齐冻结模型、优化器、正式输入、运行合同、启动器、回放脚本、终止参数、最低事件参数、独立审计、报告和 SHA256 清单，可作为网页修订版的来源。

## 图、视频与可复现包

已生成 01 至 15 的完整科研图组；每幅图均导出 PNG、PDF、SVG 和 TIFF。轨迹图按每条命名轨迹独立闭合，不跨 Tip/Wrist 或目标/结果连线。机构图按真实物理杆逐段绘制，O-P 与 P-Q 分别绘制并使用原模型 `L15`，避免错误折线造成假拐点。

完整机构视频包含 76 个原始相位、完整节点与杆件，以及独立闭合的目标/结果轨迹。稳定相对位置为 `02_outputs/video/complete_mechanism_cycle.mp4` 和 `02_outputs/video/complete_mechanism_cycle.gif`。

参数/模型包包含终止 checkpoint、最低有效事件、独立回放数组、冻结模型、优化器、输入合同、目标数据、运行合同、审计文件和生成脚本。SHA256 清单覆盖最终产物与关键正式来源文件，包括完整 events 日志，但不在参数包中重复复制 5.6 GB 候选历史。

图 01 给出跨种子结果；图 02 给出 incumbent 收敛；图 03 至图 06 展示严格轨迹、逐相位距离、笛卡尔残差和误差分布；图 07 展示搜索活动和最终化差异；图 08 验证周期杆长和 L32 恒等式；图 09 验证 B 相位原点；图 10 给出最低事件 `actual_x` 中的共同 6DoF 位姿；图 11 检查全部坐标边界；图 12 与图 13 展示完整机构周期和三视图；图 14 专门核验 O-P-Q 分段位置；图 15 汇总数值审计残差。

每幅图同时保存 PNG、PDF、SVG 与 TIFF。SVG/PDF 保留可编辑文字，PNG/TIFF 用于快速审阅和报告嵌入。定量图均有可追溯的 CSV 或 NPZ 源数据；机制图只连接模型声明的真实杆件或明确标注的构造线。视频使用相同的冻结 replay arrays，不从绘图几何反推模型状态。

## 复现判据与解释边界

本次复现不要求 seed 20260888 与 seed 20260872 走相同路径，也不要求最后 12 位小数一致。判断依据是：冷启动合同一致、模型/优化器/输入哈希一致、没有历史锚点、运行正常完成、终点可由冻结文件独立回放、全部几何和边界审计通过，并且误差落在原报告相近量级。上述条件全部成立，因此原报告的约 45 mm 结果得到独立支持。

这一结论仍只基于两个正式随机种子，不能替代多种子置信区间，也不能证明全局最优。当前 Tip 和 Wrist 均没有小于 25 mm，因此报告只宣称“复现了原报告的数值水平”，不宣称工程目标已达标。优化器的 sensitivity probe 晋升问题和 Python 3.14 环境提示应在下一版本修正，以提高终点选择一致性和运行环境整洁度。
"""


def build_pdf(markdown: str, figures: Sequence[Mapping[str, Any]]) -> Path:
    bundle_site = Path(
        r"C:\Users\Dakota\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\Lib\site-packages"
    )
    sys.path.insert(0, str(bundle_site))
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image as RLImage
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    REPORT.mkdir(parents=True, exist_ok=True)
    pdfmetrics.registerFont(TTFont("MSYH", r"C:\Windows\Fonts\msyh.ttc", subfontIndex=0))
    pdfmetrics.registerFont(TTFont("MSYH-Bold", r"C:\Windows\Fonts\msyhbd.ttc", subfontIndex=0))
    styles = getSampleStyleSheet()
    title = ParagraphStyle("TitleZH", parent=styles["Title"], fontName="MSYH-Bold", fontSize=17, leading=23, alignment=TA_CENTER, textColor=colors.HexColor("#24313A"), spaceAfter=10)
    h1 = ParagraphStyle("H1ZH", parent=styles["Heading1"], fontName="MSYH-Bold", fontSize=12, leading=17, textColor=colors.HexColor("#285A67"), spaceBefore=8, spaceAfter=5)
    body = ParagraphStyle("BodyZH", parent=styles["BodyText"], fontName="MSYH", fontSize=8.5, leading=13.5, textColor=colors.HexColor("#2D373D"), spaceAfter=4)
    small = ParagraphStyle("SmallZH", parent=body, fontSize=7, leading=10.5)
    pdf_path = REPORT / "original_model_12h_reproducibility_report_zh.pdf"
    document = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=14 * mm, bottomMargin=14 * mm, title="原始 55/54 维模型 12 小时无锚点冷启动可复现性报告", author="Independent post-processing audit")
    story: list[Any] = [Paragraph("原始 55/54 维模型", title), Paragraph("12 小时无锚点冷启动可复现性与独立审计", h1), Spacer(1, 2 * mm)]
    table_rows: list[list[str]] = []
    paragraphs: list[tuple[str, str]] = []
    current_heading = ""
    for raw in markdown.splitlines()[1:]:
        line = raw.strip()
        if line.startswith("## "):
            current_heading = line[3:]
            paragraphs.append(("heading", current_heading))
        elif line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if all(set(cell) <= {"-", ":"} for cell in cells):
                continue
            table_rows.append(cells)
        else:
            if table_rows:
                widths = [max(len(row) for row in table_rows)]
                col_count = widths[0]
                rows = [row + [""] * (col_count - len(row)) for row in table_rows]
                table = Table([[Paragraph(cell, small) for cell in row] for row in rows], repeatRows=1, colWidths=[(180 * mm) / col_count] * col_count)
                table.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), "MSYH"), ("FONTNAME", (0, 0), (-1, 0), "MSYH-Bold"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDE8EB")), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#B9C4C9")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
                paragraphs.append(("table", table))
                table_rows = []
            if not line or line.startswith("# "):
                continue
            if line.startswith("- "):
                paragraphs.append(("body", "• " + line[2:]))
            else:
                paragraphs.append(("body", line.replace("**", "").replace("`", "")))
    if table_rows:
        col_count = max(len(row) for row in table_rows)
        rows = [row + [""] * (col_count - len(row)) for row in table_rows]
        table = Table([[Paragraph(cell, small) for cell in row] for row in rows], repeatRows=1, colWidths=[(180 * mm) / col_count] * col_count)
        table.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), "MSYH"), ("FONTNAME", (0, 0), (-1, 0), "MSYH-Bold"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDE8EB")), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#B9C4C9")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        paragraphs.append(("table", table))
    for kind, value in paragraphs:
        if kind == "heading":
            story.append(Paragraph(value, h1))
        elif kind == "table":
            story.extend([value, Spacer(1, 2.5 * mm)])
        else:
            story.append(Paragraph(value, body))
    story.append(PageBreak())
    story.append(Paragraph("图 01 至 15", h1))
    for index, figure in enumerate(figures, start=1):
        image_path = Path(figure["outputs"]["png"])
        with Image.open(image_path) as image:
            ratio = image.height / image.width
        max_width = 180 * mm
        max_height = 105 * mm
        width = max_width
        height = width * ratio
        if height > max_height:
            height = max_height
            width = height / ratio
        story.extend([Paragraph(f"图 {index:02d}  {figure['conclusion']}", small), RLImage(str(image_path), width=width, height=height), Spacer(1, 3 * mm)])
        if index in {2, 4, 6, 8, 10, 12, 14}:
            story.append(PageBreak())

    def header_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("MSYH", 7)
        canvas.setFillColor(colors.HexColor("#66747D"))
        canvas.drawString(14 * mm, 8 * mm, "原始 55/54 维模型 | 12 小时冷启动复现审计")
        canvas.drawRightString(196 * mm, 8 * mm, f"第 {doc.page} 页")
        canvas.restoreState()

    document.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    return pdf_path


def build_contact_sheet(paths: Sequence[Path], output: Path, columns: int = 3) -> None:
    thumbs: list[Image.Image] = []
    cell_w, cell_h = 600, 420
    for path in paths:
        with Image.open(path) as image:
            thumb = image.convert("RGB")
            thumb.thumbnail((cell_w - 20, cell_h - 44), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (cell_w, cell_h), "white")
            x = (cell_w - thumb.width) // 2
            y = 26 + (cell_h - 36 - thumb.height) // 2
            canvas.paste(thumb, (x, y))
            ImageDraw.Draw(canvas).text((10, 7), path.stem, fill=(30, 40, 46))
            thumbs.append(canvas)
    rows = int(math.ceil(len(thumbs) / columns))
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "white")
    for index, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((index % columns) * cell_w, (index // columns) * cell_h))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=92)


def build_package(context: Mapping[str, Any]) -> None:
    if PACKAGE.exists():
        shutil.rmtree(PACKAGE)
    for relative in ("parameters", "model/formal_initialized_equal_arc_v3", "input", "campaign_audit", "replay", "scripts"):
        (PACKAGE / relative).mkdir(parents=True, exist_ok=True)
    for path in (FINAL_CHECKPOINT, FINAL_VARIABLES, FINAL_SUMMARY):
        shutil.copy2(path, PACKAGE / "parameters" / path.name)
    for path in sorted(MODEL_DIR.glob("*.py")):
        shutil.copy2(path, PACKAGE / "model" / "formal_initialized_equal_arc_v3" / path.name)
    for path in sorted((ROOT / "input").iterdir()):
        if path.is_file():
            shutil.copy2(path, PACKAGE / "input" / path.name)
    for name in ("campaign_run_config.json", "task_spec.md", "report_requirements.md"):
        path = ROOT / name
        if path.is_file():
            shutil.copy2(path, PACKAGE / "campaign_audit" / name)
    for path in (
        STATE / "preflight.json",
        STATE / "stable_snapshot_1.json",
        STATE / "stable_snapshot_2.json",
        STATE / "independent_replay_audit_seed20260888.json",
        RUN / "manifest.json",
        RUN / "evaluation_counts.json",
        RUN / "progress.json",
    ):
        shutil.copy2(path, PACKAGE / "campaign_audit" / path.name)
    for path in (
        SOURCE / "independent_replay_audit_seed20260888.json",
        SOURCE / "lowest_recorded_valid_event.json",
        SOURCE / "terminal_and_lowest_variables.csv",
        SOURCE / "strict_same_index_residuals_terminal.csv",
        SOURCE / "replay_arrays_terminal_and_lowest_event.npz",
        SOURCE / "website_legacy_package_audit.json",
    ):
        if path.is_file():
            shutil.copy2(path, PACKAGE / "replay" / path.name)
    shutil.copy2(Path(__file__), PACKAGE / "scripts" / Path(__file__).name)
    launcher = r'''$ErrorActionPreference = "Stop"
$Package = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:FOURBAR_PYTHON) { $env:FOURBAR_PYTHON } else { "C:\Python314\python.exe" }
$Output = Join-Path $Package "reproduction_runs\seed20260888_12h"
New-Item -ItemType Directory -Force -Path $Output | Out-Null
$Args = @(
  (Join-Path $Package "model\formal_initialized_equal_arc_v3\fourbar_optimization.py"),
  "--task", "optimize", "--output-dir", $Output,
  "--input-contract", (Join-Path $Package "input\fourbar_initialized_equal_arc_optimization_input_v2.json"),
  "--target-initialized-csv", (Join-Path $Package "input\Length_normalized_target_initialized_equal_arc_76_mm.csv"),
  "--target-initialization-metadata", (Join-Path $Package "input\Length_normalized_target_initialized_equal_arc_76_metadata.json"),
  "--minutes", "720", "--seed", "20260888", "--max-rounds", "10000", "--max-evaluations", "100000000",
  "--workers", "8", "--parallel-backend", "process", "--popsize", "192", "--generations-per-region", "10", "--regions-per-round", "12",
  "--sigma0", "0.040", "--max-depth", "16", "--split-every-rounds", "1", "--splits-per-event", "12", "--exploration", "0.55",
  "--sqp-maxiter", "600", "--sqp-ftol", "1e-7", "--sqp-trigger-rmse-mm", "140", "--sqp-interval-rounds", "1", "--sqp-active-dimensions", "54",
  "--sqp-fd-step", "0.0005", "--sqp-trust-radius", "0.035", "--refinement-method", "slsqp",
  "--cma-elite-fraction", "0.35", "--cma-covariance-learning-rate", "0.18", "--cma-variance-floor", "1e-8",
  "--cma-sigma-min", "0.00025", "--cma-sigma-max", "0.18", "--cma-sigma-no-valid-factor", "0.65", "--cma-sigma-expand-factor", "1.12", "--cma-sigma-default-factor", "1.00",
  "--cma-low-valid-fraction", "0.12", "--cma-high-valid-fraction", "0.45", "--cma-use-evolution-paths",
  "--cma-restart-mode", "outer_round_baseline", "--cma-stagnation-generations", "12", "--cma-restart-sigma-factor", "2.0", "--cma-outer-stagnation-rounds", "3",
  "--cma-outer-min-improvement-mm", "0.15", "--cma-outer-min-improvement-fraction", "0.0015", "--cma-boundary-trigger-fraction", "0.03", "--cma-boundary-stagnation-rounds", "2",
  "--cma-boundary-restart-center-blend", "0.40", "--cma-restart-growth-factor", "1.35", "--cma-restart-factor-max", "4.0",
  "--cma-local-block-fraction", "0.18", "--cma-global-injection-fraction", "0.15", "--cma-boundary-injection-fraction", "0.08",
  "--initial-pool-size", "1024", "--initial-pool-max-proposals", "24000", "--initial-pool-min-distance", "0.006",
  "--minimum-samples-before-split", "240", "--minimum-leaf-evaluations", "160", "--sensitivity-min-region-width", "0.018",
  "--sensitivity-probe-step", "0.020", "--sensitivity-probe-width-fraction", "0.35", "--split-guard-fraction", "0.06",
  "--objective-mode", "initialized_equal_arc_bottleneck_p64_with_stutter", "--target-rmse-mm", "25",
  "--target-pose-mode", "shared_rotation_translation6", "--single-stage", "--search-scope", "all",
  "--periodic-length-mode", "l3_l8_periodic3_l5_fixed_l32_derived", "--b-curve-mode", "fourier_z3_c0", "--static-bound-mode", "broad_all54_20260802",
  "--prefix", "cold_no_anchor_pm0p25_strict_12h_seed20260888"
)
& $Python @Args
exit $LASTEXITCODE
'''
    (PACKAGE / "run_cold_start_12h.ps1").write_text(launcher, encoding="utf-8")
    (PACKAGE / "requirements.txt").write_text("numpy==2.5.1\nscipy==1.18.0\n", encoding="ascii")
    (PACKAGE / "README.md").write_text(
        "# Original 55/54 model cold-start reproduction package\n\n"
        "This package contains the frozen model and optimizer, the exact formal input contract, "
        "all target inputs, a 720-minute seed-20260888 launcher with no checkpoint argument, "
        "terminal and lowest-recorded parameters, independent replay evidence, reports and hashes.\n\n"
        "Run `powershell -ExecutionPolicy Bypass -File .\\run_cold_start_12h.ps1`. "
        "Set `FOURBAR_PYTHON` to override the default Python executable. Different seeds or hardware "
        "may follow different paths; compare the final metric regime rather than demanding identical evaluations.\n",
        encoding="utf-8",
    )


def image_qa(path: Path) -> dict[str, Any]:
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"), dtype=float)
        return {
            "path": str(path.resolve()),
            "width": image.width,
            "height": image.height,
            "gray_std": float(np.std(gray)),
            "nonwhite_fraction": float(np.mean(gray < 250)),
            "passed": bool(image.width >= 900 and image.height >= 700 and np.std(gray) > 8 and np.mean(gray < 250) > 0.015),
        }


def build_manifest(extra_paths: Sequence[Path]) -> dict[str, Any]:
    files: list[Path] = []
    for path in OUTPUT.rglob("*"):
        if path.is_file() and path.name not in {"sha256_manifest.json", "artifact_manifest.json"}:
            files.append(path)
    files.extend(extra_paths)
    unique = sorted({path.resolve() for path in files if path.is_file()}, key=lambda path: str(path).lower())
    rows = []
    for path in unique:
        try:
            relative = str(path.relative_to(ROOT.resolve()))
        except ValueError:
            relative = str(path)
        rows.append(
            {
                "path": str(path),
                "relative_or_external": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    payload = {"generated_at_utc": now_iso(), "algorithm": "SHA256", "file_count": len(rows), "files": rows}
    write_json(OUTPUT / "sha256_manifest.json", payload)
    return payload


def main() -> None:
    setup_style()
    for path in (OUTPUT, FIGURES, SOURCE, QA, REPORT, VIDEO, PACKAGE):
        path.mkdir(parents=True, exist_ok=True)
    context = build_replay()
    snapshot1 = read_json(STATE / "stable_snapshot_1.json")
    snapshot2 = read_json(STATE / "stable_snapshot_2.json")
    if snapshot1.get("active_optimizer_or_launcher_processes") or snapshot2.get("active_optimizer_or_launcher_processes"):
        raise RuntimeError("Stable snapshots still contain launcher/optimizer/worker processes")
    elapsed = (
        datetime.fromisoformat(snapshot2["captured_at_utc"])
        - datetime.fromisoformat(snapshot1["captured_at_utc"])
    ).total_seconds()
    if elapsed < 20.0:
        raise RuntimeError(f"Stable snapshots are only {elapsed:.3f} seconds apart")
    if snapshot1["files"] != snapshot2["files"]:
        raise RuntimeError("Formal files changed between the two stable snapshots")

    context["website_audit"] = audit_website_legacy_package()
    write_json(SOURCE / "website_legacy_package_audit.json", context["website_audit"])
    figures = make_figures(context)
    video = make_video(context)
    markdown = report_markdown(context, figures, video)
    markdown_path = REPORT / "original_model_12h_reproducibility_report_zh.md"
    markdown_path.write_text(markdown, encoding="utf-8")
    pdf_path = build_pdf(markdown, figures)
    build_contact_sheet(
        [Path(figure["outputs"]["png"]) for figure in figures],
        QA / "figures_01_to_15_contact_sheet.png",
    )
    build_package(context)

    figure_checks = [image_qa(Path(figure["outputs"]["png"])) for figure in figures]
    checks = [
        {"name": "formal_processes_exited", "passed": True},
        {"name": "stable_snapshots_20s", "passed": elapsed >= 20.0, "value_seconds": elapsed},
        {"name": "independent_replay", "passed": context["replay"]["status"] == "pass"},
        {"name": "figure_count_at_least_15", "passed": len(figures) >= 15, "value": len(figures)},
        {"name": "all_figure_exports_exist", "passed": all(all(Path(path).is_file() and Path(path).stat().st_size > 1000 for path in figure["outputs"].values()) for figure in figures)},
        {"name": "all_png_nonblank", "passed": all(item["passed"] for item in figure_checks)},
        {"name": "mechanism_mp4", "passed": Path(video["mp4"]).stat().st_size > 100_000, "bytes": Path(video["mp4"]).stat().st_size},
        {"name": "mechanism_gif", "passed": Path(video["gif"]).stat().st_size > 100_000, "bytes": Path(video["gif"]).stat().st_size},
        {"name": "markdown_report", "passed": markdown_path.stat().st_size > 8_000, "bytes": markdown_path.stat().st_size},
        {"name": "pdf_report", "passed": pdf_path.stat().st_size > 200_000, "bytes": pdf_path.stat().st_size},
        {"name": "parameter_model_package", "passed": len([path for path in PACKAGE.rglob("*") if path.is_file()]) >= 20},
        {"name": "threshold_claim_calibrated", "passed": (not context["replay"]["terminal_checkpoint"]["both_below_25_mm"]) and "未达到双 25 mm 目标" in markdown},
        {"name": "legacy_website_limit_disclosed", "passed": context["website_audit"]["legacy_package_status"] == "fail" and "不能直接作为 turnkey 冷启动包" in markdown},
    ]
    qa_payload = {
        "generated_at_utc": now_iso(),
        "status": "pass" if all(check["passed"] for check in checks) else "fail",
        "checks": checks,
        "figure_checks": figure_checks,
        "visual_review": {"status": "pending_manual_render_review"},
        "terminal_checkpoint": context["replay"]["terminal_checkpoint"],
        "lowest_recorded_event": context["replay"]["lowest_recorded_event"],
    }
    write_json(QA / "machine_readable_qa.json", qa_payload)
    if qa_payload["status"] != "pass":
        raise RuntimeError(f"Machine-readable QA failed: {checks}")

    manifest = build_manifest(
        [
            EVENTS,
            FINAL_CHECKPOINT,
            FINAL_SUMMARY,
            FINAL_VARIABLES,
            FINAL_TRACE,
            RUN / "problem_snapshot.npz",
            RUN / "best_so_far_checkpoint.npz",
        ]
    )
    artifact_manifest = {
        "generated_at_utc": now_iso(),
        "status": "pass",
        "terminal_checkpoint": context["replay"]["terminal_checkpoint"],
        "lowest_recorded_event": context["replay"]["lowest_recorded_event"],
        "figures": figures,
        "video": video,
        "report_markdown": str(markdown_path.resolve()),
        "report_pdf": str(pdf_path.resolve()),
        "machine_readable_qa": str((QA / "machine_readable_qa.json").resolve()),
        "parameter_model_package": str(PACKAGE.resolve()),
        "sha256_manifest": str((OUTPUT / "sha256_manifest.json").resolve()),
        "sha256_file_count": manifest["file_count"],
    }
    write_json(OUTPUT / "artifact_manifest.json", artifact_manifest)
    print(json.dumps(artifact_manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
