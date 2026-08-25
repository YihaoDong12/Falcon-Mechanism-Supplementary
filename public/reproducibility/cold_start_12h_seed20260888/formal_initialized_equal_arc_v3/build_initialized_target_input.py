from __future__ import annotations

"""Build the optimizer's fail-closed target files from the initialization workbook.

This preparation utility requires openpyxl. The optimizer itself reads only CSV/JSON
with the Python standard library and verifies the workbook and derived-file hashes.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


CORRESPONDENCE_MODE = "strict_initialized_equal_arc_index"
DEFAULT_SAMPLE_COUNT = 76


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def equal_arc_closed_paired(
    tip: np.ndarray,
    wrist: np.ndarray,
    sample_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    points = np.column_stack([
        np.asarray(tip, dtype=float),
        np.asarray(wrist, dtype=float),
    ])
    segment = np.roll(points, -1, axis=0) - points
    length = np.linalg.norm(segment, axis=1)
    valid = length > 1e-12
    points = points[valid]
    segment = segment[valid]
    length = length[valid]
    cumulative = np.concatenate([[0.0], np.cumsum(length)])
    requested = cumulative[-1] * np.arange(sample_count) / sample_count
    index = np.searchsorted(cumulative[1:], requested, side="right")
    index = np.minimum(index, len(length) - 1)
    fraction = (requested - cumulative[index]) / length[index]
    sampled = points[index] + fraction[:, None] * segment[index]
    sampled[0] = points[0]
    return sampled[:, :3], sampled[:, 3:]


def reanchor_with_exact_point(
    phase: np.ndarray,
    curve: np.ndarray,
    phase_offset: float,
    anchor: np.ndarray,
) -> np.ndarray:
    after = curve[phase > phase_offset + 1e-14]
    before = curve[phase < phase_offset - 1e-14]
    return np.vstack([np.asarray(anchor, dtype=float), after, before])


def build(workbook_path: Path, csv_path: Path, metadata_path: Path, sample_count: int) -> None:
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    if len(workbook.worksheets) < 8:
        raise ValueError("target workbook must contain the eight documented worksheets")
    curve_sheet = workbook.worksheets[1]
    initialization_sheet = workbook.worksheets[7]

    rows = []
    for row in curve_sheet.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            break
        rows.append(row)
    if len(rows) < 32:
        raise ValueError("target curve worksheet has too few source samples")
    phase = np.asarray([float(row[0]) for row in rows], dtype=float)
    wrist = np.asarray([[float(row[i]) for i in (10, 11, 12)] for row in rows])
    tip = np.asarray([[float(row[i]) for i in (13, 14, 15)] for row in rows])
    if np.any(~np.isfinite(phase)) or np.any(~np.isfinite(wrist)) or np.any(~np.isfinite(tip)):
        raise ValueError("target workbook contains non-finite phase or coordinate values")
    if not np.all(np.diff(phase) > 0.0) or phase[0] != 0.0 or phase[-1] >= 1.0:
        raise ValueError("source phase must be strictly increasing on [0,1)")

    phase_offset = float(initialization_sheet["B4"].value)
    model_phase = float(initialization_sheet["B7"].value)
    recommended = list(initialization_sheet.iter_rows(min_row=13, max_row=13, values_only=True))[0]
    vector = list(initialization_sheet.iter_rows(min_row=24, max_row=24, values_only=True))[0]
    if model_phase != 0.0 or abs(float(vector[0]) - phase_offset) > 1e-12:
        raise ValueError("initialization worksheet phase vector is internally inconsistent")
    wrist_anchor = np.asarray(vector[3:6], dtype=float)
    tip_anchor = np.asarray(vector[6:9], dtype=float)
    wrist_dz_dphase = float(recommended[10])
    direction = str(recommended[11])
    if wrist_dz_dphase <= 0.0:
        raise ValueError("selected initialization event is not the positive Wrist z crossing")
    if abs(wrist_anchor[2]) > 1e-8:
        raise ValueError("selected Wrist initialization point is not on z=0")

    wrist_reanchored = reanchor_with_exact_point(
        phase, wrist, phase_offset, wrist_anchor
    )
    tip_reanchored = reanchor_with_exact_point(
        phase, tip, phase_offset, tip_anchor
    )
    tip_equal_arc, wrist_equal_arc = equal_arc_closed_paired(
        tip_reanchored, wrist_reanchored, sample_count
    )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "phase_index", "phase_equal_arc",
            "wrist_x_mm", "wrist_y_mm", "wrist_z_mm",
            "tip_x_mm", "tip_y_mm", "tip_z_mm",
        ])
        for index in range(sample_count):
            writer.writerow([
                index,
                format(index / sample_count, ".17g"),
                *[format(value, ".17g") for value in wrist_equal_arc[index]],
                *[format(value, ".17g") for value in tip_equal_arc[index]],
            ])

    wrist_tip_length = np.linalg.norm(tip_equal_arc - wrist_equal_arc, axis=1)
    metadata = {
        "schema_version": "1.0",
        "correspondence_mode": CORRESPONDENCE_MODE,
        "sample_count": int(sample_count),
        "phase_domain": "[0,1)",
        "units": "mm",
        "source_workbook_path": workbook_path.name,
        "source_workbook_sha256": sha256_path(workbook_path),
        "source_curve_sheet": curve_sheet.title,
        "source_initialization_sheet": initialization_sheet.title,
        "source_sample_count": len(rows),
        "target_csv_path": csv_path.name,
        "target_csv_sha256": sha256_path(csv_path),
        "initialization": {
            "event": str(initialization_sheet["B3"].value),
            "original_phase": phase_offset,
            "model_phase": model_phase,
            "phase_offset": float(vector[2]),
            "wrist_mm": wrist_anchor.tolist(),
            "tip_mm": tip_anchor.tolist(),
            "wrist_dz_dphase_mm_per_cycle": wrist_dz_dphase,
            "direction": direction,
        },
        "resampling": {
            "space": "one coupled closed six-dimensional Tip+Wrist polyline arc length",
            "tip_and_wrist": "one synchronized equal-arc partition preserving physical same-time pairs",
            "generated_curve_rule": "retain mechanism frame 0, then use the same coupled 6D equal-arc rule",
            "comparison": "same index only",
            "forbidden": [
                "nearest target point",
                "nearest target segment",
                "cyclic shift",
                "direction reversal",
                "candidate-dependent phase anchor",
            ],
        },
        "diagnostics": {
            "wrist_tip_length_mean_mm": float(np.mean(wrist_tip_length)),
            "wrist_tip_length_cv_percent": float(
                100.0 * np.std(wrist_tip_length) / np.mean(wrist_tip_length)
            ),
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    default_input = Path(__file__).resolve().parents[2] / "input"
    parser.add_argument(
        "--workbook",
        type=Path,
        default=default_input / "Length_normalized_target_documentation_with_initialization.xlsx",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=default_input / "Length_normalized_target_initialized_equal_arc_76_mm.csv",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=default_input / "Length_normalized_target_initialized_equal_arc_76_metadata.json",
    )
    parser.add_argument("--sample-count", type=int, default=DEFAULT_SAMPLE_COUNT)
    args = parser.parse_args()
    build(args.workbook, args.csv, args.metadata, args.sample_count)


if __name__ == "__main__":
    main()
