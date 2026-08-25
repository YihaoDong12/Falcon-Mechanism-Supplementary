from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fourbar3d_python import (
    DEFAULT_INITIALIZED_TARGET_CSV,
    DEFAULT_INITIALIZED_TARGET_METADATA,
    FourBarError,
    check_smoothness,
    combined_rmse,
    curve_stutter_metrics,
    load_problem_data,
    resample_closed_tip_wrist_equal_arclength,
    load_initialized_equal_arc_target,
)


def paired_curve(count: int = 760) -> tuple[np.ndarray, np.ndarray]:
    phase = np.arange(count, dtype=float) / count
    angle = 2.0 * np.pi * phase
    wrist = np.column_stack([
        45.0 * np.cos(angle),
        30.0 * np.sin(angle),
        12.0 * np.sin(2.0 * angle),
    ])
    tip = wrist + np.column_stack([
        120.0 + 8.0 * np.cos(2.0 * angle),
        -40.0 + 6.0 * np.sin(angle),
        25.0 + 4.0 * np.sin(3.0 * angle),
    ])
    return tip, wrist


class StrictInitializedEqualArcTests(unittest.TestCase):
    def test_exact_initialized_equal_arc_target_has_zero_rmse(self) -> None:
        tip, wrist = paired_curve()
        target_tip, target_wrist = resample_closed_tip_wrist_equal_arclength(
            tip, wrist, 76
        )
        metrics = combined_rmse(tip, wrist, target_tip, target_wrist)
        self.assertLess(metrics["tip"], 1e-10)
        self.assertLess(metrics["wrist"], 1e-10)

    def test_cyclic_shift_is_not_removed(self) -> None:
        tip, wrist = paired_curve()
        target_tip, target_wrist = resample_closed_tip_wrist_equal_arclength(
            tip, wrist, 76
        )
        shifted_tip = np.roll(tip, 41, axis=0)
        shifted_wrist = np.roll(wrist, 41, axis=0)
        shifted = combined_rmse(
            shifted_tip, shifted_wrist, target_tip, target_wrist
        )
        self.assertGreater(shifted["tip"], 5.0)
        self.assertGreater(shifted["wrist"], 5.0)

    def test_direction_reversal_is_not_removed(self) -> None:
        tip, wrist = paired_curve()
        target_tip, target_wrist = resample_closed_tip_wrist_equal_arclength(
            tip, wrist, 76
        )
        reversed_metrics = combined_rmse(
            tip[[0, *range(len(tip) - 1, 0, -1)]],
            wrist[[0, *range(len(wrist) - 1, 0, -1)]],
            target_tip,
            target_wrist,
        )
        self.assertGreater(reversed_metrics["tip"], 5.0)
        self.assertGreater(reversed_metrics["wrist"], 5.0)

    def test_workbook_anchor_and_hash_contract_load(self) -> None:
        data = load_problem_data(
            target_initialized_csv_path=DEFAULT_INITIALIZED_TARGET_CSV,
            target_initialization_metadata_path=DEFAULT_INITIALIZED_TARGET_METADATA,
        )
        initialization = data.target_initialization["initialization"]
        self.assertEqual(initialization["model_phase"], 0.0)
        self.assertAlmostEqual(
            initialization["original_phase"], 0.9850313957755277, places=14
        )
        np.testing.assert_allclose(
            data.target_wrist[0], initialization["wrist_mm"], atol=1e-9, rtol=0.0
        )
        np.testing.assert_allclose(
            data.target_tip[0], initialization["tip_mm"], atol=1e-9, rtol=0.0
        )

    def test_target_hash_mismatch_fails_closed(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tampered_csv = Path(temp_dir) / "target.csv"
            tampered_csv.write_bytes(DEFAULT_INITIALIZED_TARGET_CSV.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "CSV SHA256 mismatch"):
                load_initialized_equal_arc_target(
                    tampered_csv,
                    DEFAULT_INITIALIZED_TARGET_METADATA,
                    76,
                )


class StutterDetectionTests(unittest.TestCase):
    def test_smooth_periodic_motion_passes(self) -> None:
        tip, wrist = paired_curve(76)
        check_smoothness(tip, wrist)
        self.assertLess(curve_stutter_metrics(wrist)["stutter_index"], 1.0)

    def test_repeated_frame_is_rejected(self) -> None:
        tip, wrist = paired_curve(76)
        tip[20] = tip[19]
        wrist[20] = wrist[19]
        with self.assertRaisesRegex(FourBarError, "Stall"):
            check_smoothness(tip, wrist)


if __name__ == "__main__":
    unittest.main()
