from __future__ import annotations

import unittest

from fourbar3d_python import (
    CURRENT_L32_DERIVED_MODE,
    DEFAULT_INITIALIZED_TARGET_CSV,
    DEFAULT_INITIALIZED_TARGET_METADATA,
    build_design_space,
    load_problem_data,
)
from fourbar_optimization import (
    _OptimizeConfig,
    _optimization_objective,
    _outer_active_indices,
    _validate_optimization_input_contract,
)


class ModelContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _OptimizeConfig()
        cls.data = load_problem_data(
            target_initialized_csv_path=DEFAULT_INITIALIZED_TARGET_CSV,
            target_initialization_metadata_path=DEFAULT_INITIALIZED_TARGET_METADATA,
        )
        cls.space = build_design_space(
            cls.data,
            10.0,
            target_pose_mode=cls.config.target_pose_mode,
            periodic_length_mode=cls.config.periodic_length_mode,
            static_bound_mode=cls.config.static_bound_mode,
            b_curve_mode=cls.config.b_curve_mode,
        )

    def test_55_stored_coordinates_and_54_independent_variables(self) -> None:
        self.assertEqual(len(self.space.names), 55)
        active = _outer_active_indices(self.space)
        self.assertEqual(len(active), 54)
        self.assertNotIn(self.space.names.index("B_Z_C3c"), active.tolist())

    def test_target_ty_bounds_are_frozen(self) -> None:
        index = self.space.names.index("Target_Ty_mm")
        self.assertEqual(float(self.space.lb[index]), -100.0)
        self.assertEqual(float(self.space.ub[index]), 200.0)

    def test_optimizer_defaults_use_only_initialized_target(self) -> None:
        config = _OptimizeConfig()
        self.assertTrue(config.target_initialized_csv_path)
        self.assertTrue(config.target_initialization_metadata_path)
        self.assertEqual(config.target_tip_txt_path, "")
        self.assertEqual(config.target_wrist_txt_path, "")
        self.assertEqual(
            config.objective_mode,
            "initialized_equal_arc_bottleneck_p64_with_stutter",
        )
        self.assertEqual(config.refinement_method, "slsqp")
        self.assertEqual(config.search_scope, "all")

    def test_stutter_penalty_enters_p64_search_objective(self) -> None:
        metrics = {"tip": 12.0, "wrist": 10.0, "stutter_penalty_mm": 3.5}
        observed = _optimization_objective(
            metrics,
            mode="initialized_equal_arc_bottleneck_p64_with_stutter",
        )
        maximum = 12.0
        expected_bottleneck = maximum * (
            0.5 * ((12.0 / maximum) ** 64 + (10.0 / maximum) ** 64)
        ) ** (1.0 / 64)
        self.assertAlmostEqual(observed, expected_bottleneck + 3.5, places=12)

    def test_machine_readable_input_contract_matches_runtime(self) -> None:
        contract = _validate_optimization_input_contract(_OptimizeConfig())
        self.assertEqual(contract["document"]["version"], "2.0.0")

    def test_manifest_rmse_wording_matches_coupled_6d_implementation(self) -> None:
        source = (DEFAULT_INITIALIZED_TARGET_CSV.parents[1]
                  / "model" / "formal_initialized_equal_arc_v3"
                  / "fourbar_optimization.py").read_text(encoding="utf-8")
        self.assertIn("synchronized closed 6D polyline", source)
        self.assertIn("one synchronized closed-6D Tip+Wrist polyline", source)
        self.assertNotIn("Tip and Wrist are independently divided", source)
        self.assertNotIn("independent closed-3D equal-arc division", source)


if __name__ == "__main__":
    unittest.main()
