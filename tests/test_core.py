from __future__ import annotations

import sys
import tomllib
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fcg_gradient_selection import select_components_from_eigenvalues
from fcg_io import get_project_paths, load_config
from fcg_permutation import build_design_matrix, build_pairwise_contrasts
from fcg_statistics import apply_multiplicity, fit_hc3_family


class ConfigurationTests(unittest.TestCase):
    def test_default_config_is_parseable_and_portable(self) -> None:
        config_path = ROOT / "fcg_config.toml"
        config, base = load_config(config_path)
        data_dir, output_dir = get_project_paths(config, base)

        self.assertEqual(data_dir, ROOT / "data" / "FC_matrix")
        self.assertEqual(output_dir, ROOT / "results")
        self.assertEqual(config["atlas"]["expected_nodes"], 200)

        raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
        for key in (
            "labels_file",
            "coordinates_file",
            "atlas_image_file",
            "matrix_atlas_image_file",
            "manifest_file",
        ):
            self.assertNotIn(":/", raw["atlas"][key])
            self.assertNotIn(":\\\\", raw["atlas"][key])


class ComponentSelectionTests(unittest.TestCase):
    def test_fixed_qc_selection_is_not_data_driven(self) -> None:
        result = select_components_from_eigenvalues(
            np.array([0.91, 0.52, 0.37, 0.22, 0.11])
        )

        self.assertEqual(result["selected_components"], [1, 2, 3])
        self.assertFalse(result["group_labels_used"])
        self.assertEqual(result["selection_mode"], "fixed_qc")


class StatisticsTests(unittest.TestCase):
    def test_multiplicity_columns_and_order(self) -> None:
        table = pd.DataFrame({"p": [0.001, 0.02, 0.8]})
        result = apply_multiplicity(
            table,
            p_column="p",
            method="holm",
            adjusted_column="p_holm",
            reject_column="reject_holm",
            alpha=0.05,
        )

        self.assertTrue((result["p_holm"] >= result["p"]).all())
        self.assertTrue(result.loc[0, "reject_holm"])
        self.assertFalse(result.loc[2, "reject_holm"])

    def test_hc3_family_returns_omnibus_pairwise_and_diagnostics(self) -> None:
        rng = np.random.default_rng(20260825)
        n_per_group = 18
        groups = np.array(["HC"] * n_per_group + ["Case"] * n_per_group)
        ages = np.linspace(20.0, 55.0, groups.size)
        sexes = np.tile(["F", "M"], groups.size // 2)
        metadata = pd.DataFrame({"group": groups, "age": ages, "sex": sexes})

        design = build_design_matrix(
            metadata,
            group_column="group",
            reference_group="HC",
            continuous_covariates=["age"],
            categorical_covariates=["sex"],
            categorical_reference_levels={"sex": "F"},
        )
        names, contrasts, pairs = build_pairwise_contrasts(
            design.full.columns.tolist(),
            design.group_order,
            design.reference_group,
            design.group_dummy_columns,
        )
        outcome = (
            0.05 * (ages - ages.mean())
            + 1.5 * (groups == "Case").astype(float)
            + rng.normal(scale=0.35, size=groups.size)
        )

        omnibus, pairwise, diagnostics = fit_hc3_family(
            outcome,
            ["G1_range"],
            design,
            names,
            contrasts,
            pairs,
            alpha=0.05,
        )

        self.assertEqual(len(omnibus), 1)
        self.assertEqual(len(pairwise), 1)
        self.assertEqual(len(diagnostics), 1)
        self.assertTrue(np.isfinite(omnibus["p_value_HC3"]).all())
        self.assertTrue(np.isfinite(pairwise["p_value_HC3"]).all())
        self.assertGreater(float(omnibus.loc[0, "F_HC3"]), 0.0)


if __name__ == "__main__":
    unittest.main()
