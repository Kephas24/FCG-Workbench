from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fcg_atlas import load_atlas_labels
from fcg_io import resolve_path


def _network_mask(networks: pd.Series, prefixes: tuple[str, ...]) -> np.ndarray:
    values = networks.astype(str).str.lower()
    return values.str.startswith(tuple(prefix.lower() for prefix in prefixes)).to_numpy()


def orient_and_describe_reference_gradients(
    gradients: np.ndarray,
    config: dict,
    config_base_dir: Path,
    components: tuple[int, ...] = (1, 2, 3),
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, dict]:
    """Orient supported canonical axes and describe their anatomical extremes.

    Gradient signs are mathematically arbitrary.  For Schaefer atlases carrying
    network labels, G1 is oriented so Default-network parcels are above visual
    and somatomotor parcels, and G2 so visual parcels are above somatomotor
    parcels.  This changes sign only; it never reorders components or uses group
    labels.  Atlases without network labels receive descriptive extreme-node
    output without automatic canonical naming.
    """

    output = np.asarray(gradients, dtype=float).copy()
    atlas_config = config.get("atlas", {})
    labels_value = str(atlas_config.get("labels_file", "")).strip()
    report: dict = {
        "atlas": str(atlas_config.get("name", "atlas")),
        "preset": str(atlas_config.get("preset", "custom")),
        "status": "descriptive_only",
        "sign_orientation_uses_group_results": False,
        "component_order_changed": False,
        "sign_multipliers": {f"G{component}": 1 for component in components},
        "canonical_interpretation": {},
        "warnings": [],
    }
    if not labels_value:
        labels = pd.DataFrame(
            {
                "node_index": np.arange(1, output.shape[0] + 1),
                "region_name": [
                    f"Node_{index:03d}" for index in range(1, output.shape[0] + 1)
                ],
            }
        )
        report["warnings"].append(
            "未配置节点标签；只能输出节点编号，不能自动验证经典梯度轴。"
        )
    else:
        labels = load_atlas_labels(resolve_path(config_base_dir, labels_value))
        if len(labels) != output.shape[0]:
            raise ValueError("梯度轴解释时图谱标签数与梯度节点数不一致")

    if "network" in labels.columns:
        networks = labels["network"].astype(str)
        default_mask = _network_mask(networks, ("default",))
        visual_mask = _network_mask(networks, ("vis",))
        somatomotor_mask = _network_mask(networks, ("sommot", "somatomotor"))
        if default_mask.any() and visual_mask.any() and somatomotor_mask.any():
            sensory_mask = visual_mask | somatomotor_mask
            g1_delta = float(
                output[default_mask, 0].mean() - output[sensory_mask, 0].mean()
            )
            if g1_delta < 0:
                output[:, 0] *= -1
                report["sign_multipliers"]["G1"] = -1
                g1_delta *= -1
            g2_delta = float(
                output[visual_mask, 1].mean() - output[somatomotor_mask, 1].mean()
            )
            if g2_delta < 0:
                output[:, 1] *= -1
                report["sign_multipliers"]["G2"] = -1
                g2_delta *= -1
            g1_scale = max(float(np.std(output[:, 0], ddof=1)), np.finfo(float).eps)
            g2_scale = max(float(np.std(output[:, 1], ddof=1)), np.finfo(float).eps)
            report["status"] = "network_anchored"
            report["canonical_interpretation"] = {
                "G1": {
                    "positive_end": "Default/transmodal",
                    "negative_end": "Visual and somatomotor/unimodal",
                    "anchor_mean_difference": g1_delta,
                    "standardized_anchor_separation": g1_delta / g1_scale,
                },
                "G2": {
                    "positive_end": "Visual",
                    "negative_end": "Somatomotor",
                    "anchor_mean_difference": g2_delta,
                    "standardized_anchor_separation": g2_delta / g2_scale,
                },
            }
            if g1_delta / g1_scale < 0.5:
                report["warnings"].append(
                    "G1默认网络与感觉网络锚点分离较弱；经典感觉—跨模态命名需谨慎。"
                )
            if g2_delta / g2_scale < 0.5:
                report["warnings"].append(
                    "G2视觉与感觉运动锚点分离较弱；经典视觉—感觉运动命名需谨慎。"
                )
        else:
            report["warnings"].append(
                "标签表含network列，但缺少Default、Visual或Somatomotor锚点；"
                "未自动命名G1/G2。"
            )
    else:
        report["warnings"].append(
            "当前图谱没有功能网络标签；软件仅报告G1/G2两端脑区，"
            "不自动声称其符合经典感觉—跨模态或视觉—感觉运动轴。"
        )

    network_rows: list[dict] = []
    if "network" in labels.columns:
        for component in components:
            values = output[:, component - 1]
            for network, indices in labels.groupby("network", sort=False).groups.items():
                selected = values[np.asarray(list(indices), dtype=int)]
                network_rows.append(
                    {
                        "gradient": f"G{component}",
                        "gradient_index": component,
                        "network": str(network),
                        "n_nodes": int(len(selected)),
                        "mean_gradient_score": float(np.mean(selected)),
                        "sd_gradient_score": float(np.std(selected, ddof=1)),
                        "minimum_gradient_score": float(np.min(selected)),
                        "maximum_gradient_score": float(np.max(selected)),
                    }
                )

    extreme_rows: list[dict] = []
    n_extreme = min(10, max(1, output.shape[0] // 10))
    for component in components:
        values = output[:, component - 1]
        order = np.argsort(values)
        for end_name, selected_indices in (
            ("low", order[:n_extreme]),
            ("high", order[-n_extreme:][::-1]),
        ):
            for rank, node_offset in enumerate(selected_indices, start=1):
                row = labels.iloc[int(node_offset)]
                record = {
                    "gradient": f"G{component}",
                    "gradient_index": component,
                    "end": end_name,
                    "rank_within_end": rank,
                    "node_index": int(row["node_index"]),
                    "region_name": str(row["region_name"]),
                    "gradient_score": float(values[node_offset]),
                }
                if "network" in labels.columns:
                    record["network"] = str(row["network"])
                extreme_rows.append(record)

    return (
        output,
        pd.DataFrame(network_rows),
        pd.DataFrame(extreme_rows),
        report,
    )
