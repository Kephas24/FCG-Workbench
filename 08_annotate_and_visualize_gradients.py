from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fcg_chinese_report import (
    create_chinese_paper_package,
    create_chinese_thesis_figure_package,
)
from fcg_gradient_selection import (
    require_gradient_qc_passed,
    require_summary_selection_matches,
    resolve_analysis_components,
)

from fcg_atlas import load_atlas_coordinates, load_atlas_labels
from fcg_io import (
    get_figure_dpi,
    get_project_paths,
    load_config,
    require_qc_passed,
    resolve_path,
    save_figure_pdf_tiff,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="给功能连接梯度结果添加脑区标签并生成空间可视化"
    )
    parser.add_argument("--config", default="fcg_config.toml")
    return parser.parse_args()


def configure_figure_style(dpi: int = 600) -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Calibri", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": dpi,
        }
    )


def build_atlas_table(labels: pd.DataFrame, coordinates: np.ndarray) -> pd.DataFrame:
    if len(labels) != len(coordinates):
        raise ValueError(
            f"标签数({len(labels)})与坐标数({len(coordinates)})不一致"
        )
    expected = np.arange(1, len(labels) + 1)
    if not np.array_equal(labels["node_index"].to_numpy(), expected):
        raise ValueError("node_index必须从1连续编号到节点总数")
    atlas = labels.copy()
    atlas[["x", "y", "z"]] = coordinates
    if "hemisphere" not in atlas.columns:
        atlas["hemisphere"] = np.where(atlas["x"] < 0, "L", "R")
    return atlas


def merge_atlas(table: pd.DataFrame, atlas: pd.DataFrame, source_name: str) -> pd.DataFrame:
    if "node_index" not in table.columns:
        raise ValueError(f"{source_name}缺少node_index列")
    overlapping = [
        column
        for column in atlas.columns
        if column != "node_index" and column in table.columns
    ]
    output = table.drop(columns=overlapping).merge(
        atlas, on="node_index", how="left", validate="many_to_one"
    )
    if output["region_name"].isna().any():
        missing = output.loc[output["region_name"].isna(), "node_index"].unique()
        raise ValueError(f"{source_name}存在无法匹配的节点：{missing.tolist()}")
    return output


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def write_brainnet_node(
    atlas: pd.DataFrame,
    color_values: np.ndarray,
    node_sizes: np.ndarray,
    output_file: Path,
) -> None:
    color_values = np.asarray(color_values, dtype=float)
    node_sizes = np.asarray(node_sizes, dtype=float)
    if len(color_values) != len(atlas) or len(node_sizes) != len(atlas):
        raise ValueError("BrainNet数值长度与节点数不一致")
    lines = []
    for row_index, row in atlas.reset_index(drop=True).iterrows():
        lines.append(
            f"{row['x']:.6f}\t{row['y']:.6f}\t{row['z']:.6f}\t"
            f"{color_values[row_index]:.10g}\t{node_sizes[row_index]:.6f}\t"
            f"{row['region_name']}"
        )
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def scatter_projection(
    ax: plt.Axes,
    atlas: pd.DataFrame,
    values: np.ndarray,
    view: str,
    cmap: str,
    vmin: float,
    vmax: float,
    sizes: np.ndarray | None = None,
) -> None:
    if view == "axial":
        horizontal, vertical = atlas["x"], atlas["y"]
        xlabel, ylabel = "L–R (x)", "P–A (y)"
    elif view == "coronal":
        horizontal, vertical = atlas["x"], atlas["z"]
        xlabel, ylabel = "L–R (x)", "I–S (z)"
    elif view == "sagittal":
        horizontal, vertical = atlas["y"], atlas["z"]
        xlabel, ylabel = "P–A (y)", "I–S (z)"
    else:
        raise ValueError(f"未知视图：{view}")
    if sizes is None:
        sizes = np.full(len(atlas), 24.0)
    scatter = ax.scatter(
        horizontal,
        vertical,
        c=values,
        s=sizes,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        edgecolors="black",
        linewidths=0.25,
    )
    ax.axvline(0, color="#999999", linewidth=0.4, linestyle=":")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal", adjustable="box")
    return scatter


def save_figure(fig: plt.Figure, output_stem: Path) -> None:
    save_figure_pdf_tiff(
        fig,
        output_stem,
        int(matplotlib.rcParams["savefig.dpi"]),
    )
    plt.close(fig)


def plot_reference_gradients(
    reference: pd.DataFrame,
    atlas: pd.DataFrame,
    components: list[int],
    output_stem: Path,
) -> None:
    views = ["axial", "coronal", "sagittal"]
    fig, axes = plt.subplots(
        len(components), len(views),
        figsize=(7.2, 2.8 * len(components)), squeeze=False,
        layout="constrained",
    )
    for row_index, component in enumerate(components):
        values = reference[f"gradient_{component}"].to_numpy(dtype=float)
        limit = max(float(np.max(np.abs(values))), np.finfo(float).eps)
        for column_index, view in enumerate(views):
            scatter = scatter_projection(
                axes[row_index, column_index], atlas, values, view, "PuOr_r", -limit, limit
            )
            axes[row_index, column_index].set_title(f"G{component} | {view}")
        colorbar = fig.colorbar(scatter, ax=axes[row_index, :], fraction=0.02, pad=0.02)
        colorbar.set_label("Gradient score")
    fig.suptitle("Reference functional connectivity gradients", fontsize=10)
    save_figure(fig, output_stem)


def plot_group_gradients(
    group_summary: pd.DataFrame,
    atlas: pd.DataFrame,
    components: list[int],
    output_stem: Path,
) -> None:
    groups = group_summary["group"].drop_duplicates().astype(str).tolist()
    maximum = float(group_summary["mean"].abs().max())
    maximum = max(maximum, np.finfo(float).eps)
    fig, axes = plt.subplots(
        len(groups), len(components),
        figsize=(2.4 * len(components), 2.8 * len(groups)), squeeze=False,
        layout="constrained",
    )
    for row_index, group in enumerate(groups):
        for column_index, component in enumerate(components):
            selected = group_summary.loc[
                (group_summary["group"].astype(str) == group)
                & (group_summary["gradient"] == f"G{component}")
            ].sort_values("node_index")
            if len(selected) != len(atlas):
                raise ValueError(f"{group} G{component}的节点数不完整")
            scatter = scatter_projection(
                axes[row_index, column_index], atlas, selected["mean"].to_numpy(),
                "axial", "PuOr_r", -maximum, maximum
            )
            axes[row_index, column_index].set_title(f"{group} | G{component}")
    colorbar = fig.colorbar(scatter, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
    colorbar.set_label("Mean aligned gradient score")
    fig.suptitle("Group mean gradients (descriptive)", fontsize=10)
    save_figure(fig, output_stem)


def plot_omnibus_maps(
    omnibus: pd.DataFrame,
    atlas: pd.DataFrame,
    alpha: float,
    output_stem: Path,
    outcome_label: str = "Selected-space nodal eccentricity",
) -> None:
    selected = omnibus.sort_values("node_index")
    values = -np.log10(selected["p_FDR_BH"].clip(lower=1e-300).to_numpy())
    significant = selected["reject_FDR"].to_numpy(dtype=bool)
    sizes = np.where(significant, 55.0, 20.0)
    maximum = max(float(np.max(values)), 1.0)
    fig, ax = plt.subplots(figsize=(4.0, 3.3), layout="constrained")
    scatter = scatter_projection(
        ax, atlas, values, "axial", "viridis", 0.0, maximum, sizes
    )
    ax.set_title(f"{outcome_label} | FDR n={significant.sum()}")
    colorbar = fig.colorbar(scatter, ax=ax, fraction=0.04, pad=0.03)
    colorbar.set_label("-log10(BH-FDR adjusted p)")
    colorbar.ax.axhline(-np.log10(alpha), color="#D55E00", linewidth=1)
    fig.suptitle("Node-wise omnibus group effects", fontsize=10)
    save_figure(fig, output_stem)


def plot_pairwise_effects(
    pairwise: pd.DataFrame,
    atlas: pd.DataFrame,
    output_stem: Path,
    outcome_label: str = "Node-wise outcome",
    significant_only: bool = False,
) -> None:
    contrasts = pairwise["contrast"].drop_duplicates().astype(str).tolist()
    limit = max(float(pairwise["adjusted_difference"].abs().max()), np.finfo(float).eps)
    fig, axes = plt.subplots(
        1, len(contrasts),
        figsize=(2.5 * len(contrasts), 3.0), squeeze=False,
        layout="constrained",
    )
    for column_index, contrast in enumerate(contrasts):
        selected = pairwise.loc[
            pairwise["contrast"].astype(str) == contrast
        ].sort_values("node_index")
        significant = selected["reject_Holm"].to_numpy(dtype=bool)
        sizes = (
            np.where(significant, 55.0, 0.0)
            if significant_only
            else np.where(significant, 55.0, 20.0)
        )
        scatter = scatter_projection(
            axes[0, column_index], atlas,
            selected["adjusted_difference"].to_numpy(), "axial",
            "PuOr_r", -limit, limit, sizes,
        )
        axes[0, column_index].set_title(
            f"{contrast}\nprotected Holm n={significant.sum()}"
        )
    colorbar = fig.colorbar(scatter, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
    colorbar.set_label("Adjusted difference (group A - group B)")
    subtitle = (
        "Holm-significant effects after omnibus BH-FDR gate"
        if significant_only
        else "unthresholded effects; protected Holm-significant nodes enlarged"
    )
    fig.suptitle(f"{outcome_label}: {subtitle}", fontsize=10)
    save_figure(fig, output_stem)


def main() -> None:
    args = parse_args()
    config, config_base_dir = load_config(args.config)
    require_qc_passed(args.config)
    figure_dpi = get_figure_dpi(config)
    configure_figure_style(figure_dpi)
    _, output_root = get_project_paths(config, config_base_dir)
    require_gradient_qc_passed(config, output_root)
    require_summary_selection_matches(config, output_root)

    atlas_config = config["atlas"]
    reference_config = config["reference"]
    gradient_config = config["gradient"]
    summary_config = config["summary"]
    statistics_config = config["statistics"]
    node_config = config["node_statistics"]
    atlas_name = str(atlas_config.get("name", "atlas"))
    reference_name = str(reference_config.get("name", "reference"))
    components = resolve_analysis_components(config, output_root)
    alpha = float(statistics_config.get("alpha", 0.05))

    labels_file = resolve_path(config_base_dir, atlas_config["labels_file"])
    coordinates_file = resolve_path(config_base_dir, atlas_config["coordinates_file"])
    coordinate_format = str(atlas_config.get("coordinates_format", "brainnet_node"))
    output_subdir = str(atlas_config.get("output_subdir", "08_anatomical_visualization"))

    labels = load_atlas_labels(labels_file)
    coordinates = load_atlas_coordinates(coordinates_file, coordinate_format)
    atlas = build_atlas_table(labels, coordinates)
    n_nodes = len(atlas)

    validation_summary: dict = {"performed": False}
    validation_value = str(atlas_config.get("validation_coordinates_file", "")).strip()
    if validation_value:
        validation_file = resolve_path(config_base_dir, validation_value)
        if validation_file.exists():
            validation_coordinates = load_atlas_coordinates(
                validation_file, "brainnet_node"
            )
            if validation_coordinates.shape != coordinates.shape:
                raise ValueError("验证坐标文件的节点数与当前坐标文件不一致")
            distances = np.linalg.norm(coordinates - validation_coordinates, axis=1)
            tolerance = float(atlas_config.get("coordinate_tolerance_mm", 5.0))
            if float(distances.max()) > tolerance:
                raise ValueError(
                    f"坐标顺序验证失败：最大差异{distances.max():.3f} mm超过{tolerance} mm"
                )
            validation_summary = {
                "performed": True,
                "file": str(validation_file),
                "mean_distance_mm": float(distances.mean()),
                "maximum_distance_mm": float(distances.max()),
                "maximum_distance_node": int(np.argmax(distances) + 1),
                "tolerance_mm": tolerance,
            }

    reference_dir = (
        output_root
        / str(gradient_config.get("output_subdir", "03_reference_gradient"))
        / reference_name
    )
    summary_dir = (
        output_root
        / str(summary_config.get("output_subdir", "05_gradient_summary"))
        / reference_name
    )
    node_dir = (
        output_root
        / str(node_config.get("output_subdir", "07_node_statistics"))
        / reference_name
    )
    node_settings_file = node_dir / "node_statistics_settings.json"
    if not node_settings_file.exists():
        raise FileNotFoundError("找不到第7步统计设置，请先运行第7步")
    node_settings = json.loads(node_settings_file.read_text(encoding="utf-8"))
    if [int(value) for value in node_settings.get("components", [])] != components:
        raise RuntimeError("第7步结果与当前勾选梯度不一致，请重新运行第7步")
    reference_file = reference_dir / f"{reference_name}_gradients.csv"
    axis_report_file = reference_dir / f"{reference_name}_axis_interpretation.json"
    group_file = summary_dir / "group_node_gradient_summary.csv"
    analysis_mode = str(node_config.get("analysis_mode", "both"))
    statistical_families = []
    if analysis_mode in {"regional_gradient_scores", "both"}:
        statistical_families.append(
            (
                "regional_gradient_scores",
                node_dir / "regional_gradient_score_omnibus_tests.csv",
                node_dir / "regional_gradient_score_pairwise_tests.csv",
            )
        )
    if analysis_mode in {"nodal_eccentricity", "both"}:
        statistical_families.append(
            (
                "nodal_eccentricity",
                node_dir / "nodewise_omnibus_tests.csv",
                node_dir / "nodewise_pairwise_tests.csv",
            )
        )
    for required_file in [reference_file, group_file, *[
        file for _, omnibus_file, pairwise_file in statistical_families
        for file in (omnibus_file, pairwise_file)
    ]]:
        if not required_file.exists():
            raise FileNotFoundError(f"找不到上游结果：{required_file}")

    reference = pd.read_csv(reference_file).sort_values("node_index")
    axis_interpretation = (
        json.loads(axis_report_file.read_text(encoding="utf-8"))
        if axis_report_file.exists()
        else {"status": "not_available", "warnings": ["未找到第3步梯度轴解释报告"]}
    )
    group_summary = pd.read_csv(group_file)
    statistical_tables = {
        family_name: (pd.read_csv(omnibus_file), pd.read_csv(pairwise_file))
        for family_name, omnibus_file, pairwise_file in statistical_families
    }
    for family_name, (omnibus, pairwise) in statistical_tables.items():
        missing_omnibus = {"p_FDR_BH", "reject_FDR"} - set(omnibus.columns)
        missing_pairwise = {
            "posthoc_tested",
            "p_Holm",
            "reject_Holm",
        } - set(pairwise.columns)
        if missing_omnibus or missing_pairwise:
            raise ValueError(
                f"{family_name}仍是旧版第7步结果；请先重新运行第7步后再运行第8步。"
                f" 缺少字段：{sorted(missing_omnibus | missing_pairwise)}"
            )
    if len(reference) != n_nodes:
        raise ValueError(f"参考梯度节点数({len(reference)})与图谱节点数({n_nodes})不一致")
    for component in components:
        if f"gradient_{component}" not in reference.columns:
            raise ValueError(f"参考梯度中缺少gradient_{component}")

    reference_annotated = merge_atlas(reference, atlas, "参考梯度")
    group_annotated = merge_atlas(group_summary, atlas, "分组梯度汇总")

    output_dir = output_root / output_subdir / reference_name
    table_dir = output_dir / "tables"
    figure_dir = output_dir / "figures"
    brainnet_dir = output_dir / "brainnet_nodes"
    for directory in [table_dir, figure_dir, brainnet_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    atlas.to_csv(table_dir / f"{atlas_name}_nodes.csv", index=False, encoding="utf-8-sig")
    reference_annotated.to_csv(
        table_dir / "reference_gradients_annotated.csv", index=False, encoding="utf-8-sig"
    )
    group_annotated.to_csv(
        table_dir / "group_node_gradients_annotated.csv", index=False, encoding="utf-8-sig"
    )
    for family_name, (omnibus, pairwise) in statistical_tables.items():
        merge_atlas(omnibus, atlas, f"{family_name}总体检验").to_csv(
            table_dir / f"{family_name}_omnibus_annotated.csv",
            index=False,
            encoding="utf-8-sig",
        )
        merge_atlas(pairwise, atlas, f"{family_name}两两比较").to_csv(
            table_dir / f"{family_name}_pairwise_annotated.csv",
            index=False,
            encoding="utf-8-sig",
        )
        merge_atlas(
            pairwise.loc[pairwise["posthoc_tested"]],
            atlas,
            f"{family_name}保护性事后比较",
        ).to_csv(
            table_dir / f"{family_name}_protected_posthoc_annotated.csv",
            index=False,
            encoding="utf-8-sig",
        )
        merge_atlas(
            pairwise.loc[pairwise["reject_Holm"]],
            atlas,
            f"{family_name}显著保护性事后比较",
        ).to_csv(
            table_dir / f"{family_name}_significant_protected_posthoc_annotated.csv",
            index=False,
            encoding="utf-8-sig",
        )

    ranking_rows = []
    for component in components:
        column = f"gradient_{component}"
        ranked = reference_annotated.sort_values(column).reset_index(drop=True)
        for rank_index, row in ranked.iterrows():
            ranking_rows.append(
                {
                    "gradient": f"G{component}",
                    "rank_low_to_high": rank_index + 1,
                    "percentile": 100.0 * rank_index / max(n_nodes - 1, 1),
                    "node_index": int(row["node_index"]),
                    "region_name": row["region_name"],
                    "hemisphere": row["hemisphere"],
                    "gradient_score": float(row[column]),
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "z": float(row["z"]),
                }
            )
    pd.DataFrame(ranking_rows).to_csv(
        table_dir / "reference_gradient_rankings.csv", index=False, encoding="utf-8-sig"
    )

    constant_size = np.full(n_nodes, 3.0)
    for component in components:
        values = reference[f"gradient_{component}"].to_numpy(dtype=float)
        write_brainnet_node(
            atlas, values, constant_size,
            brainnet_dir / f"reference_G{component}.node",
        )
    for (group, gradient), selected in group_summary.groupby(
        ["group", "gradient"], sort=False, observed=True
    ):
        selected = selected.sort_values("node_index")
        write_brainnet_node(
            atlas, selected["mean"].to_numpy(dtype=float), constant_size,
            brainnet_dir / f"group_{safe_name(group)}_{safe_name(gradient)}.node",
        )
    for family_name, (omnibus, pairwise) in statistical_tables.items():
        for gradient, selected in omnibus.groupby(
            "gradient", sort=False, observed=True
        ):
            selected = selected.sort_values("node_index")
            q_values = selected["p_FDR_BH"].clip(lower=1e-300).to_numpy(float)
            significance = selected["reject_FDR"].to_numpy(bool)
            prefix = f"{family_name}_{safe_name(gradient)}_omnibus"
            write_brainnet_node(
                atlas,
                -np.log10(q_values),
                constant_size,
                brainnet_dir / f"{prefix}_unthresholded_neglog10q.node",
            )
            write_brainnet_node(
                atlas,
                -np.log10(q_values),
                np.where(significance, 5.0, 0.0),
                brainnet_dir / f"{prefix}_FDR_thresholded.node",
            )
            plot_omnibus_maps(
                selected,
                atlas,
                alpha,
                figure_dir / f"{family_name}_{safe_name(gradient)}_omnibus_FDR_map",
                outcome_label=f"{family_name} | {gradient}",
            )
        for (gradient, contrast), selected in pairwise.groupby(
            ["gradient", "contrast"], sort=False, observed=True
        ):
            selected = selected.sort_values("node_index")
            effects = selected["adjusted_difference"].to_numpy(float)
            significance = selected["reject_Holm"].to_numpy(bool)
            prefix = (
                f"{family_name}_{safe_name(gradient)}_pairwise_"
                f"{safe_name(contrast)}"
            )
            write_brainnet_node(
                atlas,
                effects,
                constant_size,
                brainnet_dir / f"{prefix}_unthresholded_effect.node",
            )
            write_brainnet_node(
                atlas,
                effects,
                np.where(significance, 5.0, 0.0),
                brainnet_dir / f"{prefix}_protected_Holm_thresholded.node",
            )
        for gradient, selected in pairwise.groupby(
            "gradient", sort=False, observed=True
        ):
            plot_pairwise_effects(
                selected,
                atlas,
                figure_dir / f"{family_name}_{safe_name(gradient)}_pairwise_effect_maps",
                outcome_label=f"{family_name} | {gradient}",
            )
            plot_pairwise_effects(
                selected,
                atlas,
                figure_dir
                / f"{family_name}_{safe_name(gradient)}_protected_posthoc_maps",
                outcome_label=f"{family_name} | {gradient}",
                significant_only=True,
            )

    plot_reference_gradients(
        reference, atlas, components, figure_dir / "reference_gradients_spatial_maps"
    )
    plot_group_gradients(
        group_summary, atlas, components, figure_dir / "group_mean_gradients_spatial_maps"
    )
    chinese_paper_package = create_chinese_paper_package(
        config=config,
        output_root=output_root,
        reference_name=reference_name,
        components=components,
        atlas=atlas,
        reference=reference,
        statistical_tables=statistical_tables,
        output_dir=output_dir,
        alpha=alpha,
        dpi=figure_dpi,
    )
    thesis_environment = os.environ.get(
        "FCG_GENERATE_CHINESE_THESIS_FIGURES"
    )
    if thesis_environment is None:
        generate_chinese_thesis_figures = bool(
            config.get("reporting", {}).get(
                "create_chinese_thesis_figure_package", False
            )
        )
    else:
        normalized = thesis_environment.strip().lower()
        if normalized not in {"0", "1", "false", "true", "no", "yes"}:
            raise ValueError(
                "FCG_GENERATE_CHINESE_THESIS_FIGURES只能为0/1或false/true"
            )
        generate_chinese_thesis_figures = normalized in {"1", "true", "yes"}
    chinese_thesis_figure_package = create_chinese_thesis_figure_package(
        config=config,
        output_root=output_root,
        reference_name=reference_name,
        components=components,
        atlas=atlas,
        reference=reference,
        group_summary=group_summary,
        statistical_tables=statistical_tables,
        output_dir=output_dir,
        alpha=alpha,
        enabled=generate_chinese_thesis_figures,
    )
    manifest = {
        "atlas_name": atlas_name,
        "n_nodes": n_nodes,
        "labels_file": str(labels_file),
        "coordinates_file": str(coordinates_file),
        "coordinate_validation": validation_summary,
        "reference_name": reference_name,
        "components": components,
        "axis_interpretation": axis_interpretation,
        "statistical_maps": {
            "analysis_mode": analysis_mode,
            "primary_when_both": "regional_gradient_scores",
            "secondary_when_both": "nodal_eccentricity",
            "omnibus_primary_p_value": "p_FDR_BH",
            "posthoc_primary_p_value": "p_Holm",
            "posthoc_gate": "omnibus reject_FDR == true",
            "posthoc_correction": "Holm across all planned contrasts within each selected node",
            "analysis_components": components,
            "effect_maps": "unthresholded and explicitly labelled as such",
            "significance_threshold": alpha,
        },
        "brainnet_surface_file": str(atlas_config.get("brainnet_surface_file", "")),
        "figure_formats": [
            "vector PDF",
            f"lossless LZW TIFF {figure_dpi} dpi",
        ],
        "chinese_paper_package": chinese_paper_package,
        "chinese_thesis_figure_package": chinese_thesis_figure_package,
    }
    (output_dir / "anatomical_visualization_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("图谱：", atlas_name)
    print("节点数量：", n_nodes)
    print("标签文件：", labels_file)
    print("坐标文件：", coordinates_file)
    if validation_summary["performed"]:
        print(
            "坐标顺序验证通过：平均差异 "
            f"{validation_summary['mean_distance_mm']:.3f} mm，最大差异 "
            f"{validation_summary['maximum_distance_mm']:.3f} mm"
        )
    print("参考梯度：", components)
    for family_name, (omnibus, pairwise) in statistical_tables.items():
        print(
            f"{family_name} FDR显著总体节点：",
            int(omnibus["reject_FDR"].sum()),
        )
        print(
            f"{family_name} 保护性事后Holm显著比较：",
            int(pairwise["reject_Holm"].sum()),
        )
    print("\n结果保存目录：")
    print(output_dir)
    if chinese_paper_package.get("enabled"):
        print("中文论文结果目录：", chinese_paper_package["paper_directory"])
    if chinese_thesis_figure_package.get("enabled"):
        print(
            "中文毕业论文图片插图目录：",
            chinese_thesis_figure_package["directory"],
        )
    print("\n第8步完成：脑区解剖标注、BrainNet节点文件和空间图已生成。")


if __name__ == "__main__":
    main()
