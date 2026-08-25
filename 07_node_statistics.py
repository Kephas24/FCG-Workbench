from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fcg_atlas import load_atlas_labels
from fcg_gradient_selection import (
    require_gradient_qc_passed,
    require_summary_selection_matches,
    resolve_analysis_components,
)
from fcg_io import (
    get_figure_dpi,
    get_project_paths,
    get_software_versions,
    load_config,
    require_qc_passed,
    resolve_path,
    save_figure_pdf_tiff,
)
from fcg_permutation import (
    build_design_matrix,
    build_pairwise_contrasts,
    freedman_lane_glm,
    make_exchangeability_labels,
)
from fcg_statistics import apply_multiplicity, fit_hc3_family, require_complete_data


VALID_MODES = {"regional_gradient_scores", "nodal_eccentricity", "both"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="区域梯度值和/或节点偏心度的HC3 GLM与置换敏感性分析"
    )
    parser.add_argument("--config", default="fcg_config.toml")
    parser.add_argument("--permutations", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def load_labels(config: dict, config_base_dir: Path, n_nodes: int) -> pd.DataFrame:
    value = str(config.get("atlas", {}).get("labels_file", "")).strip()
    if not value:
        return pd.DataFrame(
            {
                "node_index": np.arange(1, n_nodes + 1),
                "region_name": [f"Node_{index:03d}" for index in range(1, n_nodes + 1)],
            }
        )
    labels = load_atlas_labels(resolve_path(config_base_dir, value))
    if len(labels) != n_nodes:
        raise ValueError("图谱标签数与结局矩阵节点数不一致")
    return labels


def fit_node_family(
    outcomes: np.ndarray,
    family_name: str,
    component: int | None,
    design,
    contrast_names: list[str],
    contrast_matrix: np.ndarray,
    contrast_pairs: list[tuple[str, str]],
    labels: pd.DataFrame,
    alpha: float,
    space_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n_nodes = outcomes.shape[1]
    outcome_names = [f"node_{index:03d}" for index in range(1, n_nodes + 1)]
    omnibus, pairwise, diagnostics = fit_hc3_family(
        outcomes=outcomes,
        outcome_names=outcome_names,
        design=design,
        contrast_names=contrast_names,
        contrast_matrix=contrast_matrix,
        contrast_pairs=contrast_pairs,
        alpha=alpha,
    )
    omnibus["node_index"] = np.arange(1, n_nodes + 1)
    diagnostics["node_index"] = np.arange(1, n_nodes + 1)
    pairwise["node_index"] = pairwise["outcome"].str.extract(
        r"(\d+)", expand=False
    ).astype(int)

    # 保护性事后分析：每个预先指定梯度先在全部节点中校正总体检验；
    # 只有总体BH-FDR阳性节点进入事后两两比较，并在每个节点内用Holm
    # 校正全部计划对比。全部节点的原始两两效应仍保留，便于透明展示，
    # 但未通过总体检验的节点明确标记为未进行推断性事后检验。
    omnibus = apply_multiplicity(
        omnibus, "p_value_HC3", "fdr_bh", "p_FDR_BH", "reject_FDR", alpha
    )
    # 兼容旧结果读取代码；p_FDR_BH是statsmodels返回的BH校正P值。
    omnibus["q_FDR_BH"] = omnibus["p_FDR_BH"]
    omnibus_support = omnibus.set_index("node_index")["reject_FDR"]
    pairwise["omnibus_reject_FDR"] = pairwise["node_index"].map(
        omnibus_support
    ).astype(bool)
    pairwise["posthoc_tested"] = pairwise["omnibus_reject_FDR"]
    pairwise["p_Holm"] = np.nan
    pairwise["reject_Holm"] = False
    for node_index, node_rows in pairwise.loc[pairwise["posthoc_tested"]].groupby(
        "node_index", sort=False, observed=True
    ):
        corrected = apply_multiplicity(
            node_rows,
            "p_value_HC3",
            "holm",
            "p_Holm",
            "reject_Holm",
            alpha,
        )
        pairwise.loc[corrected.index, "p_Holm"] = corrected["p_Holm"]
        pairwise.loc[corrected.index, "reject_Holm"] = corrected["reject_Holm"]
    pairwise["reject_Holm"] = pairwise["reject_Holm"].astype(bool)
    # 保留旧字段名作为兼容别名；其含义现为“总体FDR门控 + ROI内Holm”。
    pairwise["hierarchically_supported"] = pairwise["reject_Holm"]

    gradient = f"G{component}" if component is not None else space_label
    correction_family = (
        f"{gradient}: BH-FDR across nodes for omnibus; Holm across contrasts "
        "within each omnibus-positive node"
        if component is not None
        else "nodal eccentricity: BH-FDR across nodes for omnibus; Holm across "
        "contrasts within each omnibus-positive node"
    )
    for table in (omnibus, pairwise, diagnostics):
        table.insert(0, "outcome_family", family_name)
        table.insert(1, "gradient", gradient)
        table.insert(2, "gradient_index", component)
        table.insert(3, "correction_family", correction_family)
        table.drop(columns=["outcome"], inplace=True, errors="ignore")
        table.reset_index(drop=True, inplace=True)
    omnibus = omnibus.merge(labels, on="node_index", how="left", validate="one_to_one")
    diagnostics = diagnostics.merge(labels, on="node_index", how="left", validate="one_to_one")
    pairwise = pairwise.merge(labels, on="node_index", how="left", validate="many_to_one")
    return omnibus, pairwise, diagnostics


def save_q_plot(
    table: pd.DataFrame,
    output_file: Path,
    title: str,
    alpha: float,
    dpi: int,
) -> None:
    rows, row_names = [], []
    for gradient, selected in table.groupby("gradient", sort=False, observed=True):
        rows.append(-np.log10(np.clip(selected["p_FDR_BH"].to_numpy(float), 1e-300, 1)))
        row_names.append(str(gradient))
    values = np.vstack(rows)
    fig, ax = plt.subplots(figsize=(14, max(3.2, 0.65 * len(rows) + 2.2)))
    image = ax.imshow(values, aspect="auto", cmap="viridis")
    ax.set_yticks(np.arange(len(row_names)), row_names)
    ax.set_xlabel("Node index")
    ax.set_title(title)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("-log10(BH-FDR adjusted p)")
    ax.text(1.0, 1.02, f"FDR threshold={alpha:g}", transform=ax.transAxes, ha="right", fontsize=8)
    fig.tight_layout()
    save_figure_pdf_tiff(fig, output_file, dpi)
    plt.close(fig)


def save_effect_plot(
    table: pd.DataFrame,
    output_file: Path,
    title: str,
    dpi: int,
    significant_only: bool = False,
) -> None:
    if table.empty:
        return
    plot_table = table.copy()
    plot_table["row"] = plot_table["gradient"].astype(str) + " | " + plot_table[
        "contrast"
    ].astype(str)
    pivot = plot_table.pivot(index="row", columns="node_index", values="adjusted_difference")
    if significant_only:
        significance = plot_table.pivot(
            index="row", columns="node_index", values="reject_Holm"
        ).astype(bool)
        pivot = pivot.where(significance)
    finite_values = np.abs(pivot.to_numpy(float))
    limit = float(np.nanmax(finite_values)) if np.isfinite(finite_values).any() else 1.0
    if not np.isfinite(limit) or limit == 0:
        limit = 1.0
    fig, ax = plt.subplots(figsize=(14, max(4, 0.55 * len(pivot) + 2)))
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#E6E6E6")
    image = ax.imshow(
        pivot.to_numpy(float), aspect="auto", cmap=cmap, vmin=-limit, vmax=limit
    )
    ax.set_yticks(np.arange(len(pivot)), pivot.index)
    ax.set_xlabel("Node index")
    ax.set_title(title)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("covariate-adjusted group A - group B")
    if significant_only:
        ax.text(
            1.0,
            1.02,
            "colored cells: omnibus BH-FDR passed and post-hoc Holm p < alpha",
            transform=ax.transAxes,
            ha="right",
            fontsize=8,
        )
    fig.tight_layout()
    save_figure_pdf_tiff(fig, output_file, dpi)
    plt.close(fig)


def permutation_family(
    outcomes: np.ndarray,
    family_name: str,
    component: int | None,
    design,
    contrast_names: list[str],
    contrast_matrix: np.ndarray,
    contrast_pairs: list[tuple[str, str]],
    block_labels: np.ndarray | None,
    n_permutations: int,
    random_state: int,
    progress_every: int,
    alpha: float,
    labels: pd.DataFrame,
    space_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    result = freedman_lane_glm(
        outcomes=outcomes,
        full_design=design.full.to_numpy(float),
        reduced_design=design.reduced.to_numpy(float),
        contrasts=contrast_matrix,
        n_permutations=n_permutations,
        random_state=random_state,
        block_labels=block_labels,
        confidence_level=1.0 - alpha,
        progress_every=progress_every,
        progress_label=f"第7步 {family_name}",
    )
    observed = result["observed"]
    gradient = f"G{component}" if component is not None else space_label
    omnibus = pd.DataFrame(
        {
            "outcome_family": family_name,
            "gradient": gradient,
            "gradient_index": component,
            "node_index": np.arange(1, outcomes.shape[1] + 1),
            "F_OLS": observed["F"],
            "p_permutation_uncorrected": result["p_F_uncorrected"],
            "p_FWER_maxF": result["p_F_max"],
        }
    )
    omnibus["reject_FWER"] = omnibus["p_FWER_maxF"] < alpha
    pairwise_rows = []
    for contrast_index, (contrast_name, pair) in enumerate(zip(contrast_names, contrast_pairs)):
        for node_offset in range(outcomes.shape[1]):
            p_primary = result["p_T_FWER_all_contrasts"][contrast_index, node_offset]
            pairwise_rows.append(
                {
                    "outcome_family": family_name,
                    "gradient": gradient,
                    "gradient_index": component,
                    "node_index": node_offset + 1,
                    "contrast": contrast_name,
                    "group_a": pair[0],
                    "group_b": pair[1],
                    "adjusted_difference_OLS": observed["effects"][contrast_index, node_offset],
                    "p_permutation_uncorrected": result["p_T_uncorrected"][contrast_index, node_offset],
                    "p_FWER_within_contrast": result["p_T_max_within_contrast"][contrast_index, node_offset],
                    "p_FWER_all_nodes_and_contrasts": p_primary,
                    "reject_FWER": p_primary < alpha,
                }
            )
    return (
        omnibus.merge(labels, on="node_index", how="left", validate="one_to_one"),
        pd.DataFrame(pairwise_rows).merge(labels, on="node_index", how="left", validate="many_to_one"),
    )


def save_result_family(
    output_dir: Path,
    prefix: str,
    omnibus: pd.DataFrame,
    pairwise: pd.DataFrame,
    diagnostics: pd.DataFrame,
    alpha: float,
    dpi: int,
    title: str,
) -> dict:
    paths = {
        "omnibus": output_dir / f"{prefix}_omnibus_tests.csv",
        "significant_omnibus": output_dir / f"{prefix}_significant_omnibus.csv",
        "pairwise": output_dir / f"{prefix}_pairwise_tests.csv",
        "protected_posthoc": output_dir / f"{prefix}_protected_posthoc_tests.csv",
        "significant_protected_posthoc": output_dir / f"{prefix}_significant_protected_posthoc.csv",
        "supported_pairwise": output_dir / f"{prefix}_hierarchically_supported_pairwise.csv",
        "diagnostics": output_dir / f"{prefix}_model_diagnostics.csv",
        "q_plot": output_dir / f"{prefix}_omnibus_q_heatmap.pdf",
        "effect_plot": output_dir / f"{prefix}_pairwise_effect_heatmap.pdf",
        "protected_posthoc_plot": output_dir / f"{prefix}_protected_posthoc_effect_heatmap.pdf",
    }
    omnibus.to_csv(paths["omnibus"], index=False, encoding="utf-8-sig")
    omnibus.loc[omnibus["reject_FDR"]].to_csv(
        paths["significant_omnibus"], index=False, encoding="utf-8-sig"
    )
    pairwise.to_csv(paths["pairwise"], index=False, encoding="utf-8-sig")
    pairwise.loc[pairwise["posthoc_tested"]].to_csv(
        paths["protected_posthoc"], index=False, encoding="utf-8-sig"
    )
    pairwise.loc[pairwise["reject_Holm"]].to_csv(
        paths["significant_protected_posthoc"], index=False, encoding="utf-8-sig"
    )
    pairwise.loc[pairwise["hierarchically_supported"]].to_csv(
        paths["supported_pairwise"], index=False, encoding="utf-8-sig"
    )
    diagnostics.to_csv(paths["diagnostics"], index=False, encoding="utf-8-sig")
    save_q_plot(omnibus, paths["q_plot"], f"{title}: omnibus group effect", alpha, dpi)
    save_effect_plot(
        pairwise,
        paths["effect_plot"],
        f"{title}: all pairwise effect estimates (descriptive)",
        dpi,
    )
    save_effect_plot(
        pairwise,
        paths["protected_posthoc_plot"],
        f"{title}: protected post-hoc effects (Holm significant)",
        dpi,
        significant_only=True,
    )
    return {key: str(value) for key, value in paths.items()}


def main() -> None:
    args = parse_args()
    config, config_base_dir = load_config(args.config)
    require_qc_passed(args.config)
    figure_dpi = get_figure_dpi(config)
    _, output_root = get_project_paths(config, config_base_dir)
    require_gradient_qc_passed(config, output_root)
    require_summary_selection_matches(config, output_root)

    reference_name = str(config["reference"].get("name", "reference"))
    components = resolve_analysis_components(config, output_root)
    space_label = "+".join(f"G{component}" for component in components)
    node_config = config["node_statistics"]
    mode = str(node_config.get("analysis_mode", "both"))
    if mode not in VALID_MODES:
        raise ValueError(f"未知节点分析模式：{mode}")
    if str(node_config.get("gradient_score_fdr_scope", "per_component")) != "per_component":
        raise ValueError("区域梯度值目前要求在每个预设梯度内分别进行BH-FDR")
    if str(node_config.get("posthoc_gate", "omnibus_fdr")) != "omnibus_fdr":
        raise ValueError("ROI事后比较必须由总体BH-FDR阳性结果门控")
    if str(node_config.get("posthoc_correction", "holm")) != "holm":
        raise ValueError("ROI保护性事后比较目前固定使用ROI内Holm校正")

    statistics_config = config["statistics"]
    permutation_config = statistics_config.get("permutation", {})
    metadata_config = config["metadata"]
    subject_column = str(metadata_config["subject_column"])
    group_column = str(metadata_config["group_column"])
    continuous_covariates = [str(x) for x in statistics_config.get("continuous_covariates", [])]
    categorical_covariates = [str(x) for x in statistics_config.get("categorical_covariates", [])]
    categorical_references = dict(statistics_config.get("categorical_reference_levels", {}))
    reference_group = str(statistics_config["reference_group"])
    alpha = float(statistics_config.get("alpha", 0.05))
    block_columns = [str(x) for x in permutation_config.get("exchangeability_blocks", [])]

    individual_dir = (
        output_root
        / str(config["individual_gradients"].get("output_subdir", "04_individual_gradients"))
        / reference_name
    )
    summary_dir = (
        output_root
        / str(config["summary"].get("output_subdir", "05_gradient_summary"))
        / reference_name
    )
    subject_file = individual_dir / "subject_order.csv"
    if not subject_file.exists():
        raise FileNotFoundError("找不到第4步被试顺序文件")
    subjects = pd.read_csv(subject_file)

    data_families: list[tuple[str, int | None, np.ndarray]] = []
    if mode in {"regional_gradient_scores", "both"}:
        gradient_file = individual_dir / "individual_aligned_gradients.npy"
        if not gradient_file.exists():
            raise FileNotFoundError("找不到第4步个体对齐梯度")
        aligned = np.load(gradient_file)
        if aligned.ndim != 3 or aligned.shape[2] < max(components):
            raise ValueError("个体对齐梯度维度无效")
        for component in components:
            data_families.append(("regional_gradient_scores", component, aligned[:, :, component - 1]))
    if mode in {"nodal_eccentricity", "both"}:
        eccentricity_file = summary_dir / "individual_nodal_eccentricity.npy"
        if not eccentricity_file.exists():
            raise FileNotFoundError("找不到第5步节点偏心度")
        eccentricity = np.load(eccentricity_file)
        if eccentricity.ndim != 2:
            raise ValueError("节点偏心度必须是被试×节点二维数组")
        data_families.append(("nodal_eccentricity", None, eccentricity))

    n_subjects, n_nodes = data_families[0][2].shape
    expected_nodes = int(config.get("atlas", {}).get("expected_nodes", n_nodes))
    if n_nodes != expected_nodes:
        raise ValueError(f"图谱预期{expected_nodes}个节点，结局矩阵实际为{n_nodes}")
    if len(subjects) != n_subjects:
        raise ValueError("结局矩阵被试数与被试顺序表不一致")
    for family_name, _, values in data_families:
        if values.shape != (n_subjects, n_nodes) or not np.isfinite(values).all():
            raise ValueError(f"{family_name}的维度或有限数值检查未通过")

    required_columns = list(dict.fromkeys(
        [subject_column, group_column] + continuous_covariates + categorical_covariates + block_columns
    ))
    require_complete_data(subjects, required_columns)
    design = build_design_matrix(
        data=subjects,
        group_column=group_column,
        reference_group=reference_group,
        continuous_covariates=continuous_covariates,
        categorical_covariates=categorical_covariates,
        categorical_reference_levels=categorical_references,
    )
    contrast_names, contrast_matrix, contrast_pairs = build_pairwise_contrasts(
        parameter_names=design.full.columns.tolist(),
        group_order=design.group_order,
        reference_group=design.reference_group,
        group_dummy_columns=design.group_dummy_columns,
    )
    labels = load_labels(config, config_base_dir, n_nodes)
    output_dir = output_root / str(node_config.get("output_subdir", "07_node_statistics")) / reference_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print("节点分析模式：", mode)
    print("图谱与节点数：", config.get("atlas", {}).get("name", "atlas"), n_nodes)
    print("主分析：各结局的OLS GLM + HC3稳健协方差")
    print("区域梯度值：", components, "分别形成多重校正家族")

    regional_results = []
    eccentricity_result = None
    output_paths = {}
    for family_name, component, values in data_families:
        label = (
            f"G{component}区域梯度值"
            if component is not None
            else f"{space_label}节点偏心度"
        )
        print(f"\n开始计算：{label}")
        fitted = fit_node_family(
            values, family_name, component, design, contrast_names, contrast_matrix,
            contrast_pairs, labels, alpha, space_label
        )
        if family_name == "regional_gradient_scores":
            regional_results.append(fitted)
        else:
            eccentricity_result = fitted

    if regional_results:
        regional_omnibus = pd.concat([x[0] for x in regional_results], ignore_index=True)
        regional_pairwise = pd.concat([x[1] for x in regional_results], ignore_index=True)
        regional_diagnostics = pd.concat([x[2] for x in regional_results], ignore_index=True)
        output_paths["regional_gradient_scores"] = save_result_family(
            output_dir, "regional_gradient_score", regional_omnibus, regional_pairwise,
            regional_diagnostics, alpha, figure_dpi, "Regional gradient scores"
        )
    if eccentricity_result is not None:
        eccentricity_omnibus, eccentricity_pairwise, eccentricity_diagnostics = eccentricity_result
        output_paths["nodal_eccentricity"] = save_result_family(
            output_dir, "nodewise", eccentricity_omnibus, eccentricity_pairwise,
            eccentricity_diagnostics, alpha, figure_dpi, "Nodal eccentricity"
        )

    run_permutation = bool(permutation_config.get("run_sensitivity", False))
    permutation_manifest = {"run": run_permutation}
    if run_permutation:
        n_permutations = int(
            args.permutations if args.permutations is not None
            else permutation_config.get("n_permutations", 10000)
        )
        random_state = int(
            args.seed if args.seed is not None else permutation_config.get("random_state", 0)
        )
        progress_every = int(permutation_config.get("progress_every", 500))
        block_labels = make_exchangeability_labels(subjects, block_columns)
        sensitivity_dir = output_dir / "permutation_sensitivity"
        sensitivity_dir.mkdir(parents=True, exist_ok=True)
        regional_perm_omnibus, regional_perm_pairwise = [], []
        for family_offset, (family_name, component, values) in enumerate(data_families):
            perm_omnibus, perm_pairwise = permutation_family(
                values, family_name, component, design, contrast_names, contrast_matrix,
                contrast_pairs, block_labels, n_permutations, random_state + family_offset,
                progress_every, alpha, labels, space_label
            )
            if family_name == "regional_gradient_scores":
                regional_perm_omnibus.append(perm_omnibus)
                regional_perm_pairwise.append(perm_pairwise)
            else:
                perm_omnibus.to_csv(
                    sensitivity_dir / "nodewise_permutation_omnibus.csv", index=False, encoding="utf-8-sig"
                )
                perm_pairwise.to_csv(
                    sensitivity_dir / "nodewise_permutation_pairwise.csv", index=False, encoding="utf-8-sig"
                )
        if regional_perm_omnibus:
            pd.concat(regional_perm_omnibus, ignore_index=True).to_csv(
                sensitivity_dir / "regional_gradient_score_permutation_omnibus.csv",
                index=False, encoding="utf-8-sig"
            )
            pd.concat(regional_perm_pairwise, ignore_index=True).to_csv(
                sensitivity_dir / "regional_gradient_score_permutation_pairwise.csv",
                index=False, encoding="utf-8-sig"
            )
        permutation_manifest = {
            "run": True,
            "role": "prespecified sensitivity analysis; HC3 GLM with BH-FDR is primary",
            "method": "Freedman-Lane residual permutation GLM",
            "omnibus_correction": f"maxF across {n_nodes} nodes within each outcome family",
            "pairwise_correction": f"max absolute t across {n_nodes} nodes and all planned contrasts within each outcome family",
            "n_permutations": n_permutations,
            "minimum_attainable_p": 1.0 / (n_permutations + 1.0),
            "base_random_state": random_state,
            "exchangeability_blocks": block_columns,
        }

    settings = {
        "analysis_mode": mode,
        "primary_when_both": "regional_gradient_scores",
        "secondary_when_both": "nodal_eccentricity",
        "regional_gradient_score_definition": (
            "Each region's aligned coordinate along each prespecified gradient axis; "
            "retains axis direction and is the classic regional gradient analysis."
        ),
        "nodal_eccentricity_definition": (
            "Euclidean distance of each node from the subject-specific centroid in "
            f"the selected {space_label} space; direction-free supplementary outcome."
        ),
        "primary_method": "outcome-wise OLS GLM with HC3 robust covariance",
        "gradient_score_fdr_scope": "per_component",
        "omnibus_multiple_comparison": f"BH-FDR across {n_nodes} nodes within each outcome family",
        "pairwise_multiple_comparison": (
            "Protected post-hoc testing: only omnibus BH-FDR-positive nodes enter "
            "inference; Holm FWER correction across all planned group contrasts "
            "within each selected node"
        ),
        "pairwise_nonselected_nodes": (
            "Raw HC3 effect estimates are retained for transparent descriptive maps, "
            "but p_Holm is missing and reject_Holm is false"
        ),
        "alpha": alpha,
        "n_subjects": n_subjects,
        "n_nodes": n_nodes,
        "atlas": str(config.get("atlas", {}).get("name", "atlas")),
        "components": components,
        "gradient_space_label": space_label,
        "contrasts": contrast_names,
        "design_encoding": design.encoding,
        "permutation_sensitivity": permutation_manifest,
        "outputs": output_paths,
        "software_versions": get_software_versions(),
    }
    (output_dir / "node_statistics_settings.json").write_text(
        json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n========== FDR显著节点数 ==========")
    if regional_results:
        print(regional_omnibus.groupby("gradient", observed=True)["reject_FDR"].sum())
    if eccentricity_result is not None:
        print("节点偏心度：", int(eccentricity_omnibus["reject_FDR"].sum()))
    print("\n========== 保护性事后Holm显著比较数 ==========")
    if regional_results:
        print(regional_pairwise.groupby("gradient", observed=True)["reject_Holm"].sum())
    if eccentricity_result is not None:
        print("节点偏心度：", int(eccentricity_pairwise["reject_Holm"].sum()))
    print("\n结果保存目录：")
    print(output_dir)
    print("\n第7步完成：区域梯度值/节点偏心度统计已按所选模式完成。")


if __name__ == "__main__":
    main()
