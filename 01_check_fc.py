from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fcg_atlas import (
    load_atlas_coordinates,
    load_atlas_labels,
    validate_atlas_provenance,
)
from fcg_gradient_selection import configured_analysis_components
from fcg_io import (
    align_metadata,
    build_input_signature,
    get_figure_dpi,
    get_project_paths,
    get_software_versions,
    load_config,
    load_matrix_collection,
    load_metadata,
    resolve_path,
    write_qc_report,
)
from fcg_permutation import build_design_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FCG全流程输入、参数和统计设计质量控制"
    )
    parser.add_argument(
        "--config",
        default="fcg_config.toml",
        help="TOML配置文件路径",
    )
    return parser.parse_args()


def requested_matrix_sets(config: dict) -> list[str]:
    """Infer every matrix collection used by the configured workflow."""

    quality_config = config.get("quality_control", {})
    configured = quality_config.get("matrix_sets")
    if configured:
        matrix_sets = [str(value) for value in configured]
    else:
        matrix_sets = [
            str(quality_config.get("matrix_set", "r")),
            str(config.get("reference", {}).get("matrix_set", "r")),
            str(config.get("individual_gradients", {}).get("matrix_set", "r")),
        ]
    return list(dict.fromkeys(matrix_sets))


def matrix_qc_summary(
    matrix_set: str,
    matrices: np.ndarray,
    matrix_scale: str,
    symmetry_tolerance: float,
    sparsity: float,
    negative_policy: str,
) -> tuple[dict, list[str]]:
    n_subjects, n_nodes, n_columns = matrices.shape
    if n_nodes != n_columns:
        raise ValueError(f"矩阵集合{matrix_set}不是方阵")

    all_finite = bool(np.isfinite(matrices).all())
    symmetry_error = float(
        np.max(np.abs(matrices - matrices.transpose(0, 2, 1)))
    )
    diagonal = np.diagonal(matrices, axis1=1, axis2=2)
    off_diagonal_mask = ~np.eye(n_nodes, dtype=bool)
    off_diagonal_values = matrices[:, off_diagonal_mask]

    if not all_finite:
        raise ValueError(f"矩阵集合{matrix_set}存在NaN或无穷值")
    if symmetry_error > symmetry_tolerance:
        raise ValueError(
            f"矩阵集合{matrix_set}不对称：误差={symmetry_error}，"
            f"容许值={symmetry_tolerance}"
        )
    if matrix_scale == "correlation":
        if float(matrices.min()) < -1.000001:
            raise ValueError(f"矩阵集合{matrix_set}存在小于-1的相关系数")
        if float(matrices.max()) > 1.000001:
            raise ValueError(f"矩阵集合{matrix_set}存在大于1的相关系数")
        correlation_matrices = matrices.copy()
    elif matrix_scale == "fisher_z":
        correlation_matrices = np.tanh(matrices)
    else:
        raise ValueError(
            f"矩阵集合{matrix_set}的value_scale必须是correlation或fisher_z"
        )

    for subject_matrix in correlation_matrices:
        np.fill_diagonal(subject_matrix, 0)

    retained_connections = int(n_nodes * (1.0 - sparsity))
    if retained_connections < 1:
        raise ValueError(
            f"当前节点数和稀疏度导致每行保留0条连接："
            f"n_nodes={n_nodes}, sparsity={sparsity}"
        )

    warnings: list[str] = []
    positive_counts = np.sum(correlation_matrices > 0, axis=2)
    zero_profile_rows = int(np.sum(positive_counts == 0))
    insufficient_rows = int(np.sum(positive_counts < retained_connections))
    if negative_policy == "zero" and zero_profile_rows:
        raise ValueError(
            f"矩阵集合{matrix_set}在负连接置零后存在"
            f"{zero_profile_rows}个全零连接轮廓"
        )
    if negative_policy == "zero" and insufficient_rows:
        warnings.append(
            f"矩阵集合{matrix_set}有{insufficient_rows}个被试-节点行的正连接数"
            f"少于目标保留数{retained_connections}；这些行的实际非零密度较低。"
        )

    summary = {
        "matrix_set": matrix_set,
        "value_scale": matrix_scale,
        "n_subjects": int(n_subjects),
        "n_nodes": int(n_nodes),
        "all_finite": all_finite,
        "maximum_symmetry_error": symmetry_error,
        "diagonal_minimum": float(diagonal.min()),
        "diagonal_maximum": float(diagonal.max()),
        "matrix_minimum": float(matrices.min()),
        "matrix_maximum": float(matrices.max()),
        "negative_off_diagonal_fraction": float(
            np.mean(off_diagonal_values < 0)
        ),
        "target_retained_connections_per_row": int(retained_connections),
        "effective_retained_fraction_of_off_diagonal": float(
            retained_connections / (n_nodes - 1)
        ),
        "minimum_positive_connections_per_row": int(positive_counts.min()),
        "rows_below_target_positive_support": insufficient_rows,
        "zero_profile_rows_after_negative_removal": zero_profile_rows,
        "positive_support_check_applies": negative_policy == "zero",
    }
    return summary, warnings


def run_qc(config_file: str | Path) -> dict:
    config, config_base_dir = load_config(config_file)
    quality_config = config.get("quality_control", {})
    metadata_config = config["metadata"]
    gradient_config = config["gradient"]
    statistics_config = config["statistics"]
    symmetry_tolerance = float(
        quality_config.get("symmetry_tolerance", 1e-10)
    )
    sparsity = float(gradient_config.get("sparsity", 0.90))
    negative_policy = str(gradient_config.get("negative_policy", "keep"))
    if not 0 <= sparsity < 1:
        raise ValueError("gradient.sparsity必须满足0 <= sparsity < 1")
    if negative_policy not in {"zero", "keep"}:
        raise ValueError("gradient.negative_policy只能是zero或keep")
    sensitivity_sparsities = [
        float(value)
        for value in gradient_config.get(
            "sensitivity_sparsities", [0.9, 0.8, 0.7]
        )
    ]
    if not sensitivity_sparsities or any(
        not 0 <= value < 1 for value in sensitivity_sparsities
    ):
        raise ValueError(
            "gradient.sensitivity_sparsities必须是0到1之间的非空列表"
        )
    approach = str(gradient_config.get("approach", "dm"))
    kernel = str(gradient_config.get("kernel", "normalized_angle"))
    if approach not in {"dm", "le", "pca"}:
        raise ValueError("gradient.approach只能是dm、le或pca")
    if kernel not in {
        "normalized_angle", "cosine", "pearson", "spearman", "gaussian"
    }:
        raise ValueError("gradient.kernel不是受支持的相似性核")
    alpha = float(gradient_config.get("alpha", 0.5))
    diffusion_time = int(gradient_config.get("diffusion_time", 0))
    if approach == "dm" and not 0 <= alpha <= 1:
        raise ValueError("diffusion map的alpha必须位于0到1之间")
    if approach == "dm" and diffusion_time < 0:
        raise ValueError("diffusion_time不能为负数")
    figure_dpi = get_figure_dpi(config)

    data_dir, output_dir = get_project_paths(config, config_base_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata(config, config_base_dir)
    subject_column = str(metadata_config["subject_column"])
    group_column = str(metadata_config.get("group_column", "")).strip()
    if not group_column or group_column not in metadata.columns:
        raise ValueError("被试表必须包含有效的group_column")
    if metadata[group_column].isna().any():
        raise ValueError("分组列存在缺失值")
    metadata[group_column] = metadata[group_column].astype(str).str.strip()
    if (metadata[group_column] == "").any():
        raise ValueError("分组列存在空字符串")

    group_order = [str(value) for value in pd.unique(metadata[group_column])]
    group_counts = {
        str(group): int(count)
        for group, count in metadata[group_column].value_counts(sort=False).items()
    }
    minimum_groups = int(quality_config.get("minimum_groups", 2))
    if len(group_order) < minimum_groups:
        raise ValueError(
            f"检测到{len(group_order)}组，但完整统计流程至少需要{minimum_groups}组"
        )
    minimum_subjects_per_group = int(
        quality_config.get("minimum_subjects_per_group", 2)
    )
    undersized_groups = {
        group: count
        for group, count in group_counts.items()
        if count < minimum_subjects_per_group
    }
    if undersized_groups:
        raise ValueError(
            f"以下组的样本量低于最小要求{minimum_subjects_per_group}："
            f"{undersized_groups}"
        )

    matrix_sets = requested_matrix_sets(config)
    unknown_matrix_sets = [
        name for name in matrix_sets if name not in config.get("matrices", {})
    ]
    if unknown_matrix_sets:
        raise ValueError(f"配置中不存在矩阵集合：{unknown_matrix_sets}")
    matrix_summaries: list[dict] = []
    warnings: list[str] = []
    input_files: list[Path] = []
    baseline_subject_ids: list[str] | None = None
    aligned_metadata: pd.DataFrame | None = None
    n_nodes: int | None = None

    metadata_file = resolve_path(data_dir, metadata_config["file"])
    input_files.append(metadata_file)
    pipeline_root = Path(__file__).resolve().parent
    input_files.extend(
        pipeline_root / filename
        for filename in [
            "01_check_fc.py",
            "02_build_reference.py",
            "03_compute_reference_gradient.py",
            "04_compute_individual_gradients.py",
            "05_summarize_gradients.py",
            "06_global_statistics.py",
            "07_node_statistics.py",
            "08_annotate_and_visualize_gradients.py",
            "fcg_chinese_report.py",
            "fcg_atlas.py",
            "fcg_axis.py",
            "fcg_io.py",
            "fcg_gradient_selection.py",
            "fcg_permutation.py",
            "fcg_statistics.py",
        ]
    )

    for matrix_set in matrix_sets:
        subject_ids, matrices, matrix_files = load_matrix_collection(
            config, config_base_dir, matrix_set
        )
        current_metadata, missing_metadata, missing_matrix = align_metadata(
            metadata,
            subject_ids,
            subject_column,
            require_exact_match=bool(
                quality_config.get("require_exact_subject_match", True)
            ),
        )
        if missing_metadata or missing_matrix:
            raise ValueError(
                f"矩阵集合{matrix_set}与被试表未能精确匹配："
                f"missing_metadata={missing_metadata}, missing_matrix={missing_matrix}"
            )
        if baseline_subject_ids is None:
            baseline_subject_ids = subject_ids
            aligned_metadata = current_metadata
        elif subject_ids != baseline_subject_ids:
            raise ValueError(
                f"矩阵集合{matrix_set}的被试编号或顺序与其他集合不一致"
            )
        if n_nodes is None:
            n_nodes = int(matrices.shape[1])
        elif int(matrices.shape[1]) != n_nodes:
            raise ValueError("不同矩阵集合的节点数量不一致")

        summary, collection_warnings = matrix_qc_summary(
            matrix_set,
            matrices,
            str(config["matrices"][matrix_set].get("value_scale", "unknown")),
            symmetry_tolerance,
            sparsity,
            negative_policy,
        )
        matrix_summaries.append(summary)
        warnings.extend(collection_warnings)
        input_files.extend(matrix_files)

    assert baseline_subject_ids is not None
    assert aligned_metadata is not None
    assert n_nodes is not None

    atlas_config = config.get("atlas", {})
    atlas_preset = str(atlas_config.get("preset", "custom")).strip().lower()
    atlas_name = str(atlas_config.get("name", "atlas")).strip() or "atlas"
    expected_nodes = int(atlas_config.get("expected_nodes", n_nodes))
    if expected_nodes < 2:
        raise ValueError("atlas.expected_nodes必须至少为2")
    preset_node_counts = {
        "aal90": 90,
        "schaefer200_17networks": 200,
        "schaefer400_17networks": 400,
    }
    if atlas_preset not in {*preset_node_counts, "custom"}:
        raise ValueError(f"未知图谱预设：{atlas_preset}")
    if (
        atlas_preset in preset_node_counts
        and expected_nodes != preset_node_counts[atlas_preset]
    ):
        raise ValueError(
            f"图谱预设{atlas_preset}要求expected_nodes="
            f"{preset_node_counts[atlas_preset]}"
        )
    if n_nodes != expected_nodes:
        raise ValueError(
            f"当前图谱{atlas_name}要求{expected_nodes}×{expected_nodes}矩阵；"
            f"实际节点数为{n_nodes}"
        )

    n_components = int(gradient_config.get("n_components", 10))
    if n_components < 4 or n_components >= n_nodes:
        raise ValueError(
            "gradient.n_components必须至少为4（用于G3/G4边界质控）且小于节点数量"
        )
    summary_config = config.get("summary", {})
    selection_mode = str(
        summary_config.get("selection_mode", "fixed_qc")
    ).lower()
    if selection_mode == "auto":
        selection_mode = "fixed_qc"
    if selection_mode != "fixed_qc":
        raise ValueError(
            "当前复核流程要求summary.selection_mode='fixed_qc'"
        )
    summary_components = [
        int(value)
        for value in summary_config.get("components", [1, 2, 3])
    ]
    if summary_components != [1, 2, 3]:
        raise ValueError(
            "当前复核流程要求summary.components=[1, 2, 3]"
        )
    analysis_components = configured_analysis_components(
        config,
        summary_components,
    )

    reference_config = config.get("reference", {})
    reference_matrix_set = str(reference_config.get("matrix_set", "r"))
    averaging = str(reference_config.get("averaging", "fisher_z"))
    if averaging not in {"fisher_z", "arithmetic_r"}:
        raise ValueError("reference.averaging只能是fisher_z或arithmetic_r")
    reference_scale = str(
        config["matrices"][reference_matrix_set].get("value_scale", "unknown")
    )
    if averaging == "arithmetic_r" and reference_scale != "correlation":
        raise ValueError("直接平均r只能用于value_scale=correlation的矩阵集合")
    selection = str(reference_config.get("selection", "all"))
    selected_groups = [str(value) for value in reference_config.get("groups", [])]
    if selection not in {"all", "groups"}:
        raise ValueError("reference.selection只能是all或groups")
    if selection == "groups":
        if not selected_groups:
            raise ValueError("指定参考组时，reference.groups不能为空")
        unknown_groups = sorted(set(selected_groups) - set(group_order))
        if unknown_groups:
            raise ValueError(f"指定的参考组不存在：{unknown_groups}")
    reference_name = str(reference_config.get("name", "reference"))
    if not reference_name or "/" in reference_name or "\\" in reference_name:
        raise ValueError("reference.name必须是非空名称且不能包含路径分隔符")

    component_metrics = [
        str(value) for value in statistics_config.get("component_metrics", ["range"])
    ]
    component_metrics = [
        "sd" if value == "std" else value
        for value in component_metrics
    ]
    allowed_metrics = {"range", "robust_range", "sd"}
    invalid_metrics = sorted(set(component_metrics) - allowed_metrics)
    if not component_metrics or invalid_metrics or "range" not in component_metrics:
        raise ValueError(
            f"component_metrics必须包含主要指标range，且只能从"
            f"{sorted(allowed_metrics)}中选择；"
            f"无效值={invalid_metrics}"
        )
    include_global_dispersion = bool(
        statistics_config.get("include_global_dispersion", True)
    )
    if include_global_dispersion and len(analysis_components) == 1:
        warnings.append(
            "仅选择一个梯度时，全局离散度退化为一维离散程度；"
            "通常建议至少选择两个梯度后再勾选全局离散度。"
        )
    global_correction_method = str(
        statistics_config.get("global_correction_method", "fdr_bh")
    ).strip().lower()
    allowed_global_corrections = {"fdr_bh", "holm", "bonferroni"}
    if global_correction_method not in allowed_global_corrections:
        raise ValueError(
            "statistics.global_correction_method只能是"
            f"{sorted(allowed_global_corrections)}，"
            f"当前值={global_correction_method!r}"
        )
    node_config = config.get("node_statistics", {})
    node_analysis_mode = str(
        node_config.get("analysis_mode", "both")
    ).strip().lower()
    if node_analysis_mode not in {
        "regional_gradient_scores",
        "nodal_eccentricity",
        "both",
    }:
        raise ValueError(
            "node_statistics.analysis_mode只能是regional_gradient_scores、"
            "nodal_eccentricity或both"
        )
    gradient_score_fdr_scope = str(
        node_config.get("gradient_score_fdr_scope", "per_component")
    ).strip().lower()
    if gradient_score_fdr_scope != "per_component":
        raise ValueError(
            "当前经典区域梯度值流程要求gradient_score_fdr_scope='per_component'"
        )

    continuous_covariates = [
        str(value) for value in statistics_config.get("continuous_covariates", [])
    ]
    categorical_covariates = [
        str(value) for value in statistics_config.get("categorical_covariates", [])
    ]
    required_columns = [
        group_column, *continuous_covariates, *categorical_covariates
    ]
    block_columns = [
        str(value)
        for value in statistics_config.get("permutation", {}).get(
            "exchangeability_blocks", []
        )
    ]
    required_columns.extend(block_columns)
    missing_columns = [
        column for column in required_columns if column not in aligned_metadata.columns
    ]
    if missing_columns:
        raise ValueError(f"被试表缺少统计列：{missing_columns}")
    if aligned_metadata[required_columns].isna().any().any():
        missing = aligned_metadata[required_columns].columns[
            aligned_metadata[required_columns].isna().any()
        ].tolist()
        raise ValueError(f"统计变量存在缺失值：{missing}")

    reference_group = str(statistics_config.get("reference_group", group_order[0]))
    categorical_references = {
        str(key): str(value)
        for key, value in statistics_config.get(
            "categorical_reference_levels", {}
        ).items()
    }
    missing_reference_levels = [
        covariate
        for covariate in categorical_covariates
        if covariate not in categorical_references
    ]
    if missing_reference_levels:
        raise ValueError(
            "以下分类协变量未明确指定参照水平："
            f"{missing_reference_levels}"
        )

    if bool(
        statistics_config.get("permutation", {}).get(
            "run_sensitivity", False
        )
    ):
        for block_column in block_columns:
            table = pd.crosstab(
                aligned_metadata[block_column].astype(str),
                aligned_metadata[group_column].astype(str),
            )
            groups_per_block = (table > 0).sum(axis=1)
            if bool((groups_per_block <= 1).all()):
                raise ValueError(
                    f"交换分层列{block_column}与组别完全混杂："
                    "每个交换层内都只有一个组，无法进行有效组别置换敏感性分析"
                )
    design = build_design_matrix(
        aligned_metadata,
        group_column,
        reference_group,
        continuous_covariates,
        categorical_covariates,
        categorical_references,
    )
    residual_df = int(len(aligned_metadata) - design.full.shape[1])

    n_permutations = int(
        statistics_config.get("permutation", {}).get("n_permutations", 10000)
    )
    run_permutation_sensitivity = bool(
        statistics_config.get("permutation", {}).get(
            "run_sensitivity", False
        )
    )
    if run_permutation_sensitivity and n_permutations < 1:
        raise ValueError("置换次数必须至少为1")

    atlas_summary: dict = {
        "configured": False,
        "preset": atlas_preset,
        "name": atlas_name,
        "expected_nodes": expected_nodes,
    }
    labels: pd.DataFrame | None = None
    labels_file: Path | None = None
    labels_value = str(atlas_config.get("labels_file", "")).strip()
    if labels_value:
        labels_file = resolve_path(config_base_dir, labels_value)
        if not labels_file.exists():
            raise FileNotFoundError(f"图谱标签文件不存在：{labels_file}")
        labels = load_atlas_labels(labels_file)
        label_count = len(labels)
        if label_count != n_nodes:
            raise ValueError(
                f"图谱标签数({label_count})与矩阵节点数({n_nodes})不一致"
            )
        input_files.append(labels_file)
        atlas_summary = {
            "configured": True,
            "preset": atlas_preset,
            "name": atlas_name,
            "expected_nodes": expected_nodes,
            "labels_file": str(labels_file),
            "n_labels": int(label_count),
        }

    coordinates_file: Path | None = None
    coordinates_value = str(atlas_config.get("coordinates_file", "")).strip()
    if coordinates_value:
        coordinates_file = resolve_path(config_base_dir, coordinates_value)
        if not coordinates_file.exists():
            raise FileNotFoundError(f"图谱坐标文件不存在：{coordinates_file}")
        coordinate_format = str(
            atlas_config.get("coordinates_format", "brainnet_node")
        )
        coordinate_count = len(
            load_atlas_coordinates(coordinates_file, coordinate_format)
        )
        if coordinate_count != n_nodes:
            raise ValueError(
                f"图谱坐标数({coordinate_count})与矩阵节点数({n_nodes})不一致"
            )
        input_files.append(coordinates_file)
        atlas_summary["coordinates_file"] = str(coordinates_file)
        atlas_summary["n_coordinates"] = coordinate_count

    surface_value = str(atlas_config.get("brainnet_surface_file", "")).strip()
    if surface_value:
        surface_file = resolve_path(config_base_dir, surface_value)
        if not surface_file.exists():
            raise FileNotFoundError(f"BrainNet表面文件不存在：{surface_file}")
        input_files.append(surface_file)
        atlas_summary["brainnet_surface_file"] = str(surface_file)

    atlas_image_file: Path | None = None
    atlas_image_value = str(atlas_config.get("atlas_image_file", "")).strip()
    if atlas_image_value:
        atlas_image_file = resolve_path(config_base_dir, atlas_image_value)
        if not atlas_image_file.exists():
            raise FileNotFoundError(f"图谱影像文件不存在：{atlas_image_file}")
        input_files.append(atlas_image_file)
        atlas_summary["atlas_image_file"] = str(atlas_image_file)

    if atlas_preset != "custom" and (labels_file is None or coordinates_file is None):
        raise ValueError("内置图谱预设必须同时配置标签文件和坐标文件")

    if labels is not None and labels_file is not None and coordinates_file is not None:
        matrix_atlas_value = str(
            atlas_config.get("matrix_atlas_image_file", "")
        ).strip()
        matrix_atlas_file = (
            resolve_path(config_base_dir, matrix_atlas_value)
            if matrix_atlas_value
            else None
        )
        matrix_order_value = str(
            atlas_config.get("matrix_node_order_file", "")
        ).strip()
        matrix_order_file = (
            resolve_path(config_base_dir, matrix_order_value)
            if matrix_order_value
            else None
        )
        manifest_value = str(atlas_config.get("manifest_file", "")).strip()
        manifest_file = (
            resolve_path(config_base_dir, manifest_value)
            if manifest_value
            else None
        )
        provenance = validate_atlas_provenance(
            preset=atlas_preset,
            expected_nodes=expected_nodes,
            labels=labels,
            labels_file=labels_file,
            coordinates_file=coordinates_file,
            atlas_image_file=atlas_image_file,
            matrix_atlas_image_file=matrix_atlas_file,
            matrix_node_order_file=matrix_order_file,
            manifest_file=manifest_file,
            require_matrix_node_order=bool(
                atlas_config.get("require_matrix_node_order", True)
            ),
        )
        atlas_summary["provenance_validation"] = provenance
        for path in (matrix_atlas_file, matrix_order_file, manifest_file):
            if path is not None:
                input_files.append(path)

    input_signature = build_input_signature(config_file, input_files)
    report = {
        "status": "passed",
        "message": "全部强制性质控通过，可以进入后续分析。",
        "warnings": warnings,
        "errors": [],
        "matrix_sets": matrix_summaries,
        "subjects": {
            "n_subjects": int(len(baseline_subject_ids)),
            "subject_column": subject_column,
        },
        "groups": {
            "group_column": group_column,
            "n_groups": int(len(group_order)),
            "group_order": group_order,
            "group_counts": group_counts,
            "n_pairwise_contrasts": int(len(group_order) * (len(group_order) - 1) / 2),
        },
        "statistical_design": {
            "reference_group": reference_group,
            "continuous_covariates": continuous_covariates,
            "categorical_covariates": categorical_covariates,
            "n_parameters": int(design.full.shape[1]),
            "residual_degrees_of_freedom": residual_df,
            "global_correction_method": global_correction_method,
            "analysis_components": analysis_components,
            "include_global_dispersion": include_global_dispersion,
            "run_permutation_sensitivity": run_permutation_sensitivity,
            "n_permutations": n_permutations,
            "node_analysis_mode": node_analysis_mode,
            "gradient_score_fdr_scope": gradient_score_fdr_scope,
        },
        "gradient": {
            "n_components": n_components,
            "qc_components": summary_components,
            "analysed_components": analysis_components,
            "selection_mode": selection_mode,
            "selection_status": "G1-G3_locked_pending_step_03_qc",
            "sparsity": sparsity,
            "nominal_retained_fraction": 1.0 - sparsity,
            "effective_retained_values_per_row": int(
                n_nodes * (1.0 - sparsity)
            ),
            "sensitivity_sparsities": sensitivity_sparsities,
            "negative_policy": negative_policy,
        },
        "figures": {"dpi": figure_dpi},
        "reporting": {
            "create_chinese_paper_package": bool(
                config.get("reporting", {}).get(
                    "create_chinese_paper_package", True
                )
            ),
            "language": str(
                config.get("reporting", {}).get("language", "en")
            ),
            "filename_language": str(
                config.get("reporting", {}).get("filename_language", "zh_CN")
            ),
            "create_chinese_thesis_figure_package": bool(
                config.get("reporting", {}).get(
                    "create_chinese_thesis_figure_package", False
                )
            ),
        },
        "atlas": atlas_summary,
        "input_signature": input_signature,
        "software_versions": get_software_versions(),
    }
    report_path = write_qc_report(config, config_base_dir, report)

    print("========== FCG自动质量控制 ==========")
    print("矩阵集合：", matrix_sets)
    print("被试数量：", len(baseline_subject_ids))
    print("节点数量：", n_nodes)
    print("检测到组数：", len(group_order))
    print("分组顺序：", group_order)
    print("各组数量：", group_counts)
    print("将自动生成两两比较数量：", report["groups"]["n_pairwise_contrasts"])
    print("设计矩阵参数数量：", design.full.shape[1])
    print("残差自由度：", residual_df)
    for summary in matrix_summaries:
        print(
            f"\n[{summary['matrix_set']}] shape=({summary['n_subjects']}, "
            f"{summary['n_nodes']}, {summary['n_nodes']})"
        )
        print("  最大对称性误差：", summary["maximum_symmetry_error"])
        print("  非对角负值比例：", summary["negative_off_diagonal_fraction"])
        print("  每行目标保留连接：", summary["target_retained_connections_per_row"])
        if summary["positive_support_check_applies"]:
            print("  负连接预置零后的正连接支持不足行数：", summary["rows_below_target_positive_support"])
        else:
            print("  affinity连通性：将在第3步按BrainSpace实际构图检查")
    if warnings:
        print("\n========== 质控警告（不阻止运行） ==========")
        for warning in warnings:
            print("-", warning)
    print("\n质控报告：", report_path)
    print("\n第1步通过：质控门禁已开启，可以进入后续分析。")
    return report


def main() -> None:
    args = parse_args()
    try:
        run_qc(args.config)
    except Exception as error:
        try:
            config, config_base_dir = load_config(args.config)
            write_qc_report(
                config,
                config_base_dir,
                {
                    "status": "failed",
                    "message": "强制性质控未通过，后续步骤已被阻止。",
                    "warnings": [],
                    "errors": [str(error)],
                    "software_versions": get_software_versions(),
                },
            )
        except Exception:
            pass
        print("\n第1步未通过：", error)
        raise


if __name__ == "__main__":
    main()
