from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
    save_figure_pdf_tiff,
)
from fcg_permutation import (
    build_design_matrix,
    build_pairwise_contrasts,
    freedman_lane_glm,
    make_exchangeability_labels,
)
from fcg_statistics import (
    apply_multiplicity,
    fit_hc3_family,
    require_complete_data,
)


GLOBAL_CORRECTION_METHODS = {
    "fdr_bh": {
        "statsmodels_method": "fdr_bh",
        "label": "BH-FDR",
        "error_rate": "FDR",
        "adjusted_column": "q_FDR_BH",
        "reject_column": "reject_FDR",
    },
    "holm": {
        "statsmodels_method": "holm",
        "label": "Holm-FWER",
        "error_rate": "FWER",
        "adjusted_column": "p_Holm_FWER",
        "reject_column": "reject_Holm_FWER",
    },
    "bonferroni": {
        "statsmodels_method": "bonferroni",
        "label": "Bonferroni-FWER",
        "error_rate": "FWER",
        "adjusted_column": "p_Bonferroni_FWER",
        "reject_column": "reject_Bonferroni_FWER",
    },
}


def resolve_global_correction(statistics_config: dict) -> tuple[str, dict]:
    method = str(
        statistics_config.get("global_correction_method", "fdr_bh")
    ).strip().lower()
    if method not in GLOBAL_CORRECTION_METHODS:
        raise ValueError(
            "statistics.global_correction_method只能是"
            f"{sorted(GLOBAL_CORRECTION_METHODS)}，当前值={method!r}"
        )
    return method, GLOBAL_CORRECTION_METHODS[method]


def apply_protected_posthoc(
    omnibus: pd.DataFrame,
    pairwise: pd.DataFrame,
    gate_reject_column: str,
    alpha: float,
) -> pd.DataFrame:
    """Gate post-hoc contrasts by adjusted omnibus tests, then Holm per outcome."""

    output = pairwise.copy()
    support = omnibus.set_index("outcome")[gate_reject_column]
    output["omnibus_reject_adjusted"] = output["outcome"].map(support).astype(bool)
    output["posthoc_tested"] = output["omnibus_reject_adjusted"]
    output["p_Holm"] = np.nan
    output["reject_Holm"] = False
    for _, outcome_rows in output.loc[output["posthoc_tested"]].groupby(
        "outcome", sort=False, observed=True
    ):
        corrected = apply_multiplicity(
            outcome_rows,
            "p_value_HC3",
            "holm",
            "p_Holm",
            "reject_Holm",
            alpha,
        )
        output.loc[corrected.index, "p_Holm"] = corrected["p_Holm"]
        output.loc[corrected.index, "reject_Holm"] = corrected["reject_Holm"]
    output["reject_Holm"] = output["reject_Holm"].astype(bool)
    output["p_adjusted"] = output["p_Holm"]
    output["reject_adjusted"] = output["reject_Holm"]
    output["correction_method"] = (
        "omnibus-adjusted gate; Holm-FWER across contrasts within outcome"
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="被试级FCG指标的HC3稳健GLM与置换敏感性分析"
    )
    parser.add_argument("--config", default="fcg_config.toml")
    parser.add_argument(
        "--permutations",
        type=int,
        default=None,
        help="仅临时覆盖敏感性分析置换次数",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="仅临时覆盖敏感性分析随机种子",
    )
    return parser.parse_args()


def save_forest_plot(
    table: pd.DataFrame,
    output_file: Path,
    dpi: int,
    reject_column: str,
    correction_label: str,
) -> None:
    if table.empty:
        return
    plot = table.reset_index(drop=True)
    labels = plot["outcome"] + " | " + plot["contrast"]
    y = np.arange(len(plot))
    colors = np.where(
        plot[reject_column],
        "#c43c39",
        np.where(plot["posthoc_tested"], "#4472c4", "#A6A6A6"),
    )
    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.38 * len(plot) + 1.8)))
    lower = plot["adjusted_difference"] - plot["ci_lower_HC3"]
    upper = plot["ci_upper_HC3"] - plot["adjusted_difference"]
    for index in range(len(plot)):
        ax.errorbar(
            plot.loc[index, "adjusted_difference"],
            y[index],
            xerr=np.array([[lower.iloc[index]], [upper.iloc[index]]]),
            fmt="o",
            color=colors[index],
            capsize=3,
        )
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Adjusted group difference (HC3 95% CI)")
    ax.set_title(
        f"Protected post-hoc FCG effects ({correction_label} omnibus; Holm post-hoc)"
    )
    fig.tight_layout()
    save_figure_pdf_tiff(fig, output_file, dpi)
    plt.close(fig)


def run_permutation_sensitivity(
    outcomes: np.ndarray,
    outcome_names: list[str],
    design,
    contrast_names: list[str],
    contrast_matrix: np.ndarray,
    contrast_pairs: list[tuple[str, str]],
    block_labels: np.ndarray | None,
    n_permutations: int,
    random_state: int,
    progress_every: int,
    alpha: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    result = freedman_lane_glm(
        outcomes=outcomes,
        full_design=design.full.to_numpy(dtype=float),
        reduced_design=design.reduced.to_numpy(dtype=float),
        contrasts=contrast_matrix,
        n_permutations=n_permutations,
        random_state=random_state,
        block_labels=block_labels,
        confidence_level=1.0 - alpha,
        progress_every=progress_every,
        progress_label="第6步置换敏感性分析",
    )
    observed = result["observed"]
    omnibus_rows = []
    for outcome_index, outcome in enumerate(outcome_names):
        omnibus_rows.append(
            {
                "outcome": outcome,
                "F_OLS": observed["F"][outcome_index],
                "df_numerator": observed["df_numerator"],
                "df_denominator": observed["df_denominator"],
                "p_permutation_uncorrected": result["p_F_uncorrected"][outcome_index],
                "p_FWER_maxF": result["p_F_max"][outcome_index],
                "reject_FWER": result["p_F_max"][outcome_index] < alpha,
                "partial_R_squared_OLS": observed["partial_R_squared"][outcome_index],
            }
        )

    pairwise_rows = []
    for contrast_index, (contrast_name, pair) in enumerate(
        zip(contrast_names, contrast_pairs)
    ):
        for outcome_index, outcome in enumerate(outcome_names):
            p_primary = result["p_T_FWER_all_contrasts"][
                contrast_index, outcome_index
            ]
            pairwise_rows.append(
                {
                    "outcome": outcome,
                    "contrast": contrast_name,
                    "group_a": pair[0],
                    "group_b": pair[1],
                    "adjusted_difference_OLS": observed["effects"][contrast_index, outcome_index],
                    "p_permutation_uncorrected": result["p_T_uncorrected"][contrast_index, outcome_index],
                    "p_FWER_within_contrast": result["p_T_max_within_contrast"][contrast_index, outcome_index],
                    "p_FWER_all_outcomes_and_contrasts": p_primary,
                    "reject_FWER": p_primary < alpha,
                }
            )

    settings = {
        "role": "prespecified sensitivity analysis; HC3 GLM is primary",
        "method": "Freedman-Lane residual permutation GLM",
        "omnibus_correction": "maxF across the selected primary global outcomes",
        "pairwise_correction": (
            "max absolute t across outcomes within contrast, followed by "
            "Bonferroni across contrast-specific null families"
        ),
        "n_permutations": int(n_permutations),
        "minimum_attainable_p": 1.0 / (n_permutations + 1.0),
        "random_state": int(random_state),
    }
    return pd.DataFrame(omnibus_rows), pd.DataFrame(pairwise_rows), settings


def main() -> None:
    args = parse_args()
    config, config_base_dir = load_config(args.config)
    require_qc_passed(args.config)
    figure_dpi = get_figure_dpi(config)
    _, output_root = get_project_paths(config, config_base_dir)
    require_gradient_qc_passed(config, output_root)
    require_summary_selection_matches(config, output_root)

    reference_name = str(config["reference"].get("name", "reference"))
    summary_subdir = str(
        config["summary"].get("output_subdir", "05_gradient_summary")
    )
    statistics_config = config["statistics"]
    statistics_subdir = str(
        statistics_config.get("output_subdir", "06_global_statistics")
    )
    metadata_config = config["metadata"]
    subject_column = str(metadata_config["subject_column"])
    group_column = str(metadata_config["group_column"])
    components = resolve_analysis_components(config, output_root)

    alpha = float(statistics_config.get("alpha", 0.05))
    if not 0 < alpha < 1:
        raise ValueError("statistics.alpha必须在0和1之间")
    continuous_covariates = [
        str(value)
        for value in statistics_config.get("continuous_covariates", [])
    ]
    categorical_covariates = [
        str(value)
        for value in statistics_config.get("categorical_covariates", [])
    ]
    categorical_references = dict(
        statistics_config.get("categorical_reference_levels", {})
    )
    reference_group = str(statistics_config["reference_group"])
    correction_method, correction = resolve_global_correction(statistics_config)
    permutation_config = statistics_config.get("permutation", {})
    block_columns = [
        str(value)
        for value in permutation_config.get("exchangeability_blocks", [])
    ]

    outcome_names = [f"G{component}_range" for component in components]
    include_global_dispersion = bool(
        statistics_config.get("include_global_dispersion", True)
    )
    dispersion_space = "_".join(f"G{component}" for component in components)
    if include_global_dispersion:
        outcome_names.append(f"{dispersion_space}_global_dispersion")
    metrics_file = (
        output_root
        / summary_subdir
        / reference_name
        / "subject_gradient_metrics.csv"
    )
    if not metrics_file.exists():
        raise FileNotFoundError(f"找不到第5步结果：{metrics_file}")
    data = pd.read_csv(metrics_file)
    data[subject_column] = data[subject_column].astype(str).str.strip()
    if data[subject_column].duplicated().any():
        raise ValueError("被试级指标表存在重复被试编号")

    required_columns = list(
        dict.fromkeys(
            [subject_column, group_column]
            + outcome_names
            + continuous_covariates
            + categorical_covariates
            + block_columns
        )
    )
    require_complete_data(data, required_columns)
    design = build_design_matrix(
        data=data,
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
    outcomes = data[outcome_names].to_numpy(dtype=float)

    print("待检验主要结局：", outcome_names)
    print("主分析：OLS GLM + HC3稳健协方差")
    print("整体指标多重校正：", correction["label"])
    print("独立分析单位：被试")
    print("总样本量：", len(data))
    print("各组样本量：")
    print(data.groupby(group_column, observed=True).size())
    print("设计矩阵维度：", design.full.shape)

    omnibus, pairwise, diagnostics = fit_hc3_family(
        outcomes=outcomes,
        outcome_names=outcome_names,
        design=design,
        contrast_names=contrast_names,
        contrast_matrix=contrast_matrix,
        contrast_pairs=contrast_pairs,
        alpha=alpha,
    )
    omnibus = apply_multiplicity(
        omnibus,
        "p_value_HC3",
        correction["statsmodels_method"],
        correction["adjusted_column"],
        correction["reject_column"],
        alpha,
    )
    for table in (omnibus,):
        table["p_adjusted"] = table[correction["adjusted_column"]]
        table["reject_adjusted"] = table[correction["reject_column"]]
        table["correction_method"] = correction["label"]
    pairwise = apply_protected_posthoc(
        omnibus,
        pairwise,
        correction["reject_column"],
        alpha,
    )

    output_dir = output_root / statistics_subdir / reference_name
    output_dir.mkdir(parents=True, exist_ok=True)
    omnibus_file = output_dir / "global_metric_omnibus_tests.csv"
    pairwise_file = output_dir / "global_metric_pairwise_tests.csv"
    protected_posthoc_file = output_dir / "global_metric_protected_posthoc_tests.csv"
    significant_posthoc_file = output_dir / "global_metric_significant_protected_posthoc.csv"
    diagnostics_file = output_dir / "global_metric_model_diagnostics.csv"
    design_file = output_dir / "statistical_design_matrix.csv"
    settings_file = output_dir / "global_statistics_settings.json"
    plot_file = output_dir / "global_metric_pairwise_forest_plot.pdf"

    omnibus.to_csv(omnibus_file, index=False, encoding="utf-8-sig")
    pairwise.to_csv(pairwise_file, index=False, encoding="utf-8-sig")
    pairwise.loc[pairwise["posthoc_tested"]].to_csv(
        protected_posthoc_file, index=False, encoding="utf-8-sig"
    )
    pairwise.loc[pairwise["reject_Holm"]].to_csv(
        significant_posthoc_file, index=False, encoding="utf-8-sig"
    )
    diagnostics.to_csv(diagnostics_file, index=False, encoding="utf-8-sig")
    pd.concat([data[[subject_column]], design.full], axis=1).to_csv(
        design_file, index=False, encoding="utf-8-sig"
    )
    save_forest_plot(
        pairwise,
        plot_file,
        figure_dpi,
        "reject_Holm",
        correction["label"],
    )

    settings = {
        "primary_method": "outcome-wise OLS GLM with HC3 robust covariance",
        "model": "outcome ~ group + configured continuous and categorical covariates",
        "primary_outcomes": outcome_names,
        "analysis_components": components,
        "include_global_dispersion": include_global_dispersion,
        "global_correction_method": correction_method,
        "global_correction_label": correction["label"],
        "controlled_error_rate": correction["error_rate"],
        "adjusted_p_column": correction["adjusted_column"],
        "reject_column": correction["reject_column"],
        "omnibus_multiple_comparison": (
            f"{correction['label']} across {len(outcome_names)} selected outcomes"
        ),
        "pairwise_multiple_comparison": (
            "Protected post-hoc testing: only omnibus-adjusted positive outcomes "
            "enter inference; Holm FWER across all planned group contrasts within "
            "each selected outcome"
        ),
        "alpha": alpha,
        "reference_group": reference_group,
        "continuous_covariates": continuous_covariates,
        "categorical_covariates": categorical_covariates,
        "categorical_reference_levels": categorical_references,
        "contrasts": contrast_names,
        "design_encoding": design.encoding,
        "software_versions": get_software_versions(),
    }

    run_permutation = bool(
        permutation_config.get("run_sensitivity", False)
    )
    if run_permutation:
        n_permutations = int(
            args.permutations
            if args.permutations is not None
            else permutation_config.get("n_permutations", 10000)
        )
        random_state = int(
            args.seed
            if args.seed is not None
            else permutation_config.get("random_state", 0)
        )
        progress_every = int(permutation_config.get("progress_every", 500))
        block_labels = make_exchangeability_labels(data, block_columns)
        sensitivity_omnibus, sensitivity_pairwise, sensitivity_settings = (
            run_permutation_sensitivity(
                outcomes,
                outcome_names,
                design,
                contrast_names,
                contrast_matrix,
                contrast_pairs,
                block_labels,
                n_permutations,
                random_state,
                progress_every,
                alpha,
            )
        )
        sensitivity_dir = output_dir / "permutation_sensitivity"
        sensitivity_dir.mkdir(parents=True, exist_ok=True)
        sensitivity_omnibus.to_csv(
            sensitivity_dir / "global_permutation_omnibus.csv",
            index=False,
            encoding="utf-8-sig",
        )
        sensitivity_pairwise.to_csv(
            sensitivity_dir / "global_permutation_pairwise.csv",
            index=False,
            encoding="utf-8-sig",
        )
        sensitivity_settings["exchangeability_blocks"] = block_columns
        sensitivity_settings["design_encoding"] = design.encoding
        (sensitivity_dir / "global_permutation_settings.json").write_text(
            json.dumps(sensitivity_settings, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        settings["permutation_sensitivity"] = sensitivity_settings
    else:
        settings["permutation_sensitivity"] = {"run": False}

    settings_file.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== HC3稳健总体组效应 ==========")
    print(omnibus.to_string(index=False))
    print("\n========== HC3稳健计划两两比较 ==========")
    print(
        pairwise[
            [
                "outcome",
                "contrast",
                "adjusted_difference",
                "ci_lower_HC3",
                "ci_upper_HC3",
                "p_value_HC3",
                "posthoc_tested",
                "p_Holm",
                "reject_Holm",
            ]
        ].to_string(index=False)
    )
    print("\n结果保存目录：")
    print(output_dir)
    if run_permutation:
        print("\n第6步完成：HC3主分析与可选置换敏感性分析完成。")
    else:
        print("\n第6步完成：HC3主分析完成；置换敏感性分析未启用。")


if __name__ == "__main__":
    main()
