from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests


def require_complete_data(data: pd.DataFrame, columns: list[str]) -> None:
    missing_columns = [column for column in columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"输入表缺少列：{missing_columns}")
    missing_counts = data[columns].isna().sum()
    missing_counts = missing_counts[missing_counts > 0]
    if not missing_counts.empty:
        raise ValueError(
            "分析变量存在缺失值，请先按预先确定的规则处理：\n"
            + missing_counts.to_string()
        )


def apply_multiplicity(
    table: pd.DataFrame,
    p_column: str,
    method: str,
    adjusted_column: str,
    reject_column: str,
    alpha: float,
) -> pd.DataFrame:
    """Apply one explicit multiplicity family to a result table."""

    output = table.copy()
    if output.empty:
        output[adjusted_column] = pd.Series(dtype=float)
        output[reject_column] = pd.Series(dtype=bool)
        return output
    p_values = output[p_column].to_numpy(dtype=float)
    if not np.isfinite(p_values).all():
        raise ValueError(f"{p_column}包含NaN或无穷值，无法进行多重校正")
    rejected, adjusted, _, _ = multipletests(
        p_values,
        alpha=alpha,
        method=method,
    )
    output[adjusted_column] = adjusted
    output[reject_column] = rejected
    return output


def fit_hc3_family(
    outcomes: np.ndarray,
    outcome_names: list[str],
    design,
    contrast_names: list[str],
    contrast_matrix: np.ndarray,
    contrast_pairs: list[tuple[str, str]],
    alpha: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit outcome-wise OLS models with HC3 robust group inference.

    The same design matrix is used for every outcome. The omnibus test is a
    robust Wald F test of all group dummy coefficients. Pairwise estimates use
    HC3 standard errors and Student-t reference with residual degrees of
    freedom. Partial R-squared is the conventional nested-model OLS effect
    size and is explicitly labelled as such.
    """

    outcomes = np.asarray(outcomes, dtype=float)
    if outcomes.ndim == 1:
        outcomes = outcomes[:, None]
    if outcomes.ndim != 2:
        raise ValueError("结局矩阵必须是被试×结局的二维数组")
    if outcomes.shape[1] != len(outcome_names):
        raise ValueError("结局名称数量与结局矩阵列数不一致")
    if not np.isfinite(outcomes).all():
        raise ValueError("结局矩阵包含NaN或无穷值")

    full = design.full.to_numpy(dtype=float)
    reduced = design.reduced.to_numpy(dtype=float)
    if outcomes.shape[0] != full.shape[0]:
        raise ValueError("结局与设计矩阵的被试数不一致")
    if np.linalg.matrix_rank(full) != full.shape[1]:
        raise ValueError("完整统计设计矩阵秩不足")
    if np.linalg.matrix_rank(reduced) != reduced.shape[1]:
        raise ValueError("协变量统计设计矩阵秩不足")

    parameter_names = design.full.columns.tolist()
    parameter_index = {name: index for index, name in enumerate(parameter_names)}
    group_columns = list(design.group_dummy_columns.values())
    if not group_columns:
        raise ValueError("统计设计中没有可检验的组别参数")
    restrictions = np.zeros((len(group_columns), full.shape[1]), dtype=float)
    for row_index, column in enumerate(group_columns):
        restrictions[row_index, parameter_index[column]] = 1.0

    contrast_matrix = np.asarray(contrast_matrix, dtype=float)
    omnibus_rows: list[dict] = []
    pairwise_rows: list[dict] = []
    diagnostic_rows: list[dict] = []

    for outcome_index, outcome_name in enumerate(outcome_names):
        outcome = outcomes[:, outcome_index]
        ordinary = sm.OLS(outcome, full).fit()
        robust = ordinary.get_robustcov_results(cov_type="HC3", use_t=True)
        wald = robust.wald_test(
            restrictions,
            use_f=True,
            scalar=True,
        )
        f_value = float(np.asarray(wald.statistic).squeeze())
        p_value = float(np.asarray(wald.pvalue).squeeze())
        df_numerator = int(np.linalg.matrix_rank(restrictions))
        df_denominator = int(ordinary.df_resid)

        reduced_fit = sm.OLS(outcome, reduced).fit()
        sse_full = float(np.sum(ordinary.resid ** 2))
        sse_reduced = float(np.sum(reduced_fit.resid ** 2))
        partial_r_squared = (
            max(sse_reduced - sse_full, 0.0) / sse_reduced
            if sse_reduced > 0
            else np.nan
        )

        omnibus_rows.append(
            {
                "outcome": outcome_name,
                "F_HC3": f_value,
                "df_numerator": df_numerator,
                "df_denominator": df_denominator,
                "p_value_HC3": p_value,
                "partial_R_squared_OLS": partial_r_squared,
                "n_subjects": int(len(outcome)),
            }
        )

        beta = np.asarray(robust.params, dtype=float)
        covariance = np.asarray(robust.cov_params(), dtype=float)
        residual_sd = float(np.sqrt(sse_full / df_denominator))
        critical_t = float(student_t.ppf(1.0 - alpha / 2.0, df_denominator))

        for contrast_name, contrast, pair in zip(
            contrast_names,
            contrast_matrix,
            contrast_pairs,
        ):
            effect = float(contrast @ beta)
            variance = float(contrast @ covariance @ contrast)
            standard_error = float(np.sqrt(max(variance, 0.0)))
            if standard_error <= 0 or not np.isfinite(standard_error):
                raise ValueError(
                    f"{outcome_name}的对比{contrast_name}标准误无效"
                )
            t_value = effect / standard_error
            pairwise_p = float(
                2.0 * student_t.sf(abs(t_value), df_denominator)
            )
            pairwise_rows.append(
                {
                    "outcome": outcome_name,
                    "contrast": contrast_name,
                    "group_a": pair[0],
                    "group_b": pair[1],
                    "adjusted_difference": effect,
                    "standard_error_HC3": standard_error,
                    "ci_lower_HC3": effect - critical_t * standard_error,
                    "ci_upper_HC3": effect + critical_t * standard_error,
                    "t_HC3": t_value,
                    "df": df_denominator,
                    "p_value_HC3": pairwise_p,
                    "standardized_adjusted_difference": (
                        effect / residual_sd if residual_sd > 0 else np.nan
                    ),
                }
            )

        influence = ordinary.get_influence()
        leverage = influence.hat_matrix_diag
        cooks_distance = influence.cooks_distance[0]
        diagnostic_rows.append(
            {
                "outcome": outcome_name,
                "n_subjects": int(len(outcome)),
                "n_parameters": int(full.shape[1]),
                "residual_degrees_of_freedom": df_denominator,
                "R_squared_OLS": float(ordinary.rsquared),
                "adjusted_R_squared_OLS": float(ordinary.rsquared_adj),
                "condition_number": float(np.linalg.cond(full)),
                "maximum_leverage": float(np.max(leverage)),
                "maximum_cooks_distance": float(np.max(cooks_distance)),
                "residual_standard_deviation": residual_sd,
                "covariance": "HC3",
            }
        )

    return (
        pd.DataFrame(omnibus_rows),
        pd.DataFrame(pairwise_rows),
        pd.DataFrame(diagnostic_rows),
    )
