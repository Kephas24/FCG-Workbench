from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


@dataclass
class DesignSpecification:
    full: pd.DataFrame
    reduced: pd.DataFrame
    group_order: list[str]
    reference_group: str
    group_dummy_columns: dict[str, str]
    encoding: dict


def build_design_matrix(
    data: pd.DataFrame,
    group_column: str,
    reference_group: str,
    continuous_covariates: list[str],
    categorical_covariates: list[str],
    categorical_reference_levels: dict[str, str] | None = None,
) -> DesignSpecification:
    """Build full and nuisance-only GLM design matrices.

    The full model contains group plus all nuisance covariates. The reduced
    model contains only nuisance covariates and is used by Freedman-Lane.
    """

    categorical_reference_levels = categorical_reference_levels or {}
    groups = data[group_column].astype(str)
    group_order = [str(value) for value in pd.unique(groups)]
    reference_group = str(reference_group)

    if reference_group not in group_order:
        raise ValueError(f"Reference group does not exist: {reference_group}")
    if len(group_order) < 2:
        raise ValueError("At least two groups are required")

    full = pd.DataFrame({"Intercept": np.ones(len(data), dtype=float)})
    reduced = pd.DataFrame({"Intercept": np.ones(len(data), dtype=float)})
    group_dummy_columns: dict[str, str] = {}
    encoding = {
        "group": {
            "original_column": group_column,
            "reference_level": reference_group,
            "level_order": group_order,
            "dummy_columns": {},
        },
        "continuous_covariates": {},
        "categorical_covariates": {},
    }

    nonreference_groups = [
        group for group in group_order if group != reference_group
    ]
    for index, group in enumerate(nonreference_groups, start=1):
        column = f"group_dummy_{index}"
        full[column] = (groups == group).astype(float)
        group_dummy_columns[group] = column
        encoding["group"]["dummy_columns"][group] = column

    for index, covariate in enumerate(continuous_covariates, start=1):
        values = pd.to_numeric(data[covariate], errors="raise").astype(float)
        mean = float(values.mean())
        sample_sd = float(values.std(ddof=1))
        if not np.isfinite(sample_sd) or sample_sd <= 0:
            raise ValueError(f"Continuous covariate has no variance: {covariate}")

        column = f"continuous_covariate_{index}"
        standardized = (values - mean) / sample_sd
        full[column] = standardized
        reduced[column] = standardized
        encoding["continuous_covariates"][covariate] = {
            "design_column": column,
            "mean": mean,
            "sample_sd": sample_sd,
        }

    for covariate_index, covariate in enumerate(
        categorical_covariates, start=1
    ):
        values = data[covariate].astype(str)
        levels = [str(value) for value in pd.unique(values)]
        reference_level = str(
            categorical_reference_levels.get(covariate, levels[0])
        )
        if reference_level not in levels:
            raise ValueError(
                f"Reference level {reference_level!r} does not exist for "
                f"categorical covariate {covariate!r}"
            )

        encoding["categorical_covariates"][covariate] = {
            "reference_level": reference_level,
            "level_order": levels,
            "dummy_columns": {},
        }
        nonreference_levels = [
            level for level in levels if level != reference_level
        ]
        for level_index, level in enumerate(nonreference_levels, start=1):
            column = f"categorical_covariate_{covariate_index}_{level_index}"
            dummy = (values == level).astype(float)
            full[column] = dummy
            reduced[column] = dummy
            encoding["categorical_covariates"][covariate][
                "dummy_columns"
            ][level] = column

    full_array = full.to_numpy(dtype=float)
    reduced_array = reduced.to_numpy(dtype=float)
    if np.linalg.matrix_rank(full_array) != full_array.shape[1]:
        raise ValueError("The full design matrix is rank deficient")
    if np.linalg.matrix_rank(reduced_array) != reduced_array.shape[1]:
        raise ValueError("The reduced design matrix is rank deficient")
    if full_array.shape[0] <= full_array.shape[1]:
        raise ValueError("There are not enough observations for the full model")

    return DesignSpecification(
        full=full,
        reduced=reduced,
        group_order=group_order,
        reference_group=reference_group,
        group_dummy_columns=group_dummy_columns,
        encoding=encoding,
    )


def build_pairwise_contrasts(
    parameter_names: list[str],
    group_order: list[str],
    reference_group: str,
    group_dummy_columns: dict[str, str],
) -> tuple[list[str], np.ndarray, list[tuple[str, str]]]:
    """Create all pairwise group contrasts in group_a minus group_b form."""

    parameter_index = {name: index for index, name in enumerate(parameter_names)}
    n_parameters = len(parameter_names)

    def coordinate(group: str) -> np.ndarray:
        vector = np.zeros(n_parameters, dtype=float)
        if group != reference_group:
            column = group_dummy_columns[group]
            vector[parameter_index[column]] = 1.0
        return vector

    pairs: list[tuple[str, str]] = []
    names: list[str] = []
    contrasts: list[np.ndarray] = []
    for first_index, group_a in enumerate(group_order):
        for group_b in group_order[first_index + 1 :]:
            pairs.append((group_a, group_b))
            names.append(f"{group_a} - {group_b}")
            contrasts.append(coordinate(group_a) - coordinate(group_b))

    return names, np.vstack(contrasts), pairs


def make_exchangeability_labels(
    data: pd.DataFrame,
    block_columns: list[str],
) -> np.ndarray | None:
    """Combine columns defining within-stratum exchangeability.

    The implementation permutes observations only within identical labels. It
    is suitable for simple independent-subject strata (for example, scanner
    site when site-restricted exchangeability is intended). It is not a
    replacement for PALM-style multi-level blocks for pedigrees, twins,
    repeated measures, or other nested dependence structures.
    """

    if not block_columns:
        return None
    missing = [column for column in block_columns if column not in data.columns]
    if missing:
        raise ValueError(f"Exchangeability-block columns are missing: {missing}")
    if data[block_columns].isna().any().any():
        raise ValueError("Exchangeability-block columns contain missing values")

    combined = data[block_columns].astype(str).agg("||".join, axis=1)
    return combined.to_numpy()


def _permutation_index(
    rng: np.random.Generator,
    n_observations: int,
    block_labels: np.ndarray | None,
) -> np.ndarray:
    if block_labels is None:
        return rng.permutation(n_observations)

    permutation = np.arange(n_observations)
    for label in pd.unique(block_labels):
        positions = np.flatnonzero(block_labels == label)
        permutation[positions] = rng.permutation(positions)
    return permutation


def _observed_statistics(
    outcomes: np.ndarray,
    full_design: np.ndarray,
    reduced_design: np.ndarray,
    contrasts: np.ndarray,
    confidence_level: float,
    prepared_model: dict | None = None,
) -> dict:
    if prepared_model is None:
        n_observations = full_design.shape[0]
        rank_full = np.linalg.matrix_rank(full_design)
        rank_reduced = np.linalg.matrix_rank(reduced_design)
        df_numerator = rank_full - rank_reduced
        df_denominator = n_observations - rank_full
        if df_numerator <= 0 or df_denominator <= 0:
            raise ValueError("Invalid model degrees of freedom")
        prepared_model = {
            "pinv_full": np.linalg.pinv(full_design),
            "pinv_reduced": np.linalg.pinv(reduced_design),
            "covariance_base": np.linalg.pinv(full_design.T @ full_design),
            "df_numerator": int(df_numerator),
            "df_denominator": int(df_denominator),
        }

    pinv_full = prepared_model["pinv_full"]
    pinv_reduced = prepared_model["pinv_reduced"]
    covariance_base = prepared_model["covariance_base"]
    df_numerator = prepared_model["df_numerator"]
    df_denominator = prepared_model["df_denominator"]
    beta_full = pinv_full @ outcomes
    beta_reduced = pinv_reduced @ outcomes
    residual_full = outcomes - full_design @ beta_full
    residual_reduced = outcomes - reduced_design @ beta_reduced
    sse_full = np.sum(residual_full**2, axis=0)
    sse_reduced = np.sum(residual_reduced**2, axis=0)

    numerator = np.maximum(sse_reduced - sse_full, 0.0) / df_numerator
    denominator = sse_full / df_denominator
    f_statistics = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > 0,
    )
    partial_r_squared = np.divide(
        np.maximum(sse_reduced - sse_full, 0.0),
        sse_reduced,
        out=np.full_like(sse_reduced, np.nan),
        where=sse_reduced > 0,
    )

    effects = contrasts @ beta_full
    contrast_factors = np.einsum(
        "cp,pq,cq->c", contrasts, covariance_base, contrasts
    )
    standard_errors = np.sqrt(
        contrast_factors[:, None] * denominator[None, :]
    )
    t_statistics = np.divide(
        effects,
        standard_errors,
        out=np.full_like(effects, np.nan),
        where=standard_errors > 0,
    )

    alpha = 1.0 - confidence_level
    critical_t = student_t.ppf(1.0 - alpha / 2.0, df_denominator)
    ci_lower = effects - critical_t * standard_errors
    ci_upper = effects + critical_t * standard_errors

    return {
        "F": f_statistics,
        "partial_R_squared": partial_r_squared,
        "effects": effects,
        "standard_errors": standard_errors,
        "t": t_statistics,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "df_numerator": int(df_numerator),
        "df_denominator": int(df_denominator),
        "reduced_fitted": reduced_design @ beta_reduced,
        "reduced_residuals": residual_reduced,
    }


def freedman_lane_glm(
    outcomes: np.ndarray,
    full_design: np.ndarray,
    reduced_design: np.ndarray,
    contrasts: np.ndarray,
    n_permutations: int,
    random_state: int,
    block_labels: np.ndarray | None = None,
    confidence_level: float = 0.95,
    progress_every: int = 0,
    progress_label: str = "permutation GLM",
    progress_callback: Callable[[str], None] = print,
) -> dict:
    """Freedman-Lane permutation GLM with maxF and max|T| correction.

    Outcomes must have shape observations x tests. The returned maxF values
    control a family containing all outcome columns. Pairwise contrasts use a
    contrast-specific null model, and max|T| controls all outcome columns
    within each contrast. Across-contrast control is obtained conservatively
    by Bonferroni correction of these contrast-specific FWER p-values; unlike
    pooling maxima from different null models, this has an explicit strong
    FWER guarantee.
    """

    outcomes = np.asarray(outcomes, dtype=float)
    full_design = np.asarray(full_design, dtype=float)
    reduced_design = np.asarray(reduced_design, dtype=float)
    contrasts = np.asarray(contrasts, dtype=float)

    if outcomes.ndim == 1:
        outcomes = outcomes[:, None]
    if outcomes.ndim != 2:
        raise ValueError("Outcomes must be a 2D observations-by-tests matrix")
    if not np.isfinite(outcomes).all():
        raise ValueError("Outcomes contain NaN or infinite values")
    if outcomes.shape[0] != full_design.shape[0]:
        raise ValueError("Outcome and design row counts differ")
    if full_design.shape[0] != reduced_design.shape[0]:
        raise ValueError("Full and reduced design row counts differ")
    if contrasts.ndim != 2 or contrasts.shape[1] != full_design.shape[1]:
        raise ValueError("Contrast matrix has an incompatible shape")
    if not np.isfinite(full_design).all() or not np.isfinite(reduced_design).all():
        raise ValueError("Design matrices contain NaN or infinite values")
    if not np.isfinite(contrasts).all():
        raise ValueError("Contrasts contain NaN or infinite values")
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least 1")

    n_observations = full_design.shape[0]
    rank_full = np.linalg.matrix_rank(full_design)
    rank_reduced = np.linalg.matrix_rank(reduced_design)
    df_numerator = rank_full - rank_reduced
    df_denominator = n_observations - rank_full
    if df_numerator <= 0 or df_denominator <= 0:
        raise ValueError("Invalid model degrees of freedom")
    prepared_model = {
        "pinv_full": np.linalg.pinv(full_design),
        "pinv_reduced": np.linalg.pinv(reduced_design),
        "covariance_base": np.linalg.pinv(full_design.T @ full_design),
        "df_numerator": int(df_numerator),
        "df_denominator": int(df_denominator),
    }

    if block_labels is not None:
        block_labels = np.asarray(block_labels)
        if len(block_labels) != outcomes.shape[0]:
            raise ValueError("Exchangeability labels have the wrong length")
        block_sizes = [
            int(np.sum(block_labels == label)) for label in pd.unique(block_labels)
        ]
        if max(block_sizes) < 2:
            raise ValueError("All exchangeability blocks contain only one subject")

    observed = _observed_statistics(
        outcomes,
        full_design,
        reduced_design,
        contrasts,
        confidence_level,
        prepared_model,
    )
    if not np.isfinite(observed["F"]).all():
        raise ValueError("At least one outcome has zero residual variance")
    if not np.isfinite(observed["t"]).all():
        raise ValueError("At least one pairwise statistic is not finite")

    f_observed = observed["F"]
    abs_t_observed = np.abs(observed["t"])
    f_uncorrected_counts = np.zeros_like(f_observed, dtype=np.int64)
    f_max_counts = np.zeros_like(f_observed, dtype=np.int64)
    t_uncorrected_counts = np.zeros_like(abs_t_observed, dtype=np.int64)
    t_max_contrast_counts = np.zeros_like(abs_t_observed, dtype=np.int64)

    rng = np.random.default_rng(random_state)
    reduced_fitted = observed["reduced_fitted"]
    reduced_residuals = observed["reduced_residuals"]

    # Each pairwise contrast needs its own null model.  For c'beta = 0,
    # X @ null(c') spans the full-model subspace that satisfies that null.
    # This retains all nuisance variables and all group information orthogonal
    # to the contrast, which is essential when there are three or more groups.
    contrast_null_fitted: list[np.ndarray] = []
    contrast_null_residuals: list[np.ndarray] = []
    for contrast in contrasts:
        _, singular_values, right_vectors = np.linalg.svd(
            contrast.reshape(1, -1), full_matrices=True
        )
        tolerance = np.finfo(float).eps * max(contrast.shape) * singular_values[0]
        contrast_rank = int(np.sum(singular_values > tolerance))
        null_basis = right_vectors[contrast_rank:, :].T
        null_design = full_design @ null_basis
        null_beta = np.linalg.pinv(null_design) @ outcomes
        null_fitted = null_design @ null_beta
        contrast_null_fitted.append(null_fitted)
        contrast_null_residuals.append(outcomes - null_fitted)

    pinv_full = prepared_model["pinv_full"]
    covariance_base = prepared_model["covariance_base"]
    df_denominator = prepared_model["df_denominator"]
    contrast_factors = np.einsum(
        "cp,pq,cq->c", contrasts, covariance_base, contrasts
    )

    for permutation_number in range(1, n_permutations + 1):
        index = _permutation_index(rng, n_observations, block_labels)
        permuted_outcomes = reduced_fitted + reduced_residuals[index, :]
        permuted = _observed_statistics(
            permuted_outcomes,
            full_design,
            reduced_design,
            contrasts,
            confidence_level,
            prepared_model,
        )

        f_permuted = permuted["F"]
        t_permuted = np.empty_like(observed["t"])
        for contrast_index, contrast in enumerate(contrasts):
            contrast_outcomes = (
                contrast_null_fitted[contrast_index]
                + contrast_null_residuals[contrast_index][index, :]
            )
            beta_full = pinv_full @ contrast_outcomes
            residual_full = contrast_outcomes - full_design @ beta_full
            residual_variance = (
                np.sum(residual_full**2, axis=0) / df_denominator
            )
            standard_error = np.sqrt(
                contrast_factors[contrast_index] * residual_variance
            )
            effect = contrast @ beta_full
            t_permuted[contrast_index, :] = np.divide(
                effect,
                standard_error,
                out=np.full_like(effect, np.nan),
                where=standard_error > 0,
            )
        if not np.isfinite(t_permuted).all():
            raise ValueError("A permuted pairwise statistic is not finite")
        abs_t_permuted = np.abs(t_permuted)
        f_uncorrected_counts += f_permuted >= f_observed
        f_max_counts += np.max(f_permuted) >= f_observed
        t_uncorrected_counts += abs_t_permuted >= abs_t_observed

        maximum_by_contrast = np.max(abs_t_permuted, axis=1)
        t_max_contrast_counts += (
            maximum_by_contrast[:, None] >= abs_t_observed
        )

        if progress_every > 0 and (
            permutation_number % progress_every == 0
            or permutation_number == n_permutations
        ):
            progress_callback(
                f"{progress_label}: {permutation_number}/{n_permutations}"
            )

    denominator = n_permutations + 1.0
    p_t_max_within_contrast = (
        t_max_contrast_counts + 1.0
    ) / denominator
    p_t_fwer_all_contrasts = np.minimum(
        contrasts.shape[0] * p_t_max_within_contrast,
        1.0,
    )

    return {
        "observed": observed,
        "p_F_uncorrected": (f_uncorrected_counts + 1.0) / denominator,
        "p_F_max": (f_max_counts + 1.0) / denominator,
        "p_T_uncorrected": (t_uncorrected_counts + 1.0) / denominator,
        "p_T_max_within_contrast": p_t_max_within_contrast,
        "p_T_FWER_all_contrasts": p_t_fwer_all_contrasts,
        "n_permutations": int(n_permutations),
        "random_state": int(random_state),
    }
