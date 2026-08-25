from __future__ import annotations

import json
from pathlib import Path

import numpy as np


PRIMARY_COMPONENTS = [1, 2, 3]
SELECTION_METHOD = "prespecified_g1_g2_g3_with_qc_v2"


def configured_analysis_components(
    config: dict,
    available_components: list[int] | None = None,
) -> list[int]:
    """Return the prespecified subset used by steps 5-8.

    Reference and individual gradients retain the locked G1-G3 QC set. This
    independent subset only controls which axes enter downstream indicators,
    group statistics and figures, so changing it does not redefine the
    embedding itself.
    """

    statistics = config.get("statistics", {})
    components = [
        int(value)
        for value in statistics.get("analysis_components", PRIMARY_COMPONENTS)
    ]
    if not components:
        raise ValueError("至少必须选择一个统计梯度（G1、G2或G3）")
    if len(components) != len(set(components)):
        raise ValueError("statistics.analysis_components存在重复梯度")
    if any(value not in PRIMARY_COMPONENTS for value in components):
        raise ValueError("当前界面只允许从G1、G2、G3中选择统计梯度")
    components = sorted(components)
    if available_components is not None:
        unavailable = sorted(set(components) - set(available_components))
        if unavailable:
            raise ValueError(f"选择了未通过参考/个体质控的梯度：{unavailable}")
    return components


def gradient_selection_context(config: dict) -> dict:
    gradient = config.get("gradient", {})
    summary = config.get("summary", {})
    return {
        "approach": str(gradient.get("approach", "dm")),
        "kernel": str(gradient.get("kernel", "normalized_angle")),
        "sparsity": float(gradient.get("sparsity", 0.9)),
        "negative_policy": str(gradient.get("negative_policy", "keep")),
        "n_components": int(gradient.get("n_components", 10)),
        "alpha": float(gradient.get("alpha", 0.5)),
        "diffusion_time": int(gradient.get("diffusion_time", 0)),
        "selection_mode": str(summary.get("selection_mode", "fixed_qc")),
        "components": [
            int(value)
            for value in summary.get("components", PRIMARY_COMPONENTS)
        ],
        "sensitivity_sparsities": [
            float(value)
            for value in gradient.get(
                "sensitivity_sparsities", [0.9, 0.8, 0.7]
            )
        ],
    }


def select_components_from_eigenvalues(
    eigenvalues: np.ndarray,
    selection_mode: str = "fixed_qc",
    manual_components: list[int] | None = None,
) -> dict:
    """Lock the prespecified G1-G3 analysis set and describe eigengap QC.

    Eigenvalues are deliberately *not* used to choose the number of tested
    gradients.  This avoids a data-dependent change of the outcome family.
    The scree curve and G3/G4 boundary are retained as quality-control
    information only.  ``auto`` is accepted as a backward-compatible alias
    for ``fixed_qc``; it no longer performs an elbow search.
    """

    values = np.asarray(eigenvalues, dtype=float).reshape(-1)
    if values.size < 1 or not np.isfinite(values).all():
        raise ValueError("梯度特征值为空或包含非有限值")
    if np.any(values <= 0):
        raise ValueError("梯度特征值必须全部大于0")

    mode = str(selection_mode).strip().lower()
    if mode == "auto":
        mode = "fixed_qc"
    if mode not in {"fixed_qc", "manual"}:
        raise ValueError("summary.selection_mode只能是fixed_qc或manual")

    if mode == "manual":
        selected = [int(value) for value in (manual_components or [])]
        if not selected or min(selected) < 1:
            raise ValueError("手动模式下summary.components必须是非空正整数列表")
        if len(selected) != len(set(selected)):
            raise ValueError("summary.components中存在重复编号")
        if max(selected) > values.size:
            raise ValueError("summary.components超过已计算梯度数量")
        return {
            "selection_mode": "manual",
            "method": "predefined_components",
            "selected_components": selected,
            "selected_count": len(selected),
            "group_labels_used": False,
            "decision": "使用运行统计前预先指定的梯度。",
            "warnings": [],
        }

    if values.size < max(PRIMARY_COMPONENTS):
        raise ValueError("至少需要计算G1-G3")
    selected = PRIMARY_COMPONENTS.copy()
    relative_gaps = (
        (values[:-1] - values[1:])
        / np.maximum(np.abs(values[:-1]), np.finfo(float).eps)
    )
    near_degenerate_pairs = [
        [int(index + 1), int(index + 2)]
        for index, gap in enumerate(relative_gaps)
        if gap < 0.05
    ]
    warnings = [
        "检测到近简并梯度对："
        + "、".join(f"G{left}/G{right}" for left, right in near_degenerate_pairs)
        + "。这些梯度的单独顺序可能不稳定，应结合联合子空间解释。"
    ] if near_degenerate_pairs else []

    return {
        "selection_mode": "fixed_qc",
        "method": SELECTION_METHOD,
        "selected_components": selected,
        "selected_count": len(selected),
        "group_labels_used": False,
        "decision": (
            "正式单梯度指标预先固定为G1、G2、G3；三维流形指标固定使用"
            "G1-G3。特征值曲线仅用于稳定性质控，不用于结果后选择。"
        ),
        "eigenvalues": values.tolist(),
        "relative_eigengaps": relative_gaps.tolist(),
        "near_degenerate_pairs": near_degenerate_pairs,
        "candidate_fits": [],
        "warnings": warnings,
    }


def selection_report_path(
    output_root: Path,
    gradient_subdir: str,
    reference_name: str,
) -> Path:
    return (
        output_root
        / gradient_subdir
        / reference_name
        / f"{reference_name}_component_selection.json"
    )


def gradient_qc_gate_path(
    output_root: Path,
    gradient_subdir: str,
    reference_name: str,
) -> Path:
    return (
        output_root
        / gradient_subdir
        / reference_name
        / f"{reference_name}_gradient_qc_gate.json"
    )


def resolve_selected_components(config: dict, output_root: Path) -> list[int]:
    """Resolve the single locked component set used by steps 5 through 8."""

    summary_config = config.get("summary", {})
    mode = str(summary_config.get("selection_mode", "fixed_qc")).lower()
    if mode == "auto":
        mode = "fixed_qc"
    if mode == "manual":
        components = [int(value) for value in summary_config.get("components", [])]
        if not components:
            raise ValueError("手动模式下summary.components不能为空")
        return components
    if mode != "fixed_qc":
        raise ValueError("summary.selection_mode只能是fixed_qc或manual")

    reference_name = str(config.get("reference", {}).get("name", "reference"))
    gradient_subdir = str(
        config.get("gradient", {}).get("output_subdir", "03_reference_gradient")
    )
    report_file = selection_report_path(output_root, gradient_subdir, reference_name)
    if not report_file.exists():
        raise FileNotFoundError(
            f"找不到G1-G3锁定与质控结果：{report_file}\n请先运行第3步。"
        )
    report = json.loads(report_file.read_text(encoding="utf-8"))
    if report.get("selection_context") != gradient_selection_context(config):
        raise RuntimeError("梯度锁定结果与当前参数不一致，请重新运行第3步")
    components = [int(value) for value in report.get("selected_components", [])]
    if not components or min(components) < 1 or len(components) != len(set(components)):
        raise ValueError("G1-G3锁定结果无效，请重新运行第3步")
    configured_count = int(config.get("gradient", {}).get("n_components", 10))
    if int(report.get("n_components_computed", configured_count)) != configured_count:
        raise RuntimeError("梯度锁定结果与当前计算梯度数不一致，请重新运行第3步")
    return components


def resolve_analysis_components(config: dict, output_root: Path) -> list[int]:
    """Resolve the user-selected, QC-approved component subset for steps 5-8."""

    available = resolve_selected_components(config, output_root)
    return configured_analysis_components(config, available)


def require_summary_selection_matches(config: dict, output_root: Path) -> dict:
    """Block steps 6-8 when step-5 outputs use a stale indicator selection."""

    reference_name = str(config.get("reference", {}).get("name", "reference"))
    summary_subdir = str(
        config.get("summary", {}).get("output_subdir", "05_gradient_summary")
    )
    settings_file = (
        output_root
        / summary_subdir
        / reference_name
        / "gradient_summary_settings.json"
    )
    if not settings_file.exists():
        raise FileNotFoundError(f"找不到第5步指标设置：{settings_file}\n请先运行第5步。")
    report = json.loads(settings_file.read_text(encoding="utf-8"))
    expected_components = resolve_analysis_components(config, output_root)
    recorded_components = [
        int(value) for value in report.get("selected_components", [])
    ]
    expected_dispersion = bool(
        config.get("statistics", {}).get("include_global_dispersion", True)
    )
    if recorded_components != expected_components or bool(
        report.get("include_global_dispersion", True)
    ) != expected_dispersion:
        raise RuntimeError(
            "第5步结果与当前勾选指标不一致，请重新运行第5步。"
        )
    return report


def require_gradient_qc_passed(config: dict, output_root: Path) -> dict:
    """Block steps 5-8 until reference and individual G1-G3 QC pass."""

    reference_name = str(config.get("reference", {}).get("name", "reference"))
    gradient_subdir = str(
        config.get("gradient", {}).get("output_subdir", "03_reference_gradient")
    )
    gate_file = gradient_qc_gate_path(
        output_root, gradient_subdir, reference_name
    )
    if not gate_file.exists():
        raise FileNotFoundError(
            f"找不到G1-G3质量门禁：{gate_file}\n请先运行第3、4步。"
        )
    report = json.loads(gate_file.read_text(encoding="utf-8"))
    if report.get("selection_context") != gradient_selection_context(config):
        raise RuntimeError("G1-G3质量门禁与当前梯度参数不一致，请重跑第3、4步")
    if report.get("status") != "passed":
        reasons = report.get("errors", [])
        detail = "；".join(str(value) for value in reasons) or "未知原因"
        raise RuntimeError(f"G1-G3质量门禁未通过：{detail}")
    return report
