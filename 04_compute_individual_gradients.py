import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from brainspace.gradient import GradientMaps

from fcg_gradient_selection import (
    gradient_qc_gate_path,
    gradient_selection_context,
    resolve_selected_components,
    selection_report_path,
)
from fcg_io import (
    align_metadata,
    get_figure_dpi,
    get_project_paths,
    get_software_versions,
    load_config,
    load_matrix_collection,
    load_metadata,
    require_qc_passed,
    save_figure_pdf_tiff,
)


def safe_correlation(x, y):
    """计算相关；常数向量返回 NaN。"""

    x = np.asarray(x)
    y = np.asarray(y)

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    return float(np.corrcoef(x, y)[0, 1])


# ============================================================
# 1. 命令行参数
# ============================================================

parser = argparse.ArgumentParser(
    description="计算并对齐个体功能连接梯度"
)

parser.add_argument(
    "--config",
    default="fcg_config.toml",
    help="TOML 配置文件路径",
)

args = parser.parse_args()


# ============================================================
# 2. 读取配置
# ============================================================

config, config_base_dir = load_config(args.config)
require_qc_passed(args.config)
figure_dpi = get_figure_dpi(config)

reference_config = config["reference"]
gradient_config = config["gradient"]
individual_config = config["individual_gradients"]
metadata_config = config["metadata"]
quality_config = config.get("quality_control", {})

reference_name = reference_config.get(
    "name",
    "reference",
)

reference_gradient_subdir = gradient_config.get(
    "output_subdir",
    "03_reference_gradient",
)

individual_output_subdir = individual_config.get(
    "output_subdir",
    "04_individual_gradients",
)

matrix_set = individual_config.get(
    "matrix_set",
    "r",
)

alignment = individual_config.get(
    "alignment",
    "procrustes",
)

save_unaligned = bool(
    individual_config.get("save_unaligned", True)
)

qc_components = int(
    individual_config.get("qc_components", 3)
)

warning_threshold = float(
    individual_config.get(
        "minimum_alignment_correlation",
        individual_config.get(
            "correlation_warning_threshold",
            0.30,
        ),
    )
)

n_components = int(
    gradient_config.get("n_components", 10)
)

approach = gradient_config.get(
    "approach",
    "dm",
)

kernel = gradient_config.get(
    "kernel",
    "normalized_angle",
)

sparsity = float(
    gradient_config.get("sparsity", 0.90)
)

negative_policy = gradient_config.get(
    "negative_policy",
    "keep",
)

random_state = int(
    gradient_config.get("random_state", 0)
)

alpha = float(
    gradient_config.get("alpha", 0.5)
)

diffusion_time = int(
    gradient_config.get("diffusion_time", 0)
)

if alignment != "procrustes":
    raise ValueError(
        "当前个体对齐流程要求 alignment='procrustes'"
    )

if qc_components < 1:
    raise ValueError("qc_components 必须至少为1")

if n_components < 1:
    raise ValueError("n_components 必须至少为1")

if not 0 <= sparsity < 1:
    raise ValueError("sparsity 必须满足 0 <= sparsity < 1")

if approach not in {"dm", "le", "pca"}:
    raise ValueError("approach 只能是 'dm'、'le' 或 'pca'")

if negative_policy not in {"zero", "keep"}:
    raise ValueError("negative_policy 只能是 'zero' 或 'keep'")

if approach == "dm" and not 0 <= alpha <= 1:
    raise ValueError("diffusion map 的 alpha 必须满足 0 <= alpha <= 1")

if approach == "dm" and diffusion_time < 0:
    raise ValueError("diffusion_time 必须为非负整数")

if not -1 <= warning_threshold <= 1:
    raise ValueError("correlation_warning_threshold 必须在 -1 和 1 之间")


# ============================================================
# 3. 读取参考梯度
# ============================================================

_, output_root = get_project_paths(
    config,
    config_base_dir,
)

selected_components = resolve_selected_components(
    config,
    output_root,
)

if selected_components != [1, 2, 3]:
    raise ValueError(
        "当前预注册流程要求预先固定G1、G2、G3"
    )

qc_components = 3

reference_gradient_dir = (
    output_root
    / reference_gradient_subdir
    / reference_name
)

reference_gradient_file = (
    reference_gradient_dir
    / f"{reference_name}_gradients.npy"
)

if not reference_gradient_file.exists():
    raise FileNotFoundError(
        f"找不到参考梯度：{reference_gradient_file}"
    )

reference_gradients = np.load(
    reference_gradient_file
)

if reference_gradients.ndim != 2:
    raise ValueError("参考梯度不是二维数组")

if not np.isfinite(reference_gradients).all():
    raise ValueError("参考梯度存在 NaN 或无穷值")

n_reference_nodes, n_reference_components = (
    reference_gradients.shape
)

if n_reference_components != n_components:
    raise ValueError(
        "配置中的 n_components 与参考梯度不一致。"
        "如果修改了参数，请重新运行第3步。"
    )

if n_components >= n_reference_nodes:
    raise ValueError("n_components 必须小于节点数量")

qc_components = min(
    qc_components,
    n_components,
)

print("参考梯度文件：")
print(reference_gradient_file)

print("参考梯度维度：", reference_gradients.shape)


# ============================================================
# 4. 读取个体 FC
# ============================================================

subject_ids, individual_matrices, matrix_files = (
    load_matrix_collection(
        config,
        config_base_dir,
        matrix_set,
    )
)

n_subjects, n_nodes, _ = individual_matrices.shape

if n_nodes != n_reference_nodes:
    raise ValueError(
        "个体 FC 节点数量与参考梯度不一致："
        f"{n_nodes} != {n_reference_nodes}"
    )

print("\n个体矩阵集合：", matrix_set)
print("被试数量：", n_subjects)
print("节点数量：", n_nodes)


# ============================================================
# 5. 读取并对齐被试信息
# ============================================================

metadata = load_metadata(
    config,
    config_base_dir,
)

subject_column = metadata_config["subject_column"]
group_column = metadata_config.get("group_column")

metadata, _, _ = align_metadata(
    metadata,
    subject_ids,
    subject_column,
    require_exact_match=quality_config.get(
        "require_exact_subject_match",
        True,
    ),
)

if group_column and group_column in metadata.columns:
    print("\n各组被试数量：")
    print(metadata[group_column].value_counts())


# ============================================================
# 6. 确定个体矩阵的数值类型
# ============================================================

source_scale = config[
    "matrices"
][matrix_set].get(
    "value_scale",
    "unknown",
)

if source_scale not in {
    "correlation",
    "fisher_z",
}:
    raise ValueError(
        "个体矩阵 value_scale 必须是 "
        "'correlation' 或 'fisher_z'"
    )

print("\n个体矩阵数值类型：", source_scale)
print("对齐方法：", alignment)
print("负连接处理：", negative_policy)


# ============================================================
# 7. 准备结果容器
# ============================================================

raw_gradients_all = np.full(
    (n_subjects, n_nodes, n_components),
    np.nan,
)

aligned_gradients_all = np.full(
    (n_subjects, n_nodes, n_components),
    np.nan,
)

eigenvalues_all = np.full(
    (n_subjects, n_components),
    np.nan,
)

reference_qc_file = selection_report_path(
    output_root,
    reference_gradient_subdir,
    reference_name,
)

reference_qc_report = json.loads(
    reference_qc_file.read_text(encoding="utf-8")
)

if reference_qc_report.get("selection_context") != gradient_selection_context(
    config
):
    raise RuntimeError(
        "第3步参考梯度质控与当前参数不一致，请重新运行第3步"
    )

if reference_qc_report.get("reference_qc", {}).get("status") != "passed":
    raise RuntimeError(
        "第3步参考梯度G1-G3质控未通过，不能计算个体梯度"
    )

# Procrustes会旋转原始梯度，因此原始特征值与对齐后的G1、G2……
# 不再严格一一对应。BrainSpace >= 0.2提供启发式对应值，单独保存并标注。
aligned_eigenvalue_proxies_all = np.full(
    (n_subjects, n_components),
    np.nan,
)

alignment_correlations = np.full(
    (n_subjects, n_components),
    np.nan,
)

relative_distances = np.full(
    n_subjects,
    np.nan,
)

negative_edge_fractions = np.full(
    n_subjects,
    np.nan,
)

off_diagonal_mask = ~np.eye(
    n_nodes,
    dtype=bool,
)


# ============================================================
# 8. 逐个计算并对齐个体梯度
# ============================================================

for subject_index, subject_id in enumerate(subject_ids):

    source_matrix = individual_matrices[
        subject_index
    ].copy()

    # 如果输入是 Fisher-Z，先转换回相关系数
    if source_scale == "fisher_z":
        subject_fc = np.tanh(source_matrix)
    else:
        subject_fc = source_matrix

    if not np.isfinite(subject_fc).all():
        raise ValueError(
            f"{subject_id} 的 FC 存在 NaN 或无穷值"
        )

    if subject_fc.min() < -1.000001 or subject_fc.max() > 1.000001:
        raise ValueError(
            f"{subject_id} 的相关系数存在超出[-1, 1]的值"
        )

    symmetry_error = np.max(
        np.abs(subject_fc - subject_fc.T)
    )

    if symmetry_error > quality_config.get(
        "symmetry_tolerance",
        1e-10,
    ):
        raise ValueError(
            f"{subject_id} 的 FC 不对称："
            f"{symmetry_error}"
        )

    subject_fc = (
        subject_fc + subject_fc.T
    ) / 2

    np.fill_diagonal(subject_fc, 0)

    negative_edge_fractions[subject_index] = (
        np.mean(
            subject_fc[off_diagonal_mask] < 0
        )
    )

    if negative_policy == "zero":
        subject_fc[subject_fc < 0] = 0

    elif negative_policy != "keep":
        raise ValueError(
            "negative_policy 只能是 'zero' 或 'keep'"
        )

    gradient_model = GradientMaps(
        n_components=n_components,
        approach=approach,
        kernel=kernel,
        alignment=alignment,
        random_state=random_state,
    )

    fit_parameters = {
        "sparsity": sparsity,
        "reference": reference_gradients,
    }

    if approach == "dm":
        fit_parameters["alpha"] = alpha
        fit_parameters["diffusion_time"] = (
            diffusion_time
        )

    gradient_model.fit(
        subject_fc,
        **fit_parameters,
    )

    raw_gradients = np.asarray(
        gradient_model.gradients_
    )

    aligned_gradients = np.asarray(
        gradient_model.aligned_
    )

    eigenvalues = np.asarray(
        gradient_model.lambdas_
    )

    aligned_eigenvalue_proxies = getattr(
        gradient_model,
        "aligned_lambdas_",
        None,
    )
    if aligned_eigenvalue_proxies is not None:
        aligned_eigenvalue_proxies = np.asarray(
            aligned_eigenvalue_proxies,
            dtype=float,
        )

    if raw_gradients.shape != (
        n_nodes,
        n_components,
    ):
        raise ValueError(
            f"{subject_id} 的原始梯度维度异常："
            f"{raw_gradients.shape}"
        )

    if aligned_gradients.shape != (
        n_nodes,
        n_components,
    ):
        raise ValueError(
            f"{subject_id} 的对齐梯度维度异常："
            f"{aligned_gradients.shape}"
        )

    if eigenvalues.shape != (n_components,):
        raise ValueError(
            f"{subject_id} 的原始特征值维度异常：{eigenvalues.shape}"
        )

    if (
        aligned_eigenvalue_proxies is not None
        and aligned_eigenvalue_proxies.shape != (n_components,)
    ):
        raise ValueError(
            f"{subject_id} 的对齐特征值代理维度异常："
            f"{aligned_eigenvalue_proxies.shape}"
        )

    raw_gradients_all[
        subject_index
    ] = raw_gradients

    aligned_gradients_all[
        subject_index
    ] = aligned_gradients

    eigenvalues_all[
        subject_index
    ] = eigenvalues

    if aligned_eigenvalue_proxies is not None:
        aligned_eigenvalue_proxies_all[
            subject_index
        ] = aligned_eigenvalue_proxies

    for component_index in range(
        n_components
    ):
        alignment_correlations[
            subject_index,
            component_index,
        ] = safe_correlation(
            aligned_gradients[
                :,
                component_index,
            ],
            reference_gradients[
                :,
                component_index,
            ],
        )

    reference_norm = np.linalg.norm(
        reference_gradients
    )

    if reference_norm > 0:
        relative_distances[
            subject_index
        ] = (
            np.linalg.norm(
                aligned_gradients
                - reference_gradients
            )
            / reference_norm
        )

    first_correlations = ", ".join(
        [
            f"G{i + 1}="
            f"{alignment_correlations[subject_index, i]:.3f}"
            for i in range(qc_components)
        ]
    )

    print(
        f"[{subject_index + 1:>3}/{n_subjects}] "
        f"{subject_id}: {first_correlations}"
    )


# ============================================================
# 9. 整体质量检查
# ============================================================

if not np.isfinite(
    aligned_gradients_all
).all():
    raise ValueError(
        "部分对齐梯度存在 NaN 或无穷值"
    )

mean_correlations = np.nanmean(
    alignment_correlations,
    axis=0,
)

minimum_correlations = np.nanmin(
    alignment_correlations,
    axis=0,
)

print("\n========== 对齐质量汇总 ==========")

for component_index in range(n_components):
    print(
        f"G{component_index + 1}: "
        f"mean r="
        f"{mean_correlations[component_index]:.4f}, "
        f"min r="
        f"{minimum_correlations[component_index]:.4f}"
    )

warning_mask = (
    ~np.isfinite(
        alignment_correlations[
            :,
            :qc_components,
        ]
    )
    |
    (
        alignment_correlations[
            :,
            :qc_components,
        ]
        < warning_threshold
    )
)

warning_locations = np.argwhere(
    warning_mask
)

if warning_locations.size > 0:
    print(
        "\n质控失败：以下被试的G1-G3与参考梯度"
        f"相关低于 {warning_threshold:.2f}："
    )

    for subject_index, component_index in (
        warning_locations
    ):
        print(
            f"  {subject_ids[subject_index]}, "
            f"G{component_index + 1}, "
            f"r={alignment_correlations[subject_index, component_index]:.4f}"
        )

else:
    print(
        "\n前"
        f"{qc_components}个梯度均未低于"
        f"最低质控阈值 {warning_threshold:.2f}。"
    )

gradient_qc_errors = []

if warning_locations.size > 0:
    gradient_qc_errors.append(
        f"{warning_locations.shape[0]}个被试-梯度的G1-G3对齐相关"
        f"低于最低阈值{warning_threshold:.2f}或不是有限值"
    )

gradient_qc_status = (
    "passed"
    if not gradient_qc_errors
    else "failed"
)


# ============================================================
# 10. 建立输出目录
# ============================================================

output_dir = (
    output_root
    / individual_output_subdir
    / reference_name
)

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 11. 保存三维数组
# ============================================================

aligned_npy = (
    output_dir
    / "individual_aligned_gradients.npy"
)

raw_npy = (
    output_dir
    / "individual_unaligned_gradients.npy"
)

unaligned_eigenvalues_npy = (
    output_dir
    / "individual_unaligned_eigenvalues.npy"
)

aligned_eigenvalue_proxies_npy = (
    output_dir
    / "individual_aligned_eigenvalue_proxies.npy"
)

np.save(
    aligned_npy,
    aligned_gradients_all,
)

np.save(
    unaligned_eigenvalues_npy,
    eigenvalues_all,
)

np.save(
    aligned_eigenvalue_proxies_npy,
    aligned_eigenvalue_proxies_all,
)

if save_unaligned:
    np.save(
        raw_npy,
        raw_gradients_all,
    )


# ============================================================
# 12. 保存被试顺序
# ============================================================

subject_order_file = (
    output_dir
    / "subject_order.csv"
)

metadata.to_csv(
    subject_order_file,
    index=False,
)


# ============================================================
# 13. 保存对齐后的长格式数据
# ============================================================

gradient_columns = [
    f"gradient_{index}"
    for index in range(1, n_components + 1)
]

aligned_frames = []
raw_frames = []

for subject_index in range(n_subjects):

    aligned_frame = pd.DataFrame(
        aligned_gradients_all[subject_index],
        columns=gradient_columns,
    )

    aligned_frame.insert(
        0,
        "node_index",
        np.arange(1, n_nodes + 1),
    )

    # 把被试信息放到每个节点前面
    for column in reversed(metadata.columns):
        aligned_frame.insert(
            0,
            column,
            metadata.iloc[subject_index][column],
        )

    aligned_frames.append(aligned_frame)

    if save_unaligned:
        raw_frame = pd.DataFrame(
            raw_gradients_all[subject_index],
            columns=gradient_columns,
        )

        raw_frame.insert(
            0,
            "node_index",
            np.arange(1, n_nodes + 1),
        )

        raw_frame.insert(
            0,
            subject_column,
            subject_ids[subject_index],
        )

        raw_frames.append(raw_frame)

aligned_long_table = pd.concat(
    aligned_frames,
    ignore_index=True,
)

aligned_long_file = (
    output_dir
    / "individual_aligned_gradients_long.csv"
)

aligned_long_table.to_csv(
    aligned_long_file,
    index=False,
)

if save_unaligned:
    raw_long_table = pd.concat(
        raw_frames,
        ignore_index=True,
    )

    raw_long_file = (
        output_dir
        / "individual_unaligned_gradients_long.csv"
    )

    raw_long_table.to_csv(
        raw_long_file,
        index=False,
)


# ============================================================
# 14. 保存被试层面的质控表
# ============================================================

qc_table = metadata.copy()

qc_table["negative_edge_fraction"] = (
    negative_edge_fractions
)

qc_table["relative_procrustes_distance"] = (
    relative_distances
)

for component_index in range(n_components):

    qc_table[
        f"alignment_correlation_G"
        f"{component_index + 1}"
    ] = alignment_correlations[
        :,
        component_index,
    ]

    qc_table[
        f"unaligned_eigenvalue_G{component_index + 1}"
    ] = eigenvalues_all[
        :,
        component_index,
    ]

    qc_table[
        f"aligned_eigenvalue_proxy_G{component_index + 1}"
    ] = aligned_eigenvalue_proxies_all[
        :,
        component_index,
    ]

qc_file = (
    output_dir
    / "individual_gradient_qc.csv"
)

qc_table.to_csv(
    qc_file,
    index=False,
)


# ============================================================
# 15. 保存分析摘要
# ============================================================

summary = {
    "reference_name": reference_name,
    "matrix_set": matrix_set,
    "source_scale": source_scale,
    "n_subjects": int(n_subjects),
    "n_nodes": int(n_nodes),
    "n_components": int(n_components),
    "alignment": alignment,
    "approach": approach,
    "kernel": kernel,
    "sparsity": float(sparsity),
    "negative_policy": negative_policy,
    "qc_components": int(qc_components),
    "minimum_alignment_correlation": float(
        warning_threshold
    ),
    "mean_alignment_correlations": (
        mean_correlations.tolist()
    ),
    "minimum_alignment_correlations": (
        minimum_correlations.tolist()
    ),
    "number_of_qc_failures": int(
        warning_locations.shape[0]
    ),
    "gradient_qc_status": gradient_qc_status,
    "gradient_qc_errors": gradient_qc_errors,
    "eigenvalue_note": (
        "unaligned eigenvalues belong to the unaligned embedding; aligned "
        "eigenvalue proxies are heuristic correspondences supplied by "
        "BrainSpace after Procrustes rotation"
    ),
    "software_versions": get_software_versions(),
}

summary_file = (
    output_dir
    / "individual_gradient_summary.json"
)

with summary_file.open(
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        summary,
        file,
        ensure_ascii=False,
        indent=2,
    )

gradient_gate_file = gradient_qc_gate_path(
    output_root,
    reference_gradient_subdir,
    reference_name,
)

gradient_gate = {
    "status": gradient_qc_status,
    "selected_components": selected_components,
    "selection_context": gradient_selection_context(config),
    "reference_qc": reference_qc_report.get("reference_qc", {}),
    "individual_alignment_qc": {
        "minimum_required_correlation": float(warning_threshold),
        "mean_alignment_correlations_G1_G3": (
            mean_correlations[:3].tolist()
        ),
        "minimum_alignment_correlations_G1_G3": (
            minimum_correlations[:3].tolist()
        ),
        "number_of_failures": int(warning_locations.shape[0]),
    },
    "errors": gradient_qc_errors,
}

gradient_gate_file.write_text(
    json.dumps(gradient_gate, ensure_ascii=False, indent=2),
    encoding="utf-8",
)


# ============================================================
# 16. 绘制对齐相关热图
# ============================================================

fig, ax = plt.subplots(
    figsize=(
        max(7, qc_components * 1.3),
        max(6, n_subjects * 0.25),
    )
)

image = ax.imshow(
    alignment_correlations[
        :,
        :qc_components,
    ],
    aspect="auto",
    cmap="viridis",
    vmin=0,
    vmax=1,
    interpolation="none",
)

ax.set_xticks(
    np.arange(qc_components)
)

ax.set_xticklabels(
    [
        f"G{index}"
        for index in range(
            1,
            qc_components + 1,
        )
    ]
)

ax.set_yticks(
    np.arange(n_subjects)
)

ax.set_yticklabels(subject_ids)

ax.set_xlabel("Gradient")
ax.set_ylabel("Subject")
ax.set_title(
    "Correlation between aligned and reference gradients"
)

colorbar = fig.colorbar(
    image,
    ax=ax,
)

colorbar.set_label("Pearson correlation")

fig.tight_layout()

correlation_heatmap = (
    output_dir
    / "alignment_correlation_heatmap.pdf"
)

save_figure_pdf_tiff(fig, correlation_heatmap, figure_dpi)

plt.close(fig)


# ============================================================
# 17. 绘制相关系数分布
# ============================================================

fig, ax = plt.subplots(
    figsize=(8, 5)
)

boxplot_data = [
    alignment_correlations[:, index]
    for index in range(qc_components)
]

ax.boxplot(
    boxplot_data,
    showmeans=True,
)

ax.axhline(
    warning_threshold,
    color="red",
    linestyle="--",
    linewidth=1,
    label="Warning threshold",
)

ax.set_xticks(
    np.arange(1, qc_components + 1)
)

ax.set_xticklabels(
    [
        f"G{index}"
        for index in range(
            1,
            qc_components + 1,
        )
    ]
)

ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("Gradient")
ax.set_ylabel("Alignment correlation")
ax.set_title("Individual gradient alignment quality")
ax.legend()

fig.tight_layout()

correlation_boxplot = (
    output_dir
    / "alignment_correlation_boxplot.pdf"
)

save_figure_pdf_tiff(fig, correlation_boxplot, figure_dpi)

plt.close(fig)


# ============================================================
# 18. 完成
# ============================================================

print("\n结果保存目录：")
print(output_dir)

print("\n主要输出：")
print(aligned_npy)
print(aligned_long_file)
print(unaligned_eigenvalues_npy)
print(aligned_eigenvalue_proxies_npy)
print(qc_file)
print(summary_file)
print(gradient_gate_file)
print(correlation_heatmap)
print(correlation_boxplot)

if save_unaligned:
    print(raw_npy)
    print(raw_long_file)

print(
    "\n第4步完成：个体梯度已计算并对齐到参考梯度。"
)

if gradient_qc_errors:
    raise RuntimeError(
        "个体G1-G3质量门禁未通过："
        + "；".join(gradient_qc_errors)
    )
