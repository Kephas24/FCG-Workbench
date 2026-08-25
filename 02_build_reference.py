import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fcg_io import (
    align_metadata,
    get_figure_dpi,
    get_project_paths,
    load_config,
    load_matrix_collection,
    load_metadata,
    require_qc_passed,
    save_figure_pdf_tiff,
)


# ============================================================
# 1. 命令行参数
# ============================================================

parser = argparse.ArgumentParser(
    description="根据配置构建群体参考功能连接矩阵"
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
metadata_config = config["metadata"]
quality_config = config.get("quality_control", {})

matrix_set = reference_config["matrix_set"]
selection = reference_config.get("selection", "all")
selected_groups = reference_config.get("groups", [])
averaging = reference_config.get(
    "averaging",
    "fisher_z",
)
reference_name = reference_config.get(
    "name",
    "reference",
)

reference_subdir = reference_config.get(
    "output_subdir",
    "02_group_reference",
)

# 防止名称中出现路径分隔符
if "/" in reference_name or "\\" in reference_name:
    raise ValueError(
        "reference.name 只能是名称，不能包含路径分隔符"
    )

print("参考矩阵名称：", reference_name)
print("输入矩阵集合：", matrix_set)
print("被试选择方式：", selection)
print("平均方法：", averaging)


# ============================================================
# 3. 读取矩阵和被试信息
# ============================================================

subject_ids, matrices, matrix_files = (
    load_matrix_collection(
        config,
        config_base_dir,
        matrix_set,
    )
)

metadata = load_metadata(
    config,
    config_base_dir,
)

subject_column = metadata_config["subject_column"]
group_column = metadata_config.get("group_column")

metadata, missing_metadata, missing_matrix = (
    align_metadata(
        metadata,
        subject_ids,
        subject_column,
        require_exact_match=quality_config.get(
            "require_exact_subject_match",
            True,
        ),
    )
)

print("\n原始矩阵维度：", matrices.shape)
print("原始被试数量：", len(subject_ids))

if group_column and group_column in metadata.columns:
    print("\n原始样本分组：")
    print(metadata[group_column].value_counts())


# ============================================================
# 4. 根据配置选择参考样本
# ============================================================

if selection == "all":
    selection_mask = np.ones(
        len(subject_ids),
        dtype=bool,
    )

elif selection == "groups":
    if not group_column:
        raise ValueError(
            "使用 groups 选择时，必须配置 group_column"
        )

    if group_column not in metadata.columns:
        raise ValueError(
            f"被试表中不存在分组列：{group_column}"
        )

    if not selected_groups:
        raise ValueError(
            "selection='groups' 时，groups 不能为空"
        )

    unknown_groups = sorted(
        set(selected_groups)
        - set(metadata[group_column].dropna().unique())
    )

    if unknown_groups:
        raise ValueError(
            f"被试表中不存在以下组：{unknown_groups}"
        )

    selection_mask = (
        metadata[group_column]
        .isin(selected_groups)
        .to_numpy()
    )

else:
    raise ValueError(
        "reference.selection 只能是 'all' 或 'groups'"
    )

selected_matrices = matrices[selection_mask]
selected_metadata = (
    metadata.loc[selection_mask]
    .reset_index(drop=True)
)

if selected_matrices.shape[0] == 0:
    raise ValueError("参考样本为空")

n_subjects, n_regions, _ = selected_matrices.shape

print("\n参考样本数量：", n_subjects)
print("节点数量：", n_regions)

if group_column and group_column in selected_metadata.columns:
    print("\n参考样本分组：")
    print(selected_metadata[group_column].value_counts())


# ============================================================
# 5. 检查输入矩阵
# ============================================================

if not np.isfinite(selected_matrices).all():
    raise ValueError("输入矩阵存在 NaN 或无穷值")

source_symmetry_error = np.max(
    np.abs(
        selected_matrices
        - selected_matrices.transpose(0, 2, 1)
    )
)

symmetry_tolerance = quality_config.get(
    "symmetry_tolerance",
    1e-10,
)

if source_symmetry_error > symmetry_tolerance:
    raise ValueError(
        f"输入矩阵不对称：{source_symmetry_error}"
    )

source_scale = config[
    "matrices"
][matrix_set].get(
    "value_scale",
    "unknown",
)

print("\n输入矩阵数值类型：", source_scale)
print("输入矩阵最大对称性误差：", source_symmetry_error)

if source_scale == "correlation":
    if selected_matrices.min() < -1.000001 or selected_matrices.max() > 1.000001:
        raise ValueError("correlation矩阵存在超出[-1, 1]的值")


# ============================================================
# 6. 构建参考 FC
# ============================================================

# 不改变原始矩阵
working_matrices = selected_matrices.copy()

# 自连接不参与平均
for matrix in working_matrices:
    np.fill_diagonal(matrix, 0)


if averaging == "fisher_z":

    if source_scale == "fisher_z":
        # 输入已经是 Fisher-Z
        mean_fisher_z = np.mean(
            working_matrices,
            axis=0,
        )

    elif source_scale == "correlation":
        # 输入为相关系数时，先转换成 Fisher-Z
        epsilon = np.finfo(float).eps

        clipped_matrices = np.clip(
            working_matrices,
            -1 + epsilon,
            1 - epsilon,
        )

        mean_fisher_z = np.mean(
            np.arctanh(clipped_matrices),
            axis=0,
        )

    else:
        raise ValueError(
            "fisher_z 平均要求 value_scale 为 "
            "'correlation' 或 'fisher_z'"
        )

    # 转回相关系数
    reference_fc = np.tanh(mean_fisher_z)


elif averaging == "arithmetic_r":

    if source_scale != "correlation":
        raise ValueError(
            "arithmetic_r 只能用于 correlation 矩阵"
        )

    reference_fc = np.mean(
        working_matrices,
        axis=0,
    )

    mean_fisher_z = None


else:
    raise ValueError(
        "reference.averaging 只能是 "
        "'fisher_z' 或 'arithmetic_r'"
    )


# 消除浮点运算造成的微小不对称
reference_fc = (
    reference_fc + reference_fc.T
) / 2

np.fill_diagonal(reference_fc, 0)


# ============================================================
# 7. 参考矩阵质量检查
# ============================================================

if not np.isfinite(reference_fc).all():
    raise ValueError("参考 FC 存在 NaN 或无穷值")

reference_symmetry_error = np.max(
    np.abs(reference_fc - reference_fc.T)
)

upper_triangle = reference_fc[
    np.triu_indices(n_regions, k=1)
]

summary = {
    "reference_name": reference_name,
    "matrix_set": matrix_set,
    "source_scale": source_scale,
    "selection": selection,
    "selected_groups": list(selected_groups),
    "averaging": averaging,
    "n_subjects": int(n_subjects),
    "n_regions": int(n_regions),
    "minimum_fc": float(reference_fc.min()),
    "maximum_fc": float(reference_fc.max()),
    "mean_edge_fc": float(upper_triangle.mean()),
    "standard_deviation_edge_fc": float(
        upper_triangle.std()
    ),
    "negative_edge_fraction": float(
        np.mean(upper_triangle < 0)
    ),
    "symmetry_error": float(
        reference_symmetry_error
    ),
}

print("\n========== 参考 FC 结果 ==========")

for key, value in summary.items():
    print(f"{key}: {value}")

if reference_symmetry_error > symmetry_tolerance:
    raise ValueError("生成的参考 FC 不对称")


# ============================================================
# 8. 建立输出目录
# ============================================================

_, output_root = get_project_paths(
    config,
    config_base_dir,
)

output_dir = (
    output_root
    / reference_subdir
    / reference_name
)

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 9. 保存数值结果
# ============================================================

reference_npy = (
    output_dir
    / f"{reference_name}_fc.npy"
)

reference_txt = (
    output_dir
    / f"{reference_name}_fc.txt"
)

subjects_csv = (
    output_dir
    / f"{reference_name}_subjects.csv"
)

summary_json = (
    output_dir
    / f"{reference_name}_summary.json"
)

np.save(reference_npy, reference_fc)

np.savetxt(
    reference_txt,
    reference_fc,
    fmt="%.10f",
    delimiter="\t",
)

selected_metadata.to_csv(
    subjects_csv,
    index=False,
)

with summary_json.open(
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        summary,
        file,
        ensure_ascii=False,
        indent=2,
    )

# 如果计算过平均 Fisher-Z，同时保存
if mean_fisher_z is not None:
    mean_z_file = (
        output_dir
        / f"{reference_name}_mean_fisher_z.npy"
    )

    np.save(
        mean_z_file,
        mean_fisher_z,
    )


# ============================================================
# 10. 绘制参考 FC 热图
# ============================================================

max_absolute_fc = np.max(
    np.abs(reference_fc)
)

if max_absolute_fc == 0:
    max_absolute_fc = 1

fig, ax = plt.subplots(
    figsize=(8, 7)
)

image = ax.imshow(
    reference_fc,
    cmap="coolwarm",
    vmin=-max_absolute_fc,
    vmax=max_absolute_fc,
    interpolation="none",
)

ax.set_title(
    f"Reference FC: {reference_name} "
    f"(n={n_subjects})"
)

ax.set_xlabel("Node")
ax.set_ylabel("Node")

colorbar = fig.colorbar(
    image,
    ax=ax,
)

colorbar.set_label(
    "Functional connectivity (r)"
)

fig.tight_layout()

heatmap_file = (
    output_dir
    / f"{reference_name}_heatmap.pdf"
)

save_figure_pdf_tiff(fig, heatmap_file, figure_dpi)

plt.close(fig)


# ============================================================
# 11. 绘制连接强度分布
# ============================================================

fig, ax = plt.subplots(
    figsize=(7, 5)
)

ax.hist(
    upper_triangle,
    bins=50,
    color="#4472C4",
    edgecolor="white",
)

ax.axvline(
    0,
    color="black",
    linestyle="--",
    linewidth=1,
)

ax.set_title(
    f"Reference FC distribution: {reference_name}"
)

ax.set_xlabel("Functional connectivity (r)")
ax.set_ylabel("Number of edges")

fig.tight_layout()

distribution_file = (
    output_dir
    / f"{reference_name}_distribution.pdf"
)

save_figure_pdf_tiff(fig, distribution_file, figure_dpi)

plt.close(fig)


# ============================================================
# 12. 完成
# ============================================================

print("\n结果保存目录：")
print(output_dir)

print("\n主要输出文件：")
print(reference_npy)
print(reference_txt)
print(subjects_csv)
print(summary_json)
print(heatmap_file)
print(distribution_file)

print("\n第2步完成：参考 FC 已成功构建。")
