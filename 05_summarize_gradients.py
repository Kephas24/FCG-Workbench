import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fcg_gradient_selection import (
    require_gradient_qc_passed,
    resolve_analysis_components,
)
from fcg_io import (
    get_figure_dpi,
    get_project_paths,
    load_config,
    require_qc_passed,
    save_figure_pdf_tiff,
)


# ============================================================
# 1. 命令行参数
# ============================================================

parser = argparse.ArgumentParser(
    description="汇总个体对齐梯度并计算被试级指标"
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
individual_config = config["individual_gradients"]
summary_config = config["summary"]
statistics_config = config["statistics"]
metadata_config = config["metadata"]

reference_name = reference_config.get(
    "name",
    "reference",
)

individual_subdir = individual_config.get(
    "output_subdir",
    "04_individual_gradients",
)

summary_subdir = summary_config.get(
    "output_subdir",
    "05_gradient_summary",
)

# ============================================================
# 3. 定位个体梯度结果
# ============================================================

_, output_root = get_project_paths(
    config,
    config_base_dir,
)

selected_components = resolve_analysis_components(config, output_root)
require_gradient_qc_passed(config, output_root)
include_global_dispersion = bool(
    statistics_config.get("include_global_dispersion", True)
)

individual_dir = (
    output_root
    / individual_subdir
    / reference_name
)

aligned_file = (
    individual_dir
    / "individual_aligned_gradients.npy"
)

subject_order_file = (
    individual_dir
    / "subject_order.csv"
)

if not aligned_file.exists():
    raise FileNotFoundError(
        f"找不到个体对齐梯度：{aligned_file}"
    )

if not subject_order_file.exists():
    raise FileNotFoundError(
        f"找不到被试顺序文件：{subject_order_file}"
    )

aligned_gradients = np.load(
    aligned_file
)

subject_metadata = pd.read_csv(
    subject_order_file
)

if aligned_gradients.ndim != 3:
    raise ValueError(
        "个体梯度必须是三维数组："
        "被试 × 节点 × 梯度"
    )

n_subjects, n_nodes, n_components = (
    aligned_gradients.shape
)

if len(subject_metadata) != n_subjects:
    raise ValueError(
        "被试信息行数与梯度被试数不一致"
    )

if max(selected_components) > n_components:
    raise ValueError(
        "选择的梯度编号超过已有梯度数量"
    )

if not np.isfinite(aligned_gradients).all():
    raise ValueError(
        "个体梯度中存在 NaN 或无穷值"
    )

# 从1开始的编号转换成Python从0开始的索引
component_indices = [
    component - 1
    for component in selected_components
]

print("个体梯度维度：", aligned_gradients.shape)
print("选用梯度：", selected_components)


# ============================================================
# 4. 获得通用分组信息
# ============================================================

subject_column = metadata_config["subject_column"]
configured_group_column = metadata_config.get(
    "group_column"
)

if subject_column not in subject_metadata.columns:
    raise ValueError(
        f"被试顺序表中不存在：{subject_column}"
    )

if (
    configured_group_column
    and configured_group_column
    in subject_metadata.columns
):
    group_column = configured_group_column

    if subject_metadata[group_column].isna().any():
        raise ValueError(
            f"分组列 {group_column} 存在缺失值"
        )

else:
    # 没有分组列时，自动将所有被试视为一组
    group_column = "_analysis_group"
    subject_metadata[group_column] = "All"

group_order = list(
    pd.unique(subject_metadata[group_column])
)

print("\n分组顺序：", group_order)
print("各组样本量：")
print(subject_metadata[group_column].value_counts())


# ============================================================
# 5. 计算被试级单梯度指标
# ============================================================

subject_metrics = subject_metadata.copy()

for component, component_index in zip(
    selected_components,
    component_indices,
):
    values = aligned_gradients[
        :,
        :,
        component_index,
    ]

    subject_metrics[
        f"G{component}_mean"
    ] = np.mean(
        values,
        axis=1,
    )

    subject_metrics[
        f"G{component}_sd"
    ] = np.std(
        values,
        axis=1,
        ddof=1,
    )

    subject_metrics[
        f"G{component}_minimum"
    ] = np.min(
        values,
        axis=1,
    )

    subject_metrics[
        f"G{component}_maximum"
    ] = np.max(
        values,
        axis=1,
    )

    subject_metrics[
        f"G{component}_range"
    ] = (
        np.max(values, axis=1)
        - np.min(values, axis=1)
    )

    percentile_95 = np.percentile(
        values,
        95,
        axis=1,
    )

    percentile_5 = np.percentile(
        values,
        5,
        axis=1,
    )

    subject_metrics[
        f"G{component}_robust_range"
    ] = percentile_95 - percentile_5


# ============================================================
# 6. 计算多梯度空间整体离散度
# ============================================================

selected_gradient_coordinates = (
    aligned_gradients[
        :,
        :,
        component_indices,
    ]
)

global_dispersions = np.full(
    n_subjects,
    np.nan,
)

mean_euclidean_dispersions = np.full(
    n_subjects,
    np.nan,
)

nodal_eccentricities = np.full(
    (n_subjects, n_nodes),
    np.nan,
)

for subject_index in range(n_subjects):

    coordinates = selected_gradient_coordinates[
        subject_index
    ]

    centroid = np.mean(
        coordinates,
        axis=0,
    )

    distances = np.linalg.norm(
        coordinates - centroid,
        axis=1,
    )

    nodal_eccentricities[subject_index] = distances

    global_dispersions[subject_index] = np.sum(
        distances ** 2
    )

    mean_euclidean_dispersions[subject_index] = np.mean(
        distances
    )

dispersion_name = "_".join(
    [
        f"G{component}"
        for component in selected_components
    ]
)

if include_global_dispersion:
    subject_metrics[
        f"{dispersion_name}_global_dispersion"
    ] = global_dispersions

    subject_metrics[
        f"{dispersion_name}_mean_euclidean_dispersion_sensitivity"
    ] = mean_euclidean_dispersions


# ============================================================
# 7. 计算每组、每节点的梯度汇总
# ============================================================

group_node_records = []

group_mean_arrays = np.full(
    (
        len(group_order),
        n_nodes,
        len(selected_components),
    ),
    np.nan,
)

for group_index, group_name in enumerate(
    group_order
):
    group_mask = (
        subject_metadata[group_column]
        == group_name
    ).to_numpy()

    group_n = int(np.sum(group_mask))

    if group_n == 0:
        continue

    for selected_index, (
        component,
        component_index,
    ) in enumerate(
        zip(
            selected_components,
            component_indices,
        )
    ):
        group_values = aligned_gradients[
            group_mask,
            :,
            component_index,
        ]

        group_mean = np.mean(
            group_values,
            axis=0,
        )

        if group_n > 1:
            group_sd = np.std(
                group_values,
                axis=0,
                ddof=1,
            )
        else:
            group_sd = np.full(
                n_nodes,
                np.nan,
            )

        group_se = (
            group_sd / np.sqrt(group_n)
        )

        group_mean_arrays[
            group_index,
            :,
            selected_index,
        ] = group_mean

        for node_index in range(n_nodes):
            group_node_records.append(
                {
                    "group": group_name,
                    "gradient": (
                        f"G{component}"
                    ),
                    "node_index": (
                        node_index + 1
                    ),
                    "n": group_n,
                    "mean": group_mean[
                        node_index
                    ],
                    "sd": group_sd[
                        node_index
                    ],
                    "se": group_se[
                        node_index
                    ],
                }
            )

group_node_summary = pd.DataFrame(
    group_node_records
)

eccentricity_group_records = []

for group_name in group_order:
    group_mask = (
        subject_metadata[group_column] == group_name
    ).to_numpy()
    group_values = nodal_eccentricities[group_mask]
    group_n = int(group_values.shape[0])
    group_mean = np.mean(group_values, axis=0)
    group_sd = (
        np.std(group_values, axis=0, ddof=1)
        if group_n > 1
        else np.full(n_nodes, np.nan)
    )
    group_se = group_sd / np.sqrt(group_n)
    for node_index in range(n_nodes):
        eccentricity_group_records.append(
            {
                "group": group_name,
                "node_index": node_index + 1,
                "n": group_n,
                "mean_nodal_eccentricity": group_mean[node_index],
                "sd_nodal_eccentricity": group_sd[node_index],
                "se_nodal_eccentricity": group_se[node_index],
            }
        )

group_node_eccentricity_summary = pd.DataFrame(
    eccentricity_group_records
)


# ============================================================
# 8. 建立输出目录
# ============================================================

output_dir = (
    output_root
    / summary_subdir
    / reference_name
)

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 9. 保存数据
# ============================================================

subject_metrics_file = (
    output_dir
    / "subject_gradient_metrics.csv"
)

group_node_file = (
    output_dir
    / "group_node_gradient_summary.csv"
)

group_mean_array_file = (
    output_dir
    / "group_mean_gradients.npy"
)

group_order_file = (
    output_dir
    / "group_order.csv"
)

nodal_eccentricity_file = (
    output_dir
    / "individual_nodal_eccentricity.npy"
)

nodal_eccentricity_long_file = (
    output_dir
    / "individual_nodal_eccentricity_long.csv"
)

group_node_eccentricity_file = (
    output_dir
    / "group_node_eccentricity_summary.csv"
)

subject_metrics.to_csv(
    subject_metrics_file,
    index=False,
)

group_node_summary.to_csv(
    group_node_file,
    index=False,
)

np.save(
    group_mean_array_file,
    group_mean_arrays,
)

np.save(
    nodal_eccentricity_file,
    nodal_eccentricities,
)

eccentricity_frames = []

for subject_index in range(n_subjects):
    frame = pd.DataFrame(
        {
            "node_index": np.arange(1, n_nodes + 1),
            "nodal_eccentricity": nodal_eccentricities[subject_index],
        }
    )
    for column in reversed(subject_metadata.columns):
        frame.insert(
            0,
            column,
            subject_metadata.iloc[subject_index][column],
        )
    eccentricity_frames.append(frame)

pd.concat(
    eccentricity_frames,
    ignore_index=True,
).to_csv(
    nodal_eccentricity_long_file,
    index=False,
)

group_node_eccentricity_summary.to_csv(
    group_node_eccentricity_file,
    index=False,
)

pd.DataFrame(
    {
        "group_index": np.arange(
            1,
            len(group_order) + 1,
        ),
        "group": group_order,
    }
).to_csv(
    group_order_file,
    index=False,
)


# ============================================================
# 10. 打印被试级指标的分组描述
# ============================================================

range_columns = [
    f"G{component}_range"
    for component in selected_components
]

dispersion_column = (
    f"{dispersion_name}_global_dispersion"
)

print("\n========== 分组描述统计 ==========")

description_columns = range_columns.copy()
if include_global_dispersion:
    description_columns.append(dispersion_column)

description = (
    subject_metrics
    .groupby(group_column)[
        description_columns
    ]
    .agg(["count", "mean", "std"])
)

print(description)


# ============================================================
# 11. 绘制各组节点梯度热图
# ============================================================

fig, axes = plt.subplots(
    len(selected_components),
    1,
    figsize=(
        max(10, n_nodes * 0.10),
        2.6 * len(selected_components),
    ),
    squeeze=False,
)

for selected_index, component in enumerate(
    selected_components
):
    ax = axes[selected_index, 0]

    image_data = group_mean_arrays[
        :,
        :,
        selected_index,
    ]

    maximum_absolute = np.nanmax(
        np.abs(image_data)
    )

    if maximum_absolute == 0:
        maximum_absolute = 1

    image = ax.imshow(
        image_data,
        aspect="auto",
        cmap="coolwarm",
        vmin=-maximum_absolute,
        vmax=maximum_absolute,
        interpolation="none",
    )

    ax.set_yticks(
        np.arange(len(group_order))
    )

    ax.set_yticklabels(
        group_order
    )

    ax.set_xlabel("Node")
    ax.set_ylabel("Group")
    ax.set_title(
        f"Group-mean Gradient {component}"
    )

    colorbar = fig.colorbar(
        image,
        ax=ax,
    )

    colorbar.set_label(
        "Mean gradient score"
    )

fig.tight_layout()

group_heatmap_file = (
    output_dir
    / "group_mean_gradient_heatmaps.pdf"
)

save_figure_pdf_tiff(fig, group_heatmap_file, figure_dpi)

plt.close(fig)


# ============================================================
# 12. 绘制梯度范围分组箱线图
# ============================================================

fig, axes = plt.subplots(
    1,
    len(selected_components),
    figsize=(
        5 * len(selected_components),
        5,
    ),
    squeeze=False,
)

random_generator = np.random.default_rng(0)

for plot_index, component in enumerate(
    selected_components
):
    ax = axes[0, plot_index]

    metric_column = (
        f"G{component}_range"
    )

    group_data = [
        subject_metrics.loc[
            subject_metrics[group_column]
            == group_name,
            metric_column,
        ].to_numpy()
        for group_name in group_order
    ]

    boxplot = ax.boxplot(
        group_data,
        patch_artist=True,
        showmeans=True,
    )

    colors = plt.cm.tab10(
        np.linspace(
            0,
            1,
            len(group_order),
        )
    )

    for patch, color in zip(
        boxplot["boxes"],
        colors,
    ):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)

    # 叠加每名被试的真实数据点
    for group_index, values in enumerate(
        group_data,
        start=1,
    ):
        jitter = random_generator.normal(
            loc=0,
            scale=0.04,
            size=len(values),
        )

        ax.scatter(
            np.full(len(values), group_index)
            + jitter,
            values,
            color="black",
            s=18,
            alpha=0.7,
            zorder=3,
        )

    ax.set_xticks(
        np.arange(
            1,
            len(group_order) + 1,
        )
    )

    ax.set_xticklabels(
        group_order,
        rotation=30,
        ha="right",
    )

    ax.set_ylabel("Gradient range")
    ax.set_title(f"G{component} range")

fig.tight_layout()

range_boxplot_file = (
    output_dir
    / "subject_gradient_range_boxplots.pdf"
)

save_figure_pdf_tiff(fig, range_boxplot_file, figure_dpi)

plt.close(fig)


# ============================================================
# 13. 保存摘要
# ============================================================

summary = {
    "reference_name": reference_name,
    "n_subjects": int(n_subjects),
    "n_nodes": int(n_nodes),
    "available_components": int(
        n_components
    ),
    "selected_components": (
        selected_components
    ),
    "include_global_dispersion": include_global_dispersion,
    "group_column": group_column,
    "group_order": [
        str(group)
        for group in group_order
    ],
    "metrics": {
        "range": (
            "maximum minus minimum "
            "gradient score across nodes"
        ),
        "robust_range": (
            "95th percentile minus "
            "5th percentile"
        ),
        "global_dispersion": (
            "sum of squared Euclidean distances of all nodes from the "
            f"subject-specific centroid in the selected {dispersion_name} space; "
            f"included={include_global_dispersion}"
        ),
        "nodal_eccentricity": (
            "Euclidean distance of each node from the subject-specific "
            f"centroid in the selected {dispersion_name} space"
        ),
        "mean_euclidean_dispersion_sensitivity": (
            "mean Euclidean node-to-centroid distance; sensitivity output, "
            "not the primary global dispersion"
        ),
    },
}

summary_file = (
    output_dir
    / "gradient_summary_settings.json"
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


# ============================================================
# 14. 完成
# ============================================================

print("\n结果保存目录：")
print(output_dir)

print("\n主要输出：")
print(subject_metrics_file)
print(group_node_file)
print(group_mean_array_file)
print(group_order_file)
print(nodal_eccentricity_file)
print(nodal_eccentricity_long_file)
print(group_node_eccentricity_file)
print(group_heatmap_file)
print(range_boxplot_file)
print(summary_file)

print(
    "\n第5步完成：梯度汇总和被试级指标已生成。"
)
