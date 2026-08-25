import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from brainspace.gradient import GradientMaps
from brainspace.gradient.kernels import compute_affinity
from scipy.linalg import orthogonal_procrustes
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from fcg_axis import orient_and_describe_reference_gradients
from fcg_gradient_selection import (
    gradient_selection_context,
    select_components_from_eigenvalues,
    selection_report_path,
)
from fcg_io import (
    get_figure_dpi,
    get_project_paths,
    get_software_versions,
    load_config,
    require_qc_passed,
    save_figure_pdf_tiff,
)


def affinity_qc(matrix, kernel_name, sparsity_value):
    """Reproduce BrainSpace affinity construction and inspect connectivity."""

    affinity = compute_affinity(
        matrix,
        kernel=kernel_name,
        sparsity=sparsity_value,
    )
    if not np.isfinite(affinity).all():
        raise ValueError("BrainSpace affinity矩阵包含NaN或无穷值")
    adjacency = (affinity + affinity.T) > 0
    np.fill_diagonal(adjacency, False)
    n_connected, labels = connected_components(
        csr_matrix(adjacency), directed=False, return_labels=True
    )
    component_sizes = np.bincount(labels).astype(int).tolist()
    return affinity, int(n_connected), component_sizes


def subspace_similarity(first, second):
    """Return the mean cosine of principal angles between two subspaces."""

    first_centered = first - np.mean(first, axis=0, keepdims=True)
    second_centered = second - np.mean(second, axis=0, keepdims=True)
    q_first, _ = np.linalg.qr(first_centered)
    q_second, _ = np.linalg.qr(second_centered)
    singular_values = np.linalg.svd(q_first.T @ q_second, compute_uv=False)
    return float(np.mean(singular_values)), singular_values.tolist()


# ============================================================
# 1. 命令行参数
# ============================================================

parser = argparse.ArgumentParser(
    description="计算群体参考功能连接梯度"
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
quality_config = config.get("quality_control", {})
summary_config = config.get("summary", {})

reference_name = reference_config.get(
    "name",
    "reference",
)

reference_subdir = reference_config.get(
    "output_subdir",
    "02_group_reference",
)

gradient_subdir = gradient_config.get(
    "output_subdir",
    "03_reference_gradient",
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

sensitivity_sparsities = [
    float(value)
    for value in gradient_config.get(
        "sensitivity_sparsities", [0.9, 0.8, 0.7]
    )
]

minimum_subspace_similarity = float(
    gradient_config.get("minimum_subspace_similarity", 0.80)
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


# ============================================================
# 3. 检查参数
# ============================================================

if not 0 <= sparsity < 1:
    raise ValueError(
        "sparsity 必须满足 0 <= sparsity < 1"
    )

if n_components < 1:
    raise ValueError(
        "n_components 必须至少为1"
    )

if negative_policy not in {"zero", "keep"}:
    raise ValueError(
        "negative_policy 只能是 'zero' 或 'keep'"
    )

if approach not in {"dm", "le", "pca"}:
    raise ValueError(
        "approach 只能是 'dm'、'le' 或 'pca'"
    )

if not sensitivity_sparsities:
    raise ValueError("sensitivity_sparsities不能为空")

if any(not 0 <= value < 1 for value in sensitivity_sparsities):
    raise ValueError("所有sensitivity_sparsities必须满足0 <= value < 1")

if not 0 <= minimum_subspace_similarity <= 1:
    raise ValueError("minimum_subspace_similarity必须位于0和1之间")

if approach == "dm" and not 0 <= alpha <= 1:
    raise ValueError(
        "diffusion map 的 alpha 必须满足 0 <= alpha <= 1"
    )

if approach == "dm" and diffusion_time < 0:
    raise ValueError(
        "diffusion_time 必须为非负整数"
    )

print("参考矩阵名称：", reference_name)
print("梯度算法：", approach)
print("相似性核：", kernel)
print("稀疏度：", sparsity)
print(
    "每个节点保留的连接比例：",
    f"{(1 - sparsity) * 100:.1f}%",
)
print("负连接处理：", negative_policy)
print("梯度数量：", n_components)
print("稀疏度敏感性检查：", sensitivity_sparsities)


# ============================================================
# 4. 定位参考 FC
# ============================================================

_, output_root = get_project_paths(
    config,
    config_base_dir,
)

reference_dir = (
    output_root
    / reference_subdir
    / reference_name
)

reference_file = (
    reference_dir
    / f"{reference_name}_fc.npy"
)

if not reference_file.exists():
    raise FileNotFoundError(
        f"找不到参考 FC：{reference_file}\n"
        "请先运行第2步。"
    )

reference_fc = np.load(reference_file)

print("\n参考 FC 文件：")
print(reference_file)

print("参考 FC 维度：", reference_fc.shape)


# ============================================================
# 5. 检查参考 FC
# ============================================================

if reference_fc.ndim != 2:
    raise ValueError("参考 FC 不是二维矩阵")

if reference_fc.shape[0] != reference_fc.shape[1]:
    raise ValueError("参考 FC 不是方阵")

if not np.isfinite(reference_fc).all():
    raise ValueError(
        "参考 FC 中存在 NaN 或无穷值"
    )

n_regions = reference_fc.shape[0]

if n_components >= n_regions:
    raise ValueError(
        "n_components 必须小于节点数量"
    )

symmetry_error = np.max(
    np.abs(reference_fc - reference_fc.T)
)

symmetry_tolerance = float(
    quality_config.get("symmetry_tolerance", 1e-10)
)

if symmetry_error > symmetry_tolerance:
    raise ValueError(
        f"参考 FC 不对称：{symmetry_error}；"
        f"容许值={symmetry_tolerance}"
    )


# ============================================================
# 6. 梯度计算前预处理
# ============================================================

gradient_input = reference_fc.copy()

# 消除可能的微小不对称
gradient_input = (
    gradient_input + gradient_input.T
) / 2

# 自连接不参与梯度计算
np.fill_diagonal(gradient_input, 0)

negative_count_before = np.sum(
    gradient_input < 0
)

if negative_policy == "zero":
    gradient_input[
        gradient_input < 0
    ] = 0

negative_count_after = np.sum(
    gradient_input < 0
)

print("\n梯度输入预处理：")
print("处理前负值数量：", negative_count_before)
print("处理后负值数量：", negative_count_after)
print("输入最小值：", gradient_input.min())
print("输入最大值：", gradient_input.max())

main_affinity, main_connected_components, main_component_sizes = affinity_qc(
    gradient_input,
    kernel,
    sparsity,
)
effective_retained_connections = int(
    n_regions * (1.0 - sparsity)
)
print("BrainSpace每行实际保留值数：", effective_retained_connections)
print("主分析affinity连通分量数：", main_connected_components)

if main_connected_components != 1:
    raise ValueError(
        "主分析affinity图不连通："
        f"连通分量={main_connected_components}, 大小={main_component_sizes}。"
        "请降低稀疏度或检查连接轮廓。"
    )


# ============================================================
# 7. 初始化 BrainSpace GradientMaps
# ============================================================

gradient_model = GradientMaps(
    n_components=n_components,
    approach=approach,
    kernel=kernel,
    alignment=None,
    random_state=random_state,
)


# ============================================================
# 8. 计算参考梯度
# ============================================================

fit_parameters = {
    "sparsity": sparsity,
}

# alpha 和 diffusion_time 仅适用于 diffusion maps
if approach == "dm":
    fit_parameters["alpha"] = alpha
    fit_parameters["diffusion_time"] = diffusion_time

gradient_model.fit(
    gradient_input,
    **fit_parameters,
)

gradients = np.asarray(
    gradient_model.gradients_
)

eigenvalues = np.asarray(
    gradient_model.lambdas_
)

print("\n梯度矩阵维度：", gradients.shape)
print("特征值数量：", eigenvalues.shape[0])

if gradients.shape != (
    n_regions,
    n_components,
):
    raise ValueError(
        "梯度结果维度与预期不一致："
        f"{gradients.shape}"
    )

if not np.isfinite(gradients).all():
    raise ValueError(
        "梯度结果存在 NaN 或无穷值"
    )

# 梯度符号本身没有数学方向。仅在图谱提供功能网络标签时，使用与
# BrainSpace经典解释相符的先验网络锚点统一G1/G2方向；绝不使用组别或统计结果。
(
    gradients,
    axis_network_table,
    axis_extreme_table,
    axis_interpretation,
) = orient_and_describe_reference_gradients(
    gradients,
    config,
    config_base_dir,
    components=(1, 2, 3),
)

print("\n========== 参考梯度轴解释质控 ==========")
print("状态：", axis_interpretation["status"])
print("符号方向：", axis_interpretation["sign_multipliers"])
for warning in axis_interpretation.get("warnings", []):
    print("警告：", warning)


# ============================================================
# 8b. 稀疏度敏感性与G1-G3子空间稳定性
# ============================================================

primary_count = 3

if n_components < primary_count:
    raise ValueError("正式流程至少需要计算G1-G3")

sensitivity_values = []

for value in [sparsity, *sensitivity_sparsities]:
    if not any(
        np.isclose(value, existing)
        for existing in sensitivity_values
    ):
        sensitivity_values.append(float(value))

sensitivity_rows = []
reference_primary = gradients[:, :primary_count]
reference_failures = []

for sensitivity_value in sensitivity_values:
    _, n_connected, component_sizes = affinity_qc(
        gradient_input,
        kernel,
        sensitivity_value,
    )

    if np.isclose(sensitivity_value, sparsity):
        sensitivity_gradients = gradients
    else:
        sensitivity_model = GradientMaps(
            n_components=n_components,
            approach=approach,
            kernel=kernel,
            alignment=None,
            random_state=random_state,
        )
        sensitivity_fit = {
            "sparsity": sensitivity_value,
        }
        if approach == "dm":
            sensitivity_fit["alpha"] = alpha
            sensitivity_fit["diffusion_time"] = diffusion_time
        sensitivity_model.fit(
            gradient_input,
            **sensitivity_fit,
        )
        sensitivity_gradients = np.asarray(
            sensitivity_model.gradients_
        )

    alternate_primary = sensitivity_gradients[:, :primary_count]
    rotation, _ = orthogonal_procrustes(
        alternate_primary,
        reference_primary,
    )
    aligned_primary = alternate_primary @ rotation
    correlations = [
        float(
            np.corrcoef(
                aligned_primary[:, index],
                reference_primary[:, index],
            )[0, 1]
        )
        for index in range(primary_count)
    ]
    mean_similarity, principal_cosines = subspace_similarity(
        reference_primary,
        alternate_primary,
    )
    sensitivity_row = {
        "sparsity": float(sensitivity_value),
        "effective_retained_values_per_row": int(
            n_regions * (1.0 - sensitivity_value)
        ),
        "n_connected_components": int(n_connected),
        "connected_component_sizes": component_sizes,
        "aligned_component_correlations": correlations,
        "mean_subspace_similarity": mean_similarity,
        "principal_angle_cosines": principal_cosines,
    }
    sensitivity_rows.append(sensitivity_row)

    if n_connected != 1:
        reference_failures.append(
            f"稀疏度{sensitivity_value:.2f}的affinity图不连通"
        )
    if mean_similarity < minimum_subspace_similarity:
        reference_failures.append(
            f"稀疏度{sensitivity_value:.2f}下G1-G3子空间相似度"
            f"{mean_similarity:.3f}低于{minimum_subspace_similarity:.3f}"
        )

print("\n========== G1-G3稀疏度稳定性质控 ==========")

for sensitivity_row in sensitivity_rows:
    corr_text = ", ".join(
        f"G{index + 1}={value:.3f}"
        for index, value in enumerate(
            sensitivity_row["aligned_component_correlations"]
        )
    )
    print(
        f"sparsity={sensitivity_row['sparsity']:.2f}, "
        f"components={sensitivity_row['n_connected_components']}, "
        f"subspace={sensitivity_row['mean_subspace_similarity']:.3f}, "
        f"{corr_text}"
    )


# ============================================================
# 9. 计算特征值相对贡献
# ============================================================

# 注意：它是当前保留梯度中特征值的相对贡献，
# 不能严格称为 PCA 意义上的解释方差。
eigenvalue_sum = eigenvalues.sum()

if eigenvalue_sum > 0:
    normalized_eigenvalues = (
        eigenvalues / eigenvalue_sum
    )
else:
    normalized_eigenvalues = np.full(
        eigenvalues.shape,
        np.nan,
    )

cumulative_normalized = np.cumsum(
    normalized_eigenvalues
)

component_selection = select_components_from_eigenvalues(
    eigenvalues,
    selection_mode=summary_config.get("selection_mode", "manual"),
    manual_components=[
        int(value) for value in summary_config.get("components", [])
    ],
)
component_selection["reference_name"] = reference_name
component_selection["n_components_computed"] = int(n_components)
component_selection["selection_context"] = gradient_selection_context(config)
component_selection["reference_qc"] = {
    "status": (
        "passed"
        if not reference_failures
        else "failed"
    ),
    "errors": reference_failures,
    "main_affinity_connected_components": main_connected_components,
    "main_affinity_component_sizes": main_component_sizes,
    "effective_retained_values_per_row": effective_retained_connections,
    "minimum_subspace_similarity": minimum_subspace_similarity,
    "sparsity_sensitivity": sensitivity_rows,
}
component_selection["axis_interpretation"] = axis_interpretation

print("\n========== 梯度特征值 ==========")

for index, (
    eigenvalue,
    normalized,
    cumulative,
) in enumerate(
    zip(
        eigenvalues,
        normalized_eigenvalues,
        cumulative_normalized,
    ),
    start=1,
):
    print(
        f"G{index}: "
        f"eigenvalue={eigenvalue:.8f}, "
        f"relative={normalized:.4f}, "
        f"cumulative={cumulative:.4f}"
    )

print("\n========== 预设梯度与质量判断 ==========")
print("选择方式：", component_selection["selection_mode"])
print("选择方法：", component_selection["method"])
print("进入后续统计：", component_selection["selected_components"])
print("判断依据：", component_selection["decision"])
for warning in component_selection.get("warnings", []):
    print("警告：", warning)


# ============================================================
# 10. 建立输出目录
# ============================================================

output_dir = (
    output_root
    / gradient_subdir
    / reference_name
)

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 11. 保存数值结果
# ============================================================

gradient_npy = (
    output_dir
    / f"{reference_name}_gradients.npy"
)

eigenvalue_npy = (
    output_dir
    / f"{reference_name}_eigenvalues.npy"
)

gradient_csv = (
    output_dir
    / f"{reference_name}_gradients.csv"
)

eigenvalue_csv = (
    output_dir
    / f"{reference_name}_eigenvalues.csv"
)

gradient_input_npy = (
    output_dir
    / f"{reference_name}_gradient_input_fc.npy"
)

summary_json = (
    output_dir
    / f"{reference_name}_gradient_summary.json"
)

component_selection_json = selection_report_path(
    output_root,
    gradient_subdir,
    reference_name,
)

component_selection_csv = (
    output_dir
    / f"{reference_name}_component_selection_candidates.csv"
)

axis_interpretation_json = (
    output_dir
    / f"{reference_name}_axis_interpretation.json"
)
axis_network_csv = (
    output_dir
    / f"{reference_name}_axis_network_means.csv"
)
axis_extreme_csv = (
    output_dir
    / f"{reference_name}_axis_extreme_nodes.csv"
)

np.save(
    gradient_npy,
    gradients,
)

np.save(
    eigenvalue_npy,
    eigenvalues,
)

np.save(
    gradient_input_npy,
    gradient_input,
)

gradient_columns = [
    f"gradient_{index}"
    for index in range(1, n_components + 1)
]

gradient_table = pd.DataFrame(
    gradients,
    columns=gradient_columns,
)

# 节点编号使用1开始，便于对应常见脑区图谱
gradient_table.insert(
    0,
    "node_index",
    np.arange(1, n_regions + 1),
)

gradient_table.to_csv(
    gradient_csv,
    index=False,
)

eigenvalue_table = pd.DataFrame(
    {
        "gradient": [
            f"G{index}"
            for index in range(
                1,
                n_components + 1,
            )
        ],
        "eigenvalue": eigenvalues,
        "normalized_eigenvalue": (
            normalized_eigenvalues
        ),
        "cumulative_normalized_eigenvalue": (
            cumulative_normalized
        ),
    }
)

eigenvalue_table.to_csv(
    eigenvalue_csv,
    index=False,
)

with component_selection_json.open("w", encoding="utf-8") as file:
    json.dump(component_selection, file, ensure_ascii=False, indent=2)

pd.DataFrame(component_selection.get("candidate_fits", [])).to_csv(
    component_selection_csv,
    index=False,
)

with axis_interpretation_json.open("w", encoding="utf-8") as file:
    json.dump(axis_interpretation, file, ensure_ascii=False, indent=2)

axis_network_table.to_csv(
    axis_network_csv,
    index=False,
    encoding="utf-8-sig",
)
axis_extreme_table.to_csv(
    axis_extreme_csv,
    index=False,
    encoding="utf-8-sig",
)

summary = {
    "reference_name": reference_name,
    "n_regions": int(n_regions),
    "n_components": int(n_components),
    "approach": approach,
    "kernel": kernel,
    "sparsity": float(sparsity),
    "retained_fraction": float(1 - sparsity),
    "effective_retained_values_per_row": int(
        effective_retained_connections
    ),
    "negative_policy": negative_policy,
    "random_state": int(random_state),
    "alpha": (
        float(alpha)
        if approach == "dm"
        else None
    ),
    "diffusion_time": (
        int(diffusion_time)
        if approach == "dm"
        else None
    ),
    "eigenvalues": eigenvalues.tolist(),
    "normalized_eigenvalues": (
        normalized_eigenvalues.tolist()
    ),
    "component_selection": component_selection,
    "reference_gradient_qc": component_selection["reference_qc"],
    "axis_interpretation": axis_interpretation,
    "software_versions": get_software_versions(),
}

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


# ============================================================
# 12. 绘制特征值图
# ============================================================

component_numbers = np.arange(
    1,
    n_components + 1,
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(11, 4.5),
)

axes[0].plot(
    component_numbers,
    eigenvalues,
    marker="o",
    color="#4472C4",
)

axes[0].set_xlabel("Gradient")
axes[0].set_ylabel("Eigenvalue")
axes[0].set_title("Gradient eigenvalues")
axes[0].set_xticks(component_numbers)

axes[1].bar(
    component_numbers,
    normalized_eigenvalues,
    color="#70AD47",
    label="Individual",
)

axes[1].plot(
    component_numbers,
    cumulative_normalized,
    marker="o",
    color="#C00000",
    label="Cumulative",
)

axes[1].set_xlabel("Gradient")
axes[1].set_ylabel(
    "Normalized eigenvalue contribution"
)

axes[1].set_title(
    "Relative contribution among retained gradients"
)

axes[1].set_xticks(component_numbers)
axes[1].legend()

fig.tight_layout()

eigenvalue_figure = (
    output_dir
    / f"{reference_name}_eigenvalues.pdf"
)

save_figure_pdf_tiff(fig, eigenvalue_figure, figure_dpi)

plt.close(fig)


# ============================================================
# 13. 绘制节点 × 梯度热图
# ============================================================

max_absolute_gradient = np.max(
    np.abs(gradients)
)

fig, ax = plt.subplots(
    figsize=(8, 8),
)

image = ax.imshow(
    gradients,
    aspect="auto",
    cmap="coolwarm",
    vmin=-max_absolute_gradient,
    vmax=max_absolute_gradient,
    interpolation="none",
)

ax.set_xlabel("Gradient")
ax.set_ylabel("Node")
ax.set_title(
    f"Reference gradients: {reference_name}"
)

ax.set_xticks(
    np.arange(n_components)
)

ax.set_xticklabels(
    [
        f"G{index}"
        for index in range(
            1,
            n_components + 1,
        )
    ]
)

colorbar = fig.colorbar(
    image,
    ax=ax,
)

colorbar.set_label("Gradient score")

fig.tight_layout()

gradient_heatmap = (
    output_dir
    / f"{reference_name}_gradient_heatmap.pdf"
)

save_figure_pdf_tiff(fig, gradient_heatmap, figure_dpi)

plt.close(fig)


# ============================================================
# 14. 绘制 G1-G2 梯度空间
# ============================================================

if n_components >= 2:
    fig, ax = plt.subplots(
        figsize=(7, 6),
    )

    scatter = ax.scatter(
        gradients[:, 0],
        gradients[:, 1],
        c=gradients[:, 0],
        cmap="coolwarm",
        s=45,
        edgecolor="black",
        linewidth=0.3,
    )

    ax.set_xlabel("Gradient 1")
    ax.set_ylabel("Gradient 2")
    ax.set_title(
        f"G1-G2 gradient space: {reference_name}"
    )

    colorbar = fig.colorbar(
        scatter,
        ax=ax,
    )

    colorbar.set_label("Gradient 1 score")

    fig.tight_layout()

    embedding_figure = (
        output_dir
        / f"{reference_name}_G1_G2.pdf"
    )

    save_figure_pdf_tiff(fig, embedding_figure, figure_dpi)

    plt.close(fig)

else:
    embedding_figure = None


# ============================================================
# 15. 完成
# ============================================================

print("\n结果保存目录：")
print(output_dir)

print("\n主要输出：")
print(gradient_npy)
print(gradient_csv)
print(eigenvalue_csv)
print(summary_json)
print(component_selection_json)
print(component_selection_csv)
print(axis_interpretation_json)
print(axis_network_csv)
print(axis_extreme_csv)
print(eigenvalue_figure)
print(gradient_heatmap)

if embedding_figure is not None:
    print(embedding_figure)

print("\n第3步完成：参考功能连接梯度已计算。")

if reference_failures:
    raise RuntimeError(
        "参考梯度G1-G3质量门禁未通过："
        + "；".join(reference_failures)
    )
