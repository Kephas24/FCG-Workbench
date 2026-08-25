from __future__ import annotations

import json
import math
import re
import shutil
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
import numpy as np
import pandas as pd

from fcg_io import save_figure_pdf_tiff


WINDOWS_FONT_DIR = Path("C:/Windows/Fonts")
SIMSUN_FILE = WINDOWS_FONT_DIR / "simsun.ttc"
TIMES_REGULAR_FILE = WINDOWS_FONT_DIR / "times.ttf"
TIMES_ITALIC_FILE = WINDOWS_FONT_DIR / "timesi.ttf"
TIMES_BOLD_FILE = WINDOWS_FONT_DIR / "timesbd.ttf"
# 146.1 mm: fits a conservative A4 dissertation text block without scaling,
# so the embedded 10.5 pt caption remains 10.5 pt after insertion.
THESIS_MAX_WIDTH_INCHES = 5.75


GROUP_ZH = {
    "HC": "健康对照组",
    "AVH": "幻听组",
    "nonAVH": "非幻听组",
}

GROUP_SHORT_ZH = {
    "HC": "健康对照",
    "AVH": "幻听",
    "nonAVH": "非幻听",
}

GROUP_COLORS = {
    "HC": "#0072B2",
    "AVH": "#D55E00",
    "nonAVH": "#009E73",
}

NETWORK_ZH = {
    "VisCent": "中央视觉网络",
    "VisPeri": "周边视觉网络",
    "SomMotA": "躯体运动网络A",
    "SomMotB": "躯体运动网络B",
    "DorsAttnA": "背侧注意网络A",
    "DorsAttnB": "背侧注意网络B",
    "SalVentAttnA": "显著性/腹侧注意网络A",
    "SalVentAttnB": "显著性/腹侧注意网络B",
    "LimbicA": "边缘网络A",
    "LimbicB": "边缘网络B",
    "ContA": "控制网络A",
    "ContB": "控制网络B",
    "ContC": "控制网络C",
    "DefaultA": "默认网络A",
    "DefaultB": "默认网络B",
    "DefaultC": "默认网络C",
    "TempPar": "颞顶网络",
}

ANATOMY_ZH = {
    "SPL": "顶上小叶",
    "PostC": "中央后回",
    "PreC": "中央前回",
    "Cent": "中央区",
    "PFCd": "背侧前额叶",
    "PFCm": "内侧前额叶",
    "PFCl": "外侧前额叶",
    "PFClv": "腹外侧前额叶",
    "PFCv": "腹侧前额叶",
    "pCunPCC": "楔前叶/后扣带",
    "PCC": "后扣带",
    "pCun": "楔前叶",
    "Rsp": "压后皮层",
    "PHC": "海马旁皮层",
    "TempOcc": "颞枕区",
    "ParOcc": "顶枕区",
    "Occ": "枕叶",
    "Temp": "颞叶",
    "TempPar": "颞顶联合区",
    "Ins": "岛叶",
    "FrOper": "额盖",
    "Cingm": "中扣带",
    "Cinga": "前扣带",
    "Cingp": "后扣带",
    "Par": "顶叶",
    "IPL": "顶下小叶",
    "STS": "上颞沟",
    "STG": "颞上回",
    "MTG": "颞中回",
    "ExStr": "纹外视觉区",
    "ExStrInf": "下部纹外视觉区",
    "ExStrSup": "上部纹外视觉区",
    "Striate": "纹状视觉皮层",
    "StriCal": "距状裂纹状皮层",
    "AntTemp": "前颞叶",
    "Aud": "听觉皮层",
    "FEF": "额眼区",
    "FrMed": "内侧额叶",
    "IPS": "顶内沟",
    "OFC": "眶额皮层",
    "PFCld": "背外侧前额叶",
    "PFCmp": "后内侧前额叶",
    "ParMed": "内侧顶叶",
    "ParOper": "顶叶盖部",
    "PrC": "中央前区",
    "PrCv": "腹侧中央前区",
    "S2": "次级躯体感觉区",
    "TempPole": "颞极",
}


def _bool_mask(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.fillna("").astype(str).str.lower().isin(
        {"true", "1", "yes", "是"}
    )


def _group_zh(value: object) -> str:
    code = str(value)
    return GROUP_ZH.get(code, code)


def _group_short_zh(value: object) -> str:
    code = str(value)
    return GROUP_SHORT_ZH.get(code, code)


def _contrast_zh(value: object) -> str:
    text = str(value)
    if " - " not in text:
        return text
    left, right = text.split(" - ", 1)
    return f"{_group_zh(left)} − {_group_zh(right)}"


def _outcome_zh(value: object) -> str:
    text = str(value)
    match = re.fullmatch(r"G(\d+)_range", text)
    if match:
        return f"G{match.group(1)}梯度范围"
    match = re.fullmatch(r"G(\d+)_robust_range", text)
    if match:
        return f"G{match.group(1)}稳健梯度范围（P95−P5）"
    if text.endswith("_global_dispersion"):
        return "全局梯度离散度"
    return text


def _anatomy_zh(value: str) -> str:
    if value in ANATOMY_ZH:
        return ANATOMY_ZH[value]
    parts = value.split("_")
    translated = [ANATOMY_ZH.get(part, part) for part in parts if part]
    return "-".join(translated) if translated else value


def chinese_region_name(row: pd.Series) -> str:
    region_name = str(row.get("region_name", "")).strip()
    hemisphere = str(row.get("hemisphere", "")).upper()
    hemisphere_zh = {"L": "左侧", "R": "右侧"}.get(hemisphere, "")
    network = str(row.get("network", "")).strip()
    network_zh = NETWORK_ZH.get(network, network)

    remainder = re.sub(r"^\d+Networks_[LR]H_", "", region_name)
    if network and remainder.startswith(f"{network}_"):
        remainder = remainder[len(network) + 1 :]
    parcel_number = ""
    if remainder.isdigit():
        anatomy_code = ""
        parcel_number = remainder
    else:
        match = re.match(r"(.+)_([0-9]+)$", remainder)
    if not remainder.isdigit() and match:
        anatomy_code, parcel_number = match.groups()
    elif not remainder.isdigit():
        anatomy_code = remainder
    anatomy_zh = _anatomy_zh(anatomy_code)

    pieces = [piece for piece in (hemisphere_zh, network_zh, anatomy_zh) if piece]
    if parcel_number:
        pieces.append(f"第{parcel_number}分区")
    if pieces:
        return "·".join(pieces)
    return region_name


def atlas_with_chinese_names(atlas: pd.DataFrame) -> pd.DataFrame:
    output = atlas.copy()
    output["hemisphere_zh"] = output.get(
        "hemisphere", pd.Series("", index=output.index)
    ).map({"L": "左", "R": "右"}).fillna("")
    output["network_zh"] = output.get(
        "network", pd.Series("", index=output.index)
    ).astype(str).map(NETWORK_ZH).fillna(
        output.get("network", pd.Series("", index=output.index)).astype(str)
    )
    output["region_name_zh"] = output.apply(chinese_region_name, axis=1)
    return output


def _merge_atlas(table: pd.DataFrame, atlas: pd.DataFrame) -> pd.DataFrame:
    atlas_columns = [column for column in atlas.columns if column != "node_index"]
    base = table.drop(
        columns=[column for column in atlas_columns if column in table.columns],
        errors="ignore",
    )
    return base.merge(atlas, on="node_index", how="left", validate="many_to_one")


def _write_csv(table: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.12g",
    )
    return path


def _save_figure(fig: plt.Figure, stem: Path, dpi: int) -> list[Path]:
    paths = save_figure_pdf_tiff(
        fig,
        stem,
        dpi,
        facecolor="white",
    )
    plt.close(fig)
    return list(paths)


def _configure_english_publication_style() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "Calibri",
                "DejaVu Sans",
            ],
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _configure_chinese_thesis_style() -> None:
    """Configure the optional Chinese dissertation figure package.

    Chinese captions use SimSun explicitly.  All Latin text and numerals in
    axes, legends, and panel titles use Times New Roman.  Mathematical symbols
    are italic only when wrapped explicitly in mathtext; units and group/ROI
    abbreviations therefore remain upright.
    """

    for font_file in (
        TIMES_REGULAR_FILE,
        TIMES_ITALIC_FILE,
        TIMES_BOLD_FILE,
        SIMSUN_FILE,
    ):
        if not font_file.exists():
            raise FileNotFoundError(f"中文毕业论文图片所需字体不存在：{font_file}")
        fontManager.addfont(str(font_file))
    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "font.size": 8.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
            "mathtext.default": "it",
        }
    )


def _caption_runs(text: str) -> list[tuple[str, str]]:
    """Split a caption into SimSun and Times New Roman text runs."""

    def is_latin(character: str) -> bool:
        return (
            character.isascii()
            and (character.isalnum() or character in " .,:;/%+−-–—=()[]")
        ) or character in "αβγδθλμσφχψωΑΒΓΔΘΛΜΣΦΧΨΩ²³"

    runs: list[tuple[str, str]] = []
    current = ""
    current_family: str | None = None
    for character in text:
        family = "times" if is_latin(character) else "simsun"
        if current_family is None or family == current_family:
            current += character
            current_family = family
        else:
            runs.append((current_family, current))
            current = character
            current_family = family
    if current:
        runs.append((current_family or "simsun", current))
    return runs


def _add_chinese_thesis_caption(
    fig: plt.Figure,
    caption: str,
    font_size_pt: float,
    y: float = 0.012,
) -> None:
    """Place a mixed-font Chinese figure caption below and centred."""

    children = []
    for family, value in _caption_runs(caption):
        font_file = TIMES_REGULAR_FILE if family == "times" else SIMSUN_FILE
        children.append(
            TextArea(
                value,
                textprops={
                    "fontproperties": FontProperties(
                        fname=str(font_file), size=float(font_size_pt)
                    ),
                    "color": "#111111",
                },
            )
        )
    packed = HPacker(children=children, align="center", pad=0, sep=0)
    artist = AnchoredOffsetbox(
        loc="lower center",
        child=packed,
        pad=0,
        borderpad=0,
        frameon=False,
        bbox_to_anchor=(0.5, y),
        bbox_transform=fig.transFigure,
    )
    fig.add_artist(artist)


def _projection_coordinates(
    table: pd.DataFrame,
    view: str,
    thesis_mode: bool = False,
) -> tuple[pd.Series, pd.Series, str, str]:
    if thesis_mode:
        axis_labels = {
            "x": r"L–R ($\mathit{x}$, mm)",
            "y": r"P–A ($\mathit{y}$, mm)",
            "z": r"I–S ($\mathit{z}$, mm)",
        }
    else:
        axis_labels = {"x": "L-R (x)", "y": "P-A (y)", "z": "I-S (z)"}
    if view == "axial":
        return table["x"], table["y"], axis_labels["x"], axis_labels["y"]
    if view == "coronal":
        return table["x"], table["z"], axis_labels["x"], axis_labels["z"]
    if view == "sagittal":
        return table["y"], table["z"], axis_labels["y"], axis_labels["z"]
    raise ValueError(f"Unknown view: {view}")


def _ordered_roi_label_layout(
    selected: pd.DataFrame,
    view: str,
    label_nodes: set[int],
) -> list[tuple[pd.Series, float, float]]:
    """Place labels in anatomical order so leader lines never cross.

    Labels are sent away from the projection midline. Within each side, points
    are sorted from superior/top to inferior/bottom, and the text offsets use
    that same order. The upper point therefore always owns the upper label.
    """

    labelled = selected.loc[
        selected["node_index"].astype(int).isin(label_nodes)
    ].copy()
    if labelled.empty:
        return []
    horizontal, vertical, _, _ = _projection_coordinates(labelled, view)
    labelled["_plot_horizontal"] = horizontal.to_numpy(dtype=float)
    labelled["_plot_vertical"] = vertical.to_numpy(dtype=float)
    labelled["_label_side"] = np.where(
        labelled["_plot_horizontal"].to_numpy(dtype=float) < 0.0,
        -1,
        1,
    )

    layout: list[tuple[pd.Series, float, float]] = []
    for side in (-1, 1):
        side_rows = labelled.loc[labelled["_label_side"] == side].sort_values(
            ["_plot_vertical", "node_index"],
            ascending=[False, True],
        )
        count = len(side_rows)
        if count == 0:
            continue
        half_span = min(32.0, 6.5 * (count - 1))
        vertical_offsets = np.linspace(half_span, -half_span, count)
        for (_, row), vertical_offset in zip(
            side_rows.iterrows(), vertical_offsets
        ):
            layout.append((row, 12.0 * side, float(vertical_offset)))
    return layout


def _draw_roi_projection(
    ax: plt.Axes,
    atlas: pd.DataFrame,
    significant: pd.DataFrame,
    view: str,
    color_by_effect: bool,
    label_nodes: set[int] | None = None,
    thesis_mode: bool = False,
) -> None:
    label_nodes = label_nodes or set()
    horizontal, vertical, xlabel, ylabel = _projection_coordinates(
        atlas, view, thesis_mode=thesis_mode
    )
    ax.scatter(
        horizontal,
        vertical,
        s=11,
        c="#D4D7DC",
        edgecolors="#FFFFFF",
        linewidths=0.2,
        zorder=1,
    )
    if not significant.empty:
        selected = _merge_atlas(significant, atlas).drop_duplicates("node_index")
        sx, sy, _, _ = _projection_coordinates(selected, view)
        if color_by_effect:
            effects = selected["adjusted_difference"].to_numpy(dtype=float)
            colors = np.where(effects >= 0, "#D55E00", "#0072B2")
        else:
            colors = np.full(len(selected), "#CC79A7")
        ax.scatter(
            sx,
            sy,
            s=43,
            c=colors,
            edgecolors="#303030",
            linewidths=0.5,
            zorder=3,
        )
        for row, x_offset, y_offset in _ordered_roi_label_layout(
            selected, view, label_nodes
        ):
            node = int(row["node_index"])
            x_value = float(row["_plot_horizontal"])
            y_value = float(row["_plot_vertical"])
            ax.annotate(
                f"ROI {node}",
                xy=(x_value, y_value),
                xytext=(x_offset, y_offset),
                textcoords="offset points",
                fontsize=5.8,
                color="#222222",
                ha="left" if x_offset > 0 else "right",
                va="center",
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#4D4D4D",
                    "linewidth": 0.45,
                    "shrinkA": 1.5,
                    "shrinkB": 3.5,
                },
                annotation_clip=False,
                zorder=5,
            )
    ax.axvline(0, color="#A8A8A8", linewidth=0.45, linestyle=":")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal", adjustable="box")
    ax.margins(x=0.08, y=0.08)


def plot_publication_roi_map(
    omnibus: pd.DataFrame,
    pairwise: pd.DataFrame,
    atlas: pd.DataFrame,
    gradient: str,
    alpha: float,
    output_stem: Path,
    dpi: int,
    thesis_caption: str | None = None,
    caption_font_size_pt: float = 10.5,
) -> list[Path]:
    thesis_mode = thesis_caption is not None
    omnibus_selected = omnibus.loc[
        omnibus["gradient"].astype(str) == gradient
    ].copy()
    pairwise_selected = pairwise.loc[
        pairwise["gradient"].astype(str) == gradient
    ].copy()
    significant_omnibus = omnibus_selected.loc[
        _bool_mask(omnibus_selected["reject_FDR"])
    ].sort_values("p_FDR_BH")
    labelled = significant_omnibus
    label_nodes = {int(node) for node in labelled["node_index"].tolist()}

    contrasts = pairwise_selected["contrast"].drop_duplicates().astype(str).tolist()
    fig = plt.figure(
        figsize=(
            THESIS_MAX_WIDTH_INCHES if thesis_mode else 8.3,
            6.95 if thesis_mode else 6.4,
        ),
        facecolor="white",
    )
    grid = fig.add_gridspec(
        2,
        3,
        left=0.065,
        right=0.985,
        top=0.955 if thesis_mode else 0.855,
        bottom=0.39 if thesis_mode else 0.245,
        wspace=0.48 if thesis_mode else 0.38,
        hspace=0.56,
    )
    view_names = {"axial": "axial", "coronal": "coronal", "sagittal": "sagittal"}
    for index, view in enumerate(("axial", "coronal", "sagittal")):
        ax = fig.add_subplot(grid[0, index])
        _draw_roi_projection(
            ax,
            atlas,
            significant_omnibus,
            view,
            color_by_effect=False,
            label_nodes=label_nodes,
            thesis_mode=thesis_mode,
        )
        ax.set_title(
            f"Omnibus group effect | {view_names[view]}\n"
            f"BH-FDR-significant ROIs: {len(significant_omnibus)}"
        )
        if significant_omnibus.empty:
            ax.text(
                0.5,
                0.5,
                "No FDR-significant ROI",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color="#555555",
                fontsize=8,
            )

    for index in range(3):
        ax = fig.add_subplot(grid[1, index])
        if index < len(contrasts):
            contrast = contrasts[index]
            selected = pairwise_selected.loc[
                pairwise_selected["contrast"].astype(str) == contrast
            ]
            significant = selected.loc[_bool_mask(selected["reject_Holm"])]
            _draw_roi_projection(
                ax,
                atlas,
                significant,
                "axial",
                color_by_effect=True,
                label_nodes={
                    int(node) for node in significant["node_index"].tolist()
                },
                thesis_mode=thesis_mode,
            )
            ax.set_title(
                f"{contrast}\nProtected Holm-significant ROIs: {len(significant)}"
            )
            if significant.empty:
                ax.text(
                    0.5,
                    0.5,
                    "No Holm-significant ROI",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color="#555555",
                    fontsize=8,
                )
        else:
            ax.axis("off")

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#D4D7DC",
               markeredgecolor="white", markersize=5.5, label="Not significant after correction"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#CC79A7",
               markeredgecolor="#303030", markersize=6, label="Omnibus FDR significant"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#D55E00",
               markeredgecolor="#303030", markersize=6, label="Post hoc: group A > group B"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#0072B2",
               markeredgecolor="#303030", markersize=6, label="Post hoc: group A < group B"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.19 if thesis_mode else 0.105),
        ncol=2 if thesis_mode else 4,
        frameon=False,
    )
    if not labelled.empty:
        labelled_atlas = _merge_atlas(labelled, atlas).drop_duplicates("node_index")
        label_text = "; ".join(
            f"ROI {int(row.node_index)}, {row.region_name}"
            for row in labelled_atlas.itertuples()
        )
        fig.text(
            0.05 if thesis_mode else 0.065,
            0.06 if thesis_mode else 0.022,
            textwrap.fill(
                f"ROI labels: {label_text}",
                width=82 if thesis_mode else 145,
            ),
            ha="left",
            va="bottom",
            fontsize=6.4,
        )
    if thesis_mode:
        fig.text(
            0.5,
            0.285,
            "Omnibus: BH-FDR across 400 ROIs within gradient;\n"
            f"post hoc: Holm within omnibus-positive ROIs; "
            rf"$\alpha$={alpha:g}",
            ha="center",
            va="center",
            fontsize=7.2,
            color="#555555",
        )
        _add_chinese_thesis_caption(
            fig, thesis_caption, caption_font_size_pt
        )
    else:
        fig.suptitle(
            f"{gradient} regional gradient scores: corrected significant ROIs",
            fontsize=10.2,
            fontweight="bold",
            y=0.985,
        )
        fig.text(
            0.5,
            0.945,
            "Omnibus: BH-FDR across 400 ROIs within gradient; "
            f"post hoc: Holm within omnibus-positive ROIs; alpha={alpha:g}",
            ha="center",
            va="top",
            fontsize=6.2,
            color="#555555",
        )
    return _save_figure(fig, output_stem, dpi)


def _add_significance_bracket(
    ax: plt.Axes,
    left: float,
    right: float,
    height: float,
    step: float,
    label: str,
) -> None:
    ax.plot(
        [left, left, right, right],
        [height, height + step * 0.25, height + step * 0.25, height],
        color="#333333",
        linewidth=0.75,
        clip_on=False,
    )
    ax.text(
        (left + right) / 2,
        height + step * 0.32,
        label,
        ha="center",
        va="bottom",
        fontsize=6.2,
    )


def _box_and_points(
    ax: plt.Axes,
    data: pd.DataFrame,
    value_column: str,
    group_order: list[str],
) -> None:
    values_by_group = [
        data.loc[data["group"].astype(str) == group, value_column].to_numpy(float)
        for group in group_order
    ]
    boxes = ax.boxplot(
        values_by_group,
        positions=np.arange(len(group_order)),
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#202020", "linewidth": 1.1},
        whiskerprops={"color": "#555555", "linewidth": 0.8},
        capprops={"color": "#555555", "linewidth": 0.8},
        boxprops={"edgecolor": "#555555", "linewidth": 0.8},
    )
    for group, patch in zip(group_order, boxes["boxes"]):
        patch.set_facecolor(GROUP_COLORS.get(group, "#999999"))
        patch.set_alpha(0.22)
    for position, (group, values) in enumerate(zip(group_order, values_by_group)):
        # A deterministic low-discrepancy offset prevents overlapping points
        # without introducing simulated/random values into a scientific plot.
        sequence = np.arange(len(values), dtype=float)
        jitter = (((sequence * 0.6180339887498949) % 1.0) - 0.5) * 0.20
        ax.scatter(
            np.full(len(values), position) + jitter,
            values,
            s=24,
            c=GROUP_COLORS.get(group, "#777777"),
            edgecolors="white",
            linewidths=0.45,
            alpha=0.9,
            zorder=3,
        )
    ax.set_xticks(np.arange(len(group_order)))
    ax.set_xticklabels(group_order)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_significant_roi_distributions(
    individual: pd.DataFrame,
    omnibus: pd.DataFrame,
    pairwise: pd.DataFrame,
    atlas: pd.DataFrame,
    gradient: str,
    output_stem: Path,
    dpi: int,
    thesis_caption: str | None = None,
    caption_font_size_pt: float = 10.5,
) -> list[Path]:
    thesis_mode = thesis_caption is not None
    positive = omnibus.loc[
        (omnibus["gradient"].astype(str) == gradient)
        & _bool_mask(omnibus["reject_FDR"])
    ].sort_values("p_FDR_BH")
    if positive.empty:
        return []
    value_column = f"gradient_{gradient[1:]}"
    if value_column not in individual.columns:
        return []
    group_order = individual["group"].drop_duplicates().astype(str).tolist()
    n_panels = len(positive)
    n_columns = min(3, n_panels)
    n_rows = math.ceil(n_panels / n_columns)
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(
            2.55 * n_columns,
            (3.15 if thesis_mode else 2.85) * n_rows,
        ),
        squeeze=False,
    )
    atlas_lookup = atlas.set_index("node_index")
    for panel_index, (_, omnibus_row) in enumerate(positive.iterrows()):
        ax = axes.flat[panel_index]
        node = int(omnibus_row["node_index"])
        selected = individual.loc[individual["node_index"].astype(int) == node]
        _box_and_points(ax, selected, value_column, group_order)
        region_name = str(atlas_lookup.loc[node, "region_name"])
        q_label = (
            rf"omnibus FDR $q$={float(omnibus_row['p_FDR_BH']):.3g}"
            if thesis_mode
            else f"omnibus FDR q={float(omnibus_row['p_FDR_BH']):.3g}"
        )
        ax.set_title(f"{region_name}\nROI {node} | {q_label}")
        ax.set_ylabel(f"Aligned {gradient} gradient score")

        significant_pairwise = pairwise.loc[
            (pairwise["gradient"].astype(str) == gradient)
            & (pairwise["node_index"].astype(int) == node)
            & _bool_mask(pairwise["reject_Holm"])
        ]
        all_values = selected[value_column].to_numpy(float)
        value_range = max(float(np.ptp(all_values)), np.finfo(float).eps)
        base_height = float(np.max(all_values)) + value_range * 0.08
        step = value_range * 0.13
        position = {group: index for index, group in enumerate(group_order)}
        for bracket_index, (_, row) in enumerate(significant_pairwise.iterrows()):
            left = position.get(str(row["group_a"]))
            right = position.get(str(row["group_b"]))
            if left is None or right is None:
                continue
            _add_significance_bracket(
                ax,
                left,
                right,
                base_height + bracket_index * step,
                step,
                (
                    rf"Holm $P$={float(row['p_Holm']):.3g}"
                    if thesis_mode
                    else f"Holm P={float(row['p_Holm']):.3g}"
                ),
            )
        if not significant_pairwise.empty:
            ax.set_ylim(
                float(np.min(all_values)) - value_range * 0.08,
                base_height + (len(significant_pairwise) + 0.6) * step,
            )
    for panel_index in range(n_panels, n_rows * n_columns):
        axes.flat[panel_index].axis("off")
    if thesis_mode:
        fig.text(
            0.5,
            0.065,
            "Points represent independent participants; boxes show the interquartile "
            "range and median; inference uses the covariate-adjusted HC3 GLM.",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#555555",
        )
        _add_chinese_thesis_caption(
            fig, thesis_caption, caption_font_size_pt
        )
        fig.tight_layout(rect=(0, 0.11, 1, 0.985))
    else:
        fig.suptitle(
            f"Individual distributions at {gradient} FDR-significant ROIs",
            fontsize=11,
            fontweight="bold",
            y=0.995,
        )
        fig.text(
            0.99,
            0.01,
            "Points represent independent participants; boxes show the interquartile range "
            "and median; inference uses the covariate-adjusted HC3 GLM.",
            ha="right",
            va="bottom",
            fontsize=6.2,
            color="#555555",
        )
        fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    return _save_figure(fig, output_stem, dpi)


def plot_gradient_range_publication(
    subject_metrics: pd.DataFrame,
    omnibus: pd.DataFrame,
    pairwise: pd.DataFrame,
    output_stem: Path,
    dpi: int,
    thesis_caption: str | None = None,
    caption_font_size_pt: float = 10.5,
) -> list[Path]:
    thesis_mode = thesis_caption is not None
    outcomes = [
        outcome
        for outcome in omnibus["outcome"].astype(str).tolist()
        if outcome in subject_metrics.columns
    ]
    if not outcomes:
        return []
    group_order = subject_metrics["group"].drop_duplicates().astype(str).tolist()
    fig, axes = plt.subplots(
        1,
        len(outcomes),
        figsize=(
            min(2.45 * len(outcomes), THESIS_MAX_WIDTH_INCHES)
            if thesis_mode
            else 2.45 * len(outcomes),
            3.8 if thesis_mode else 3.25,
        ),
        squeeze=False,
    )
    for index, outcome in enumerate(outcomes):
        ax = axes[0, index]
        _box_and_points(ax, subject_metrics, outcome, group_order)
        result = omnibus.loc[omnibus["outcome"].astype(str) == outcome].iloc[0]
        adjusted_p = float(result.get("p_adjusted", result.get("q_FDR_BH", np.nan)))
        correction = str(result.get("correction_method", "adjusted"))
        outcome_label = outcome.replace("_robust_range", " robust range").replace(
            "_range", " range"
        )
        if thesis_mode:
            statistic = (
                rf"$F$({int(float(result['df_numerator']))},"
                rf"{int(float(result['df_denominator']))})="
                rf"{float(result['F_HC3']):.2f}, {correction} $P$={adjusted_p:.3g}"
            )
        else:
            statistic = (
                f"F({int(float(result['df_numerator']))},"
                f"{int(float(result['df_denominator']))})="
                f"{float(result['F_HC3']):.2f}, {correction} P={adjusted_p:.3g}"
            )
        ax.set_title(f"{outcome_label}\n{statistic}")
        ax.set_ylabel("Gradient range (maximum - minimum)")
        significant_pairwise = pairwise.loc[
            (pairwise["outcome"].astype(str) == outcome)
            & _bool_mask(pairwise["reject_Holm"])
        ]
        values = subject_metrics[outcome].to_numpy(float)
        value_range = max(float(np.ptp(values)), np.finfo(float).eps)
        base_height = float(np.max(values)) + value_range * 0.08
        step = value_range * 0.13
        position = {group: group_index for group_index, group in enumerate(group_order)}
        for bracket_index, (_, row) in enumerate(significant_pairwise.iterrows()):
            left = position.get(str(row["group_a"]))
            right = position.get(str(row["group_b"]))
            if left is None or right is None:
                continue
            _add_significance_bracket(
                ax,
                left,
                right,
                base_height + bracket_index * step,
                step,
                (
                    rf"Holm $P$={float(row['p_Holm']):.3g}"
                    if thesis_mode
                    else f"Holm P={float(row['p_Holm']):.3g}"
                ),
            )
        if not significant_pairwise.empty:
            ax.set_ylim(
                float(np.min(values)) - value_range * 0.08,
                base_height + (len(significant_pairwise) + 0.6) * step,
            )
        if (
            not thesis_mode
            and not _bool_mask(
                pd.Series([result.get("reject_adjusted", False)])
            ).iloc[0]
        ):
            ax.text(
                0.98,
                0.02,
                "Not significant after omnibus correction",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=6.2,
                color="#666666",
            )
    if thesis_mode:
        fig.text(
            0.5,
            0.065,
            "Points represent independent participants; boxes show the interquartile "
            "range and median; inference uses the covariate-adjusted HC3 GLM.",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#555555",
        )
        _add_chinese_thesis_caption(
            fig, thesis_caption, caption_font_size_pt
        )
        fig.tight_layout(rect=(0, 0.115, 1, 0.985))
    else:
        fig.suptitle(
            "Group comparisons of participant-level gradient range",
            fontsize=11,
            fontweight="bold",
            y=0.995,
        )
        fig.text(
            0.99,
            0.01,
            "Points represent independent participants; boxes show the interquartile range "
            "and median; inference uses the covariate-adjusted HC3 GLM.",
            ha="right",
            va="bottom",
            fontsize=6.2,
            color="#555555",
        )
        fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    return _save_figure(fig, output_stem, dpi)


def _scatter_thesis_projection(
    ax: plt.Axes,
    atlas: pd.DataFrame,
    values: np.ndarray,
    view: str,
    vmin: float,
    vmax: float,
):
    horizontal, vertical, xlabel, ylabel = _projection_coordinates(
        atlas, view, thesis_mode=True
    )
    scatter = ax.scatter(
        horizontal,
        vertical,
        c=np.asarray(values, dtype=float),
        s=20,
        cmap="PuOr_r",
        vmin=vmin,
        vmax=vmax,
        edgecolors="#222222",
        linewidths=0.22,
    )
    ax.axvline(0, color="#999999", linewidth=0.45, linestyle=":")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal", adjustable="box")
    ax.margins(x=0.06, y=0.06)
    return scatter


def plot_reference_gradients_thesis(
    reference: pd.DataFrame,
    atlas: pd.DataFrame,
    components: list[int],
    output_stem: Path,
    dpi: int,
    caption: str,
    caption_font_size_pt: float,
) -> list[Path]:
    views = ["axial", "coronal", "sagittal"]
    fig, axes = plt.subplots(
        len(components),
        len(views),
        figsize=(
            THESIS_MAX_WIDTH_INCHES,
            2.35 * len(components) + 0.5,
        ),
        squeeze=False,
    )
    for row_index, component in enumerate(components):
        values = reference[f"gradient_{component}"].to_numpy(dtype=float)
        limit = max(float(np.max(np.abs(values))), np.finfo(float).eps)
        for column_index, view in enumerate(views):
            scatter = _scatter_thesis_projection(
                axes[row_index, column_index],
                atlas,
                values,
                view,
                -limit,
                limit,
            )
            axes[row_index, column_index].set_title(f"G{component} | {view}")
        colorbar = fig.colorbar(
            scatter, ax=axes[row_index, :], fraction=0.022, pad=0.02
        )
        colorbar.set_label("Gradient score")
    _add_chinese_thesis_caption(fig, caption, caption_font_size_pt)
    fig.subplots_adjust(
        left=0.07,
        right=0.93,
        top=0.975,
        bottom=0.075,
        wspace=0.32,
        hspace=0.38,
    )
    return _save_figure(fig, output_stem, dpi)


def plot_group_gradients_thesis(
    group_summary: pd.DataFrame,
    atlas: pd.DataFrame,
    components: list[int],
    output_stem: Path,
    dpi: int,
    caption: str,
    caption_font_size_pt: float,
) -> list[Path]:
    groups = group_summary["group"].drop_duplicates().astype(str).tolist()
    maximum = max(
        float(group_summary["mean"].abs().max()), np.finfo(float).eps
    )
    fig, axes = plt.subplots(
        len(groups),
        len(components),
        figsize=(
            THESIS_MAX_WIDTH_INCHES,
            2.35 * len(groups) + 0.5,
        ),
        squeeze=False,
    )
    for row_index, group in enumerate(groups):
        for column_index, component in enumerate(components):
            selected = group_summary.loc[
                (group_summary["group"].astype(str) == group)
                & (group_summary["gradient"].astype(str) == f"G{component}")
            ].sort_values("node_index")
            if len(selected) != len(atlas):
                raise ValueError(f"{group} G{component}的节点数不完整")
            scatter = _scatter_thesis_projection(
                axes[row_index, column_index],
                atlas,
                selected["mean"].to_numpy(dtype=float),
                "axial",
                -maximum,
                maximum,
            )
            axes[row_index, column_index].set_title(f"{group} | G{component}")
    colorbar = fig.colorbar(
        scatter, ax=axes.ravel().tolist(), fraction=0.022, pad=0.02
    )
    colorbar.set_label("Mean aligned gradient score")
    _add_chinese_thesis_caption(fig, caption, caption_font_size_pt)
    fig.subplots_adjust(
        left=0.075,
        right=0.92,
        top=0.975,
        bottom=0.075,
        wspace=0.34,
        hspace=0.4,
    )
    return _save_figure(fig, output_stem, dpi)


def _reference_table(reference: pd.DataFrame, atlas: pd.DataFrame) -> pd.DataFrame:
    return _merge_atlas(reference, atlas)


def _individual_g1_table(individual: pd.DataFrame, atlas: pd.DataFrame) -> pd.DataFrame:
    annotated = _merge_atlas(individual, atlas)
    columns = [
        "subject_id",
        "group",
        "id_block_not_group",
        "age",
        "sex",
        "mean_fd_power",
        "node_index",
        "region_name",
        "region_description",
        "abbreviation",
        "hemisphere",
        "network",
        "source_atlas",
        "x",
        "y",
        "z",
        "gradient_1",
    ]
    return annotated.loc[:, [column for column in columns if column in annotated.columns]]


def _regional_omnibus_table(
    table: pd.DataFrame, atlas: pd.DataFrame
) -> pd.DataFrame:
    return _merge_atlas(table, atlas)


def _regional_pairwise_table(
    table: pd.DataFrame, atlas: pd.DataFrame
) -> pd.DataFrame:
    return _merge_atlas(table, atlas)


def _global_omnibus_table(table: pd.DataFrame) -> pd.DataFrame:
    return table.copy()


def _global_pairwise_table(table: pd.DataFrame) -> pd.DataFrame:
    return table.copy()


def create_chinese_paper_package(
    config: dict,
    output_root: Path,
    reference_name: str,
    components: list[int],
    atlas: pd.DataFrame,
    reference: pd.DataFrame,
    statistical_tables: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    output_dir: Path,
    alpha: float,
    dpi: int,
) -> dict:
    reporting = config.get("reporting", {})
    if not bool(reporting.get("create_chinese_paper_package", True)):
        return {"enabled": False}

    _configure_english_publication_style()
    paper_dir = output_dir / "中文论文结果"
    table_dir = paper_dir / "表格"
    figure_dir = paper_dir / "图片"
    # This directory is owned entirely by this reporting step. Rebuild it so a
    # rerun can never mix current tables with stale figures from an older run.
    if paper_dir.exists():
        shutil.rmtree(paper_dir)
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    atlas_for_report = atlas.copy()
    written_tables: list[Path] = []
    written_figures: list[Path] = []

    written_tables.append(
        _write_csv(
            _reference_table(reference, atlas_for_report),
            table_dir / "01_参考空间梯度值_解剖标注.csv",
        )
    )

    individual_dir = (
        output_root
        / str(
            config.get("individual_gradients", {}).get(
                "output_subdir", "04_individual_gradients"
            )
        )
        / reference_name
    )
    individual_file = individual_dir / "individual_aligned_gradients_long.csv"
    individual = pd.read_csv(individual_file)
    written_tables.append(
        _write_csv(
            _individual_g1_table(individual, atlas_for_report),
            table_dir / "02_每名被试每个脑区_G1主梯度值.csv",
        )
    )

    regional_omnibus = pd.DataFrame()
    regional_pairwise = pd.DataFrame()
    if "regional_gradient_scores" in statistical_tables:
        regional_omnibus, regional_pairwise = statistical_tables[
            "regional_gradient_scores"
        ]
        g1_omnibus = regional_omnibus.loc[
            regional_omnibus["gradient"].astype(str) == "G1"
        ]
        g1_positive = g1_omnibus.loc[_bool_mask(g1_omnibus["reject_FDR"])]
        g1_pairwise = regional_pairwise.loc[
            regional_pairwise["gradient"].astype(str) == "G1"
        ]
        g1_protected = g1_pairwise.loc[_bool_mask(g1_pairwise["posthoc_tested"])]
        g1_significant = g1_pairwise.loc[_bool_mask(g1_pairwise["reject_Holm"])]

        written_tables.extend(
            [
                _write_csv(
                    _regional_omnibus_table(g1_positive, atlas_for_report),
                    table_dir / "03_G1主梯度_FDR阳性脑区.csv",
                ),
                _write_csv(
                    _regional_pairwise_table(g1_protected, atlas_for_report),
                    table_dir / "04_G1主梯度_阳性脑区保护性事后比较.csv",
                ),
            ]
        )
        paper_positive = _regional_pairwise_table(
            g1_significant, atlas_for_report
        )
        if not paper_positive.empty:
            omnibus_lookup = _regional_omnibus_table(
                g1_positive, atlas_for_report
            )[
                [
                    "gradient",
                    "node_index",
                    "F_HC3",
                    "df_numerator",
                    "df_denominator",
                    "p_value_HC3",
                    "p_FDR_BH",
                    "partial_R_squared_OLS",
                ]
            ].rename(
                columns={
                    "F_HC3": "omnibus_F_HC3",
                    "df_numerator": "omnibus_df_numerator",
                    "df_denominator": "omnibus_df_denominator",
                    "p_value_HC3": "omnibus_p_value_HC3",
                    "p_FDR_BH": "omnibus_p_FDR_BH",
                    "partial_R_squared_OLS": "omnibus_partial_R_squared_OLS",
                }
            )
            paper_positive = paper_positive.merge(
                omnibus_lookup,
                on=["gradient", "node_index"],
                how="left",
                validate="many_to_one",
            )
        written_tables.append(
            _write_csv(
                paper_positive,
                table_dir / "05_G1主梯度_论文阳性结果表_解剖标注.csv",
            )
        )

        for component in components:
            gradient = f"G{component}"
            written_figures.extend(
                plot_publication_roi_map(
                    regional_omnibus,
                    regional_pairwise,
                    atlas_for_report,
                    gradient,
                    alpha,
                    figure_dir / f"02_{gradient}_区域梯度值_FDR阳性ROI脑图",
                    dpi,
                )
            )
        written_figures.extend(
            plot_significant_roi_distributions(
                individual,
                regional_omnibus,
                regional_pairwise,
                atlas_for_report,
                "G1",
                figure_dir / "03_G1主梯度_阳性ROI个体分布图",
                dpi,
            )
        )

    global_dir = (
        output_root
        / str(config.get("statistics", {}).get("output_subdir", "06_global_statistics"))
        / reference_name
    )
    global_omnibus_file = global_dir / "global_metric_omnibus_tests.csv"
    global_pairwise_file = global_dir / "global_metric_pairwise_tests.csv"
    global_omnibus = pd.read_csv(global_omnibus_file)
    global_pairwise = pd.read_csv(global_pairwise_file)
    written_tables.extend(
        [
            _write_csv(
                _global_omnibus_table(global_omnibus),
                table_dir / "06_梯度范围_总体组间检验.csv",
            ),
            _write_csv(
                _global_pairwise_table(global_pairwise),
                table_dir / "07_梯度范围_全部两两比较_含95CI.csv",
            ),
            _write_csv(
                _global_pairwise_table(
                    global_pairwise.loc[_bool_mask(global_pairwise["reject_Holm"])]
                ),
                table_dir / "08_梯度范围_显著保护性事后比较.csv",
            ),
        ]
    )

    summary_dir = (
        output_root
        / str(config.get("summary", {}).get("output_subdir", "05_gradient_summary"))
        / reference_name
    )
    subject_metrics = pd.read_csv(summary_dir / "subject_gradient_metrics.csv")
    written_figures.extend(
        plot_gradient_range_publication(
            subject_metrics,
            global_omnibus,
            global_pairwise,
            figure_dir / "04_梯度范围_组间比较论文图",
            dpi,
        )
    )

    original_figure_dir = output_dir / "figures"
    for suffix in (".pdf", ".tiff"):
        source = original_figure_dir / f"reference_gradients_spatial_maps{suffix}"
        if source.exists():
            destination = figure_dir / f"01_参考空间梯度图{suffix}"
            shutil.copy2(source, destination)
            written_figures.append(destination)

    g1_positive_count = 0
    g1_posthoc_count = 0
    if not regional_omnibus.empty:
        g1_positive_count = int(
            _bool_mask(
                regional_omnibus.loc[
                    regional_omnibus["gradient"].astype(str) == "G1", "reject_FDR"
                ]
            ).sum()
        )
        g1_posthoc_count = int(
            _bool_mask(
                regional_pairwise.loc[
                    regional_pairwise["gradient"].astype(str) == "G1", "reject_Holm"
                ]
            ).sum()
        )
    range_positive_count = int(_bool_mask(global_omnibus["reject_adjusted"]).sum())

    index_text = f"""FCG中文论文结果索引
===================

本文件夹由第08步自动生成。为便于查找，目录名、文件名和本索引使用中文；CSV表头、表内取值及所有图片内部文字均保留英文。原始英文结果仍保留在第03–08步目录中，供程序复现。

本次结果摘要
------------
G1主梯度FDR阳性ROI数量：{g1_positive_count}
G1主梯度保护性Holm阳性比较数量：{g1_posthoc_count}
梯度范围总体校正后阳性结局数量：{range_positive_count}

优先查看的表格
--------------
01_参考空间梯度值_解剖标注.csv：参考模板中每个ROI的G1-Gk梯度坐标，字段与解剖标签保持英文。
02_每名被试每个脑区_G1主梯度值.csv：每名被试、每个ROI的对齐后G1值，是ROI统计的底层数据。
03_G1主梯度_FDR阳性脑区.csv：G1总体组效应通过BH-FDR的脑区。
04_G1主梯度_阳性脑区保护性事后比较.csv：总体FDR阳性脑区内的全部计划组间比较。
05_G1主梯度_论文阳性结果表_解剖标注.csv：仅保留Holm显著比较，并合并总体F、q、效应量、95%CI和解剖信息，最适合论文主表。
06_梯度范围_总体组间检验.csv：G1-G3 range等被试级结局的总体HC3 GLM及多重校正。
07_梯度范围_全部两两比较_含95CI.csv：全部组间效应、95%CI和原始P值；只有通过总体门控的比较才具有正式推断意义。
08_梯度范围_显著保护性事后比较.csv：仅保留正式Holm阳性比较；空表表示没有阳性结果。

优先查看的图片
--------------
全部图片均成对输出为同名PDF和TIFF；PDF用于矢量排版，TIFF为{dpi} dpi无损LZW版本，不生成PNG。
01_参考空间梯度图：保持软件原有绘图，不改变其数值和版式。
02_G1/G2/G3_区域梯度值_FDR阳性ROI脑图：图内保持英文；全部ROI为灰色，校正后阳性ROI高亮；橙色表示group A高于group B，蓝色表示group A低于group B。脑图不再使用圆圈内数字；每个视图和每个事后比较面板中的所有阳性圆点均使用ROI编号与细引线标注。标签按当前视图的真实上下顺序排列，同侧引线不得交叉；完整Schaefer名称列在图下方。
03_G1主梯度_阳性ROI个体分布图：显示每名独立被试的数据点，并标注总体q值和显著Holm P值。
04_梯度范围_组间比较论文图：显示每名被试、箱线分布和总体校正P值；若存在保护性事后阳性比较，将自动添加Holm显著性括号。

重要说明
--------
1. 中文只用于目录名、文件名和本索引；论文表格字段、Schaefer脑区编码及图片内部文字均为英文。
2. 灰色ROI不代表效应为零，只代表没有通过当前多重比较校正。
3. 未阈值化效应图只能用于描述，不能替代FDR总体门控和Holm保护性事后比较。
4. 梯度范围是被试级全局标量，不具有单一脑区坐标，因此采用个体分布和调整效应图，而不伪装成脑空间图。
"""
    index_file = paper_dir / "00_中文论文结果索引_请先看.txt"
    index_file.write_text(index_text, encoding="utf-8-sig")

    manifest = {
        "enabled": True,
        "language": "en",
        "content_language": "en",
        "filename_language": "zh_CN",
        "paper_directory": str(paper_dir),
        "tables": [str(path) for path in written_tables],
        "figures": [str(path) for path in written_figures],
        "summary": {
            "g1_fdr_positive_rois": g1_positive_count,
            "g1_holm_significant_comparisons": g1_posthoc_count,
            "global_adjusted_positive_outcomes": range_positive_count,
        },
        "interpretation_guardrails": {
            "gray_rois": "not significant after the configured correction; not zero effect",
            "range_map": "subject-level scalar shown as distributions, not as a brain map",
            "labels": "table fields, values, anatomical labels, and figure text remain in English",
        },
    }
    manifest_file = paper_dir / "中文论文结果清单.json"
    manifest_file.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def create_chinese_thesis_figure_package(
    config: dict,
    output_root: Path,
    reference_name: str,
    components: list[int],
    atlas: pd.DataFrame,
    reference: pd.DataFrame,
    group_summary: pd.DataFrame,
    statistical_tables: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    output_dir: Path,
    alpha: float,
    enabled: bool | None = None,
) -> dict:
    """Create the optional Chinese doctoral-dissertation figure folder.

    The normal English package remains untouched.  This package is rebuilt
    only when explicitly enabled for step 08, preventing stale thesis figures
    from being mixed with the current run.
    """

    reporting = config.get("reporting", {})
    if enabled is None:
        enabled = bool(
            reporting.get("create_chinese_thesis_figure_package", False)
        )
    if not enabled:
        return {"enabled": False}

    _configure_chinese_thesis_style()
    thesis_dpi = 600
    caption_size = float(reporting.get("thesis_caption_font_size_pt", 10.5))
    if not np.isclose(caption_size, 10.5):
        raise ValueError("中文毕业论文图题必须使用五号字（10.5 pt）")
    directory_name = str(
        reporting.get(
            "chinese_thesis_figure_directory", "中文毕业论文图片插图"
        )
    ).strip()
    if not directory_name:
        raise ValueError("中文毕业论文图片目录名称不能为空")
    thesis_dir = output_dir / directory_name
    if thesis_dir.exists():
        shutil.rmtree(thesis_dir)
    thesis_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    caption_records: list[dict] = []
    figure_number = 1

    def caption_for(title: str) -> tuple[int, str]:
        nonlocal figure_number
        number = figure_number
        figure_number += 1
        return number, f"图 {number}  {title}"

    number, caption = caption_for("参考空间功能连接梯度的空间分布")
    paths = plot_reference_gradients_thesis(
        reference,
        atlas,
        components,
        thesis_dir / f"图{number}_参考空间功能连接梯度",
        thesis_dpi,
        caption,
        caption_size,
    )
    written.extend(paths)
    caption_records.append({"figure": number, "caption": caption})

    number, caption = caption_for("各组平均功能连接梯度的空间分布")
    paths = plot_group_gradients_thesis(
        group_summary,
        atlas,
        components,
        thesis_dir / f"图{number}_各组平均功能连接梯度",
        thesis_dpi,
        caption,
        caption_size,
    )
    written.extend(paths)
    caption_records.append({"figure": number, "caption": caption})

    regional_omnibus = pd.DataFrame()
    regional_pairwise = pd.DataFrame()
    if "regional_gradient_scores" in statistical_tables:
        regional_omnibus, regional_pairwise = statistical_tables[
            "regional_gradient_scores"
        ]
        for component in components:
            gradient = f"G{component}"
            number, caption = caption_for(
                f"{gradient}区域梯度值校正后阳性脑区的空间分布"
            )
            paths = plot_publication_roi_map(
                regional_omnibus,
                regional_pairwise,
                atlas,
                gradient,
                alpha,
                thesis_dir / f"图{number}_{gradient}区域梯度值阳性脑区",
                thesis_dpi,
                thesis_caption=caption,
                caption_font_size_pt=caption_size,
            )
            written.extend(paths)
            caption_records.append({"figure": number, "caption": caption})

        if 1 in components:
            individual_dir = (
                output_root
                / str(
                    config.get("individual_gradients", {}).get(
                        "output_subdir", "04_individual_gradients"
                    )
                )
                / reference_name
            )
            individual = pd.read_csv(
                individual_dir / "individual_aligned_gradients_long.csv"
            )
            candidate_number = figure_number
            candidate_caption = (
                f"图 {candidate_number}  G1主梯度阳性脑区的个体分布"
            )
            paths = plot_significant_roi_distributions(
                individual,
                regional_omnibus,
                regional_pairwise,
                atlas,
                "G1",
                thesis_dir / f"图{candidate_number}_G1阳性脑区个体分布",
                thesis_dpi,
                thesis_caption=candidate_caption,
                caption_font_size_pt=caption_size,
            )
            if paths:
                figure_number += 1
                written.extend(paths)
                caption_records.append(
                    {
                        "figure": candidate_number,
                        "caption": candidate_caption,
                    }
                )

    global_dir = (
        output_root
        / str(config.get("statistics", {}).get("output_subdir", "06_global_statistics"))
        / reference_name
    )
    summary_dir = (
        output_root
        / str(config.get("summary", {}).get("output_subdir", "05_gradient_summary"))
        / reference_name
    )
    global_omnibus = pd.read_csv(global_dir / "global_metric_omnibus_tests.csv")
    global_pairwise = pd.read_csv(global_dir / "global_metric_pairwise_tests.csv")
    subject_metrics = pd.read_csv(summary_dir / "subject_gradient_metrics.csv")
    number, caption = caption_for("功能连接梯度范围的组间比较")
    paths = plot_gradient_range_publication(
        subject_metrics,
        global_omnibus,
        global_pairwise,
        thesis_dir / f"图{number}_功能连接梯度范围组间比较",
        thesis_dpi,
        thesis_caption=caption,
        caption_font_size_pt=caption_size,
    )
    written.extend(paths)
    caption_records.append({"figure": number, "caption": caption})

    readme = f"""中文毕业论文图片插图
======================

本目录仅在第08步勾选“生成中文毕业论文图片插图”后生成。

输出规范
--------
1. 每幅图同时输出矢量PDF和600 dpi无损LZW TIFF，不生成PNG。
2. 中文图题位于整幅图正下方并居中，使用五号宋体（10.5 pt）。
3. 图题及图内的英文、数字使用Times New Roman。
4. 坐标变量及统计符号使用斜体；ROI、G1–G3、组别缩写及单位使用正体。
5. 图内坐标轴、图例、专业缩写和通用单位保留英文。
6. 图号采用连续编号；插入毕业论文后可按学校模板改为按章编号。

参考规范（学校当年模板优先）
--------------------------
1. 兰州大学研究生学位论文写作参考规范：图名置于图下方，五号宋体，居中。
   https://ge.lzu.edu.cn/xueweishouyu/guizhangzhidu/lunwenguanli/2020/1223/158947.html
2. 河北工业大学研究生学位论文写作指南：图题位于图下方居中，中文宋体五号，英文与数字Times New Roman。
   https://yjs.hebut.edu.cn/docs/2024-09/e9a78ee676594355abe182d52a3d0715.pdf
3. 河南师范大学研究生学位论文规范：插图遵循CY/T 171—2019，图题位于图下方居中，坐标注明物理量及量纲并采用法定单位。
   https://www.htu.edu.cn/_upload/article/files/5b/64/bb9882154904a9d5a25c23ce52d4/c22da5a5-bd6e-4ce5-bf74-65b9f80f98e7.pdf

本次图题
--------
""" + "\n".join(record["caption"] for record in caption_records) + "\n"
    readme_file = thesis_dir / "00_中文毕业论文图片说明.txt"
    readme_file.write_text(readme, encoding="utf-8-sig")

    manifest = {
        "enabled": True,
        "directory": str(thesis_dir),
        "dpi": thesis_dpi,
        "formats": ["PDF", "TIFF LZW"],
        "caption_position": "bottom_center",
        "caption_font": {
            "Chinese": "SimSun",
            "Latin_and_numbers": "Times New Roman",
            "size_pt": caption_size,
        },
        "scientific_symbols": "italic",
        "units_and_abbreviations": "upright",
        "standards_basis": [
            "Lanzhou University graduate thesis writing specification",
            "Hebei University of Technology graduate thesis writing guide",
            "Henan Normal University graduate thesis specification / CY/T 171-2019",
        ],
        "captions": caption_records,
        "figures": [str(path) for path in written],
        "readme": str(readme_file),
    }
    manifest_file = thesis_dir / "中文毕业论文图片清单.json"
    manifest_file.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
