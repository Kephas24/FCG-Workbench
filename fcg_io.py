from __future__ import annotations

import hashlib
import json
import platform
import re
import tomllib
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd


QC_REPORT_FILENAME = "qc_report.json"


def get_software_versions() -> dict[str, str]:
    """Return the runtime versions needed to reproduce the FCG workflow."""

    package_versions: dict[str, str] = {
        "python": platform.python_version(),
    }
    for package in (
        "brainspace",
        "numpy",
        "pandas",
        "scipy",
        "matplotlib",
        "statsmodels",
    ):
        try:
            package_versions[package] = version(package)
        except PackageNotFoundError:
            package_versions[package] = "not-installed"
    return package_versions


def load_config(config_file: str | Path) -> tuple[dict, Path]:
    """读取 TOML 配置文件。"""

    config_path = Path(config_file).resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在：{config_path}")

    with config_path.open("rb") as file:
        config = tomllib.load(file)

    return config, config_path.parent


def resolve_path(base_dir: Path, path_value: str | Path) -> Path:
    """把相对路径解析为相对于配置文件的绝对路径。"""

    path = Path(path_value)

    if path.is_absolute():
        return path

    return (base_dir / path).resolve()


def get_project_paths(
    config: dict,
    config_base_dir: Path,
) -> tuple[Path, Path]:
    """获得数据目录和输出目录。"""

    project = config["project"]

    data_dir = resolve_path(
        config_base_dir,
        project["data_dir"],
    )

    output_dir = resolve_path(
        config_base_dir,
        project["output_dir"],
    )

    return data_dir, output_dir


def get_figure_dpi(config: dict) -> int:
    """Return the configured raster export resolution."""

    dpi = int(config.get("figures", {}).get("dpi", 600))
    if dpi < 72 or dpi > 2400:
        raise ValueError("figures.dpi必须位于72到2400之间")
    return dpi


def save_figure_pdf_tiff(
    fig,
    output_path: str | Path,
    dpi: int,
    *,
    bbox_inches: str | None = "tight",
    facecolor: str | None = None,
) -> tuple[Path, Path]:
    """Export one figure as vector PDF and lossless LZW-compressed TIFF.

    ``output_path`` may be an extensionless stem or a path ending in a common
    figure extension.  PDF is the primary vector deliverable; TIFF uses the
    configured raster resolution.  A legacy PNG with the same stem is removed
    only after both requested exports have completed successfully.
    """

    dpi = int(dpi)
    if dpi < 72 or dpi > 2400:
        raise ValueError("图像dpi必须位于72到2400之间")

    path = Path(output_path)
    if path.suffix.lower() in {".png", ".pdf", ".tif", ".tiff"}:
        stem = path.with_suffix("")
    else:
        stem = path
    stem.parent.mkdir(parents=True, exist_ok=True)

    pdf_path = stem.with_suffix(".pdf")
    tiff_path = stem.with_suffix(".tiff")
    save_kwargs: dict = {}
    if bbox_inches is not None:
        save_kwargs["bbox_inches"] = bbox_inches
    if facecolor is not None:
        save_kwargs["facecolor"] = facecolor

    fig.savefig(pdf_path, format="pdf", **save_kwargs)
    fig.savefig(
        tiff_path,
        format="tiff",
        dpi=dpi,
        pil_kwargs={"compression": "tiff_lzw"},
        **save_kwargs,
    )

    legacy_png = stem.with_suffix(".png")
    if legacy_png.exists():
        legacy_png.unlink()
    return pdf_path, tiff_path


def get_qc_report_path(
    config: dict,
    config_base_dir: Path,
) -> Path:
    """Return the machine-readable quality-control report path."""

    _, output_dir = get_project_paths(config, config_base_dir)
    output_subdir = str(
        config.get("quality_control", {}).get(
            "output_subdir",
            "01_quality_control",
        )
    )
    return output_dir / output_subdir / QC_REPORT_FILENAME


def sha256_file(path: str | Path) -> str:
    """Compute a SHA-256 digest without loading the full file into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_input_signature(
    config_file: str | Path,
    input_files: list[str | Path],
) -> dict:
    """Fingerprint the configuration and all inputs covered by QC."""

    config_path = Path(config_file).resolve()
    unique_files = sorted({Path(path).resolve() for path in input_files})
    return {
        "config_file": str(config_path),
        "config_sha256": sha256_file(config_path),
        "input_files": [
            {
                "path": str(path),
                "size_bytes": int(path.stat().st_size),
                "modified_ns": int(path.stat().st_mtime_ns),
                "sha256": sha256_file(path),
            }
            for path in unique_files
        ],
    }


def write_qc_report(
    config: dict,
    config_base_dir: Path,
    report: dict,
) -> Path:
    """Persist a QC report that downstream steps can enforce."""

    report_path = get_qc_report_path(config, config_base_dir)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **report,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    return report_path


def require_qc_passed(config_file: str | Path) -> dict:
    """Block downstream analysis unless QC passed for unchanged inputs.

    The gate is intentionally enforced by every downstream command, not only
    by the web interface. A changed TOML file, metadata table, or matrix file
    invalidates the previous report and requires rerunning step 01.
    """

    config, config_base_dir = load_config(config_file)
    report_path = get_qc_report_path(config, config_base_dir)
    if not report_path.exists():
        raise RuntimeError(
            "未找到有效的质控报告。请先运行01_check_fc.py完成质控。"
        )

    with report_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    if report.get("status") != "passed":
        raise RuntimeError(
            "最近一次质控未通过，后续步骤已被阻止。请修正问题后重新运行第1步。"
        )

    recorded_versions = report.get("software_versions")
    if recorded_versions and recorded_versions != get_software_versions():
        raise RuntimeError(
            "Python或关键分析包版本在质控后发生变化。请重新运行第1步。"
        )

    signature = report.get("input_signature")
    if not isinstance(signature, dict):
        raise RuntimeError("质控报告缺少输入签名，请重新运行第1步。")

    config_path = Path(config_file).resolve()
    if signature.get("config_sha256") != sha256_file(config_path):
        raise RuntimeError(
            "配置文件在质控后发生变化，后续步骤已被阻止。请重新运行第1步。"
        )

    for item in signature.get("input_files", []):
        path = Path(item["path"])
        if not path.exists():
            raise RuntimeError(
                f"质控后的输入文件已不存在：{path}。请重新运行第1步。"
            )
        stat = path.stat()
        unchanged_stat = (
            int(stat.st_size) == int(item.get("size_bytes", -1))
            and int(stat.st_mtime_ns) == int(item.get("modified_ns", -1))
        )
        if not unchanged_stat or sha256_file(path) != item.get("sha256"):
            raise RuntimeError(
                f"输入文件在质控后发生变化：{path}。请重新运行第1步。"
            )

    return report


def load_metadata(
    config: dict,
    config_base_dir: Path,
) -> pd.DataFrame:
    """读取 CSV、TSV、XLS 或 XLSX 被试信息表。"""

    data_dir, _ = get_project_paths(config, config_base_dir)
    metadata_config = config["metadata"]

    metadata_file = resolve_path(
        data_dir,
        metadata_config["file"],
    )

    if not metadata_file.exists():
        raise FileNotFoundError(
            f"被试信息表不存在：{metadata_file}"
        )

    suffix = metadata_file.suffix.lower()

    if suffix == ".csv":
        metadata = pd.read_csv(metadata_file)

    elif suffix in {".tsv", ".txt"}:
        metadata = pd.read_csv(metadata_file, sep="\t")

    elif suffix in {".xls", ".xlsx"}:
        metadata = pd.read_excel(metadata_file)

    else:
        raise ValueError(
            f"不支持的被试表格式：{suffix}"
        )

    subject_column = metadata_config["subject_column"]

    if subject_column not in metadata.columns:
        raise ValueError(
            f"被试表中找不到编号列：{subject_column}"
        )

    metadata[subject_column] = (
        metadata[subject_column]
        .astype(str)
        .str.strip()
    )

    duplicated = metadata[
        metadata[subject_column].duplicated()
    ][subject_column].tolist()

    if duplicated:
        raise ValueError(
            f"被试表中存在重复编号：{duplicated}"
        )

    return metadata


def load_single_matrix(
    matrix_file: Path,
    matrix_config: dict,
) -> np.ndarray:
    """读取一个 FC 矩阵。"""

    matrix_format = matrix_config.get(
        "format",
        "text",
    ).lower()

    if matrix_format == "npy":
        matrix = np.load(matrix_file)

    elif matrix_format in {"text", "txt", "csv", "tsv"}:
        delimiter_name = matrix_config.get(
            "delimiter",
            "whitespace",
        )

        delimiter_mapping = {
            "whitespace": None,
            "tab": "\t",
            "comma": ",",
            "semicolon": ";",
        }

        delimiter = delimiter_mapping.get(
            delimiter_name,
            delimiter_name,
        )

        matrix = np.loadtxt(
            matrix_file,
            delimiter=delimiter,
        )

    else:
        raise ValueError(
            f"不支持的矩阵格式：{matrix_format}"
        )

    matrix = np.asarray(matrix, dtype=float)

    if matrix.ndim != 2:
        raise ValueError(
            f"{matrix_file.name} 不是二维矩阵："
            f"shape={matrix.shape}"
        )

    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"{matrix_file.name} 不是方阵："
            f"shape={matrix.shape}"
        )

    return matrix


def load_matrix_collection(
    config: dict,
    config_base_dir: Path,
    matrix_set: str,
) -> tuple[list[str], np.ndarray, list[Path]]:
    """
    读取一个矩阵集合。

    返回：
    subject_ids：被试编号
    matrices：被试 × 节点 × 节点
    files：矩阵文件路径
    """

    data_dir, _ = get_project_paths(config, config_base_dir)

    try:
        matrix_config = config["matrices"][matrix_set]
    except KeyError as error:
        raise KeyError(
            f"配置中不存在矩阵集合：{matrix_set}"
        ) from error

    matrix_dir = resolve_path(
        data_dir,
        matrix_config["directory"],
    )

    if not matrix_dir.exists():
        raise FileNotFoundError(
            f"矩阵目录不存在：{matrix_dir}"
        )

    files = sorted(
        matrix_dir.glob(
            matrix_config["file_pattern"]
        )
    )

    if not files:
        raise FileNotFoundError(
            f"没有找到矩阵文件：{matrix_dir}"
        )

    id_regex = re.compile(
        matrix_config["subject_id_regex"]
    )

    subject_ids = []
    matrices = []

    for matrix_file in files:
        match = id_regex.fullmatch(matrix_file.name)

        if match is None:
            raise ValueError(
                f"无法从文件名提取被试编号："
                f"{matrix_file.name}"
            )

        if match.lastindex is None:
            raise ValueError(
                "subject_id_regex 必须包含一对捕获括号"
            )

        subject_id = match.group(1).strip()

        if subject_id in subject_ids:
            raise ValueError(
                f"发现重复被试编号：{subject_id}"
            )

        matrix = load_single_matrix(
            matrix_file,
            matrix_config,
        )

        subject_ids.append(subject_id)
        matrices.append(matrix)

    matrix_shapes = {
        matrix.shape for matrix in matrices
    }

    if len(matrix_shapes) != 1:
        raise ValueError(
            f"不同被试的矩阵维度不一致：{matrix_shapes}"
        )

    matrix_array = np.stack(matrices, axis=0)

    return subject_ids, matrix_array, files


def align_metadata(
    metadata: pd.DataFrame,
    subject_ids: list[str],
    subject_column: str,
    require_exact_match: bool = True,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """检查并按照矩阵顺序排列被试信息。"""

    metadata_ids = set(metadata[subject_column])
    matrix_ids = set(subject_ids)

    missing_metadata = sorted(
        matrix_ids - metadata_ids
    )

    missing_matrix = sorted(
        metadata_ids - matrix_ids
    )

    if missing_metadata:
        raise ValueError(
            "以下矩阵没有对应的被试信息："
            f"{missing_metadata}"
        )

    if require_exact_match and missing_matrix:
        raise ValueError(
            "以下被试没有对应的矩阵："
            f"{missing_matrix}"
        )

    aligned_metadata = (
        metadata
        .set_index(subject_column)
        .loc[subject_ids]
        .reset_index()
    )

    return (
        aligned_metadata,
        missing_metadata,
        missing_matrix,
    )
