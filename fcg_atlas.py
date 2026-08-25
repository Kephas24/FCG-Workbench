from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_path(path: str | Path) -> str:
    """Return a lowercase SHA-256 digest for one atlas/provenance file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sequence_sha256(values: pd.Series) -> str:
    payload = ("\n".join(values.astype(str).tolist()) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_gretna_region_info(path: Path) -> pd.DataFrame:
    """Read GRETNA's *_region_info.xls tables with their two-row header."""

    table = pd.read_excel(path, header=1)
    required = {"Labels", "Regions", "x(mm)", "y(mm)", "z(mm)"}
    if not required.issubset(table.columns):
        raise ValueError(
            "GRETNA图谱表必须包含Labels、Regions、x(mm)、y(mm)、z(mm)列"
        )
    numeric_index = pd.to_numeric(table["Labels"], errors="coerce")
    table = table.loc[numeric_index.notna()].copy()
    table["Labels"] = numeric_index.loc[numeric_index.notna()].astype(int)
    return table.sort_values("Labels").reset_index(drop=True)


def load_atlas_labels(path: str | Path) -> pd.DataFrame:
    """Load a standard label table or a GRETNA region-info workbook."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"脑区标签文件不存在：{path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        labels = pd.read_csv(path)
    elif suffix in {".tsv", ".txt"}:
        labels = pd.read_csv(path, sep="\t")
    elif suffix in {".xls", ".xlsx"}:
        first_pass = pd.read_excel(path)
        if {"node_index", "region_name"}.issubset(first_pass.columns):
            labels = first_pass
        else:
            gretna = _read_gretna_region_info(path)
            labels = pd.DataFrame(
                {
                    "node_index": gretna["Labels"],
                    "region_name": gretna["Regions"],
                }
            )
            if "Regions.1" in gretna.columns:
                labels["region_description"] = gretna["Regions.1"].astype(str)
            if "abbr." in gretna.columns:
                labels["abbreviation"] = gretna["abbr."].astype(str)
    else:
        raise ValueError(f"不支持的脑区标签文件格式：{suffix}")

    required = {"node_index", "region_name"}
    if not required.issubset(labels.columns):
        raise ValueError(f"标签表必须包含列：{sorted(required)}")
    labels = labels.copy()
    labels["node_index"] = pd.to_numeric(
        labels["node_index"], errors="raise"
    ).astype(int)
    labels["region_name"] = labels["region_name"].astype(str).str.strip()
    if labels["node_index"].duplicated().any():
        raise ValueError("标签表存在重复node_index")
    if labels["region_name"].duplicated().any():
        raise ValueError("标签表存在重复region_name")
    return labels.sort_values("node_index").reset_index(drop=True)


def load_atlas_coordinates(
    path: str | Path,
    coordinate_format: str,
) -> np.ndarray:
    """Load node coordinates from BrainNet/text/CSV or GRETNA Excel."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"坐标文件不存在：{path}")
    coordinate_format = str(coordinate_format).lower()
    if coordinate_format == "brainnet_node":
        coordinates = np.loadtxt(path, comments="#", usecols=(0, 1, 2))
    elif coordinate_format in {"text", "txt"}:
        coordinates = np.loadtxt(path, usecols=(0, 1, 2))
    elif coordinate_format == "csv":
        table = pd.read_csv(path)
        if not {"x", "y", "z"}.issubset(table.columns):
            raise ValueError("CSV坐标文件必须包含x、y、z列")
        coordinates = table[["x", "y", "z"]].to_numpy(dtype=float)
    elif coordinate_format in {"gretna_excel", "gretna_xls"}:
        table = _read_gretna_region_info(path)
        coordinates = table[["x(mm)", "y(mm)", "z(mm)"]].to_numpy(dtype=float)
    else:
        raise ValueError(f"不支持的坐标格式：{coordinate_format}")

    coordinates = np.asarray(coordinates, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("坐标必须是节点数 × 3")
    if not np.isfinite(coordinates).all():
        raise ValueError("坐标中存在NaN或无穷值")
    return coordinates


def load_matrix_node_order(path: str | Path) -> pd.DataFrame:
    """Load an ordered ROI sidecar used when the FC matrices were created.

    Supported sidecars are a one-column numeric ``NodalIndex.txt`` file or a
    CSV/TSV/Excel table containing ``node_index`` and, optionally,
    ``region_name``.  Rows are deliberately not sorted: their physical order
    is the information being validated.
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"矩阵ROI顺序文件不存在：{path}")
    suffix = path.suffix.lower()
    table: pd.DataFrame
    if suffix == ".csv":
        table = pd.read_csv(path)
    elif suffix in {".tsv"}:
        table = pd.read_csv(path, sep="\t")
    elif suffix in {".xls", ".xlsx"}:
        table = pd.read_excel(path)
    elif suffix in {".txt", ".dat"}:
        try:
            numeric = np.loadtxt(path, dtype=float)
        except ValueError:
            table = pd.read_csv(path, sep=None, engine="python")
        else:
            numeric = np.asarray(numeric)
            if numeric.ndim == 1:
                table = pd.DataFrame({"node_index": numeric})
            elif numeric.ndim == 2 and numeric.shape[1] == 1:
                table = pd.DataFrame({"node_index": numeric[:, 0]})
            else:
                raise ValueError(
                    "纯数字矩阵ROI顺序文件必须只有一列node_index"
                )
    else:
        raise ValueError(
            "矩阵ROI顺序文件仅支持TXT、DAT、CSV、TSV、XLS或XLSX"
        )

    if "node_index" not in table.columns:
        if len(table.columns) == 1:
            table = table.rename(columns={table.columns[0]: "node_index"})
        else:
            raise ValueError("矩阵ROI顺序表必须包含node_index列")
    output_columns = ["node_index"]
    if "region_name" in table.columns:
        output_columns.append("region_name")
    output = table.loc[:, output_columns].copy()
    numeric_index = pd.to_numeric(output["node_index"], errors="raise")
    if not np.allclose(numeric_index, np.round(numeric_index), atol=0, rtol=0):
        raise ValueError("矩阵ROI顺序文件的node_index必须为整数")
    output["node_index"] = np.round(numeric_index).astype(int)
    if "region_name" in output.columns:
        output["region_name"] = output["region_name"].astype(str).str.strip()
    return output.reset_index(drop=True)


def validate_atlas_provenance(
    *,
    preset: str,
    expected_nodes: int,
    labels: pd.DataFrame,
    labels_file: str | Path,
    coordinates_file: str | Path,
    atlas_image_file: str | Path | None,
    matrix_atlas_image_file: str | Path | None,
    matrix_node_order_file: str | Path | None,
    manifest_file: str | Path | None,
    require_matrix_node_order: bool,
) -> dict:
    """Verify atlas identity, resource checksums, and matrix ROI order.

    A matrix without embedded ROI names cannot prove its own anatomy.  This
    gate therefore combines a checksum-locked atlas manifest with the ordered
    sidecar that accompanied FC construction.  A numeric GRETNA NodalIndex
    sidecar proves 1..N ordering; a named sidecar additionally proves the exact
    ROI-name sequence.
    """

    expected_nodes = int(expected_nodes)
    expected_index = np.arange(1, expected_nodes + 1)
    actual_index = labels["node_index"].to_numpy(dtype=int)
    if len(labels) != expected_nodes or not np.array_equal(
        actual_index, expected_index
    ):
        raise ValueError(
            "图谱标签顺序验证失败：node_index必须按文件行顺序连续为1..N"
        )

    resolved_files = {
        "labels_file": Path(labels_file).resolve(),
        "coordinates_file": Path(coordinates_file).resolve(),
    }
    if atlas_image_file:
        resolved_files["atlas_image_file"] = Path(atlas_image_file).resolve()
    if matrix_atlas_image_file:
        resolved_files["matrix_atlas_image_file"] = Path(
            matrix_atlas_image_file
        ).resolve()

    for role, path in resolved_files.items():
        if not path.exists():
            raise FileNotFoundError(f"{role}不存在：{path}")

    manifest_summary: dict = {"performed": False}
    if manifest_file:
        manifest_path = Path(manifest_file).resolve()
        if not manifest_path.exists():
            raise FileNotFoundError(f"图谱校验清单不存在：{manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if str(manifest.get("preset", "")).lower() != str(preset).lower():
            raise ValueError("图谱校验清单的preset与当前配置不一致")
        if int(manifest.get("expected_nodes", -1)) != expected_nodes:
            raise ValueError("图谱校验清单的节点数与当前配置不一致")

        index_hash = _sequence_sha256(labels["node_index"].astype(int))
        name_hash = _sequence_sha256(labels["region_name"].astype(str))
        if index_hash != str(manifest.get("node_index_sequence_sha256", "")):
            raise ValueError("图谱node_index顺序校验失败")
        if name_hash != str(manifest.get("region_name_sequence_sha256", "")):
            raise ValueError("图谱ROI名称及顺序校验失败")

        resources = manifest.get("resources", {})
        required_roles = [str(value) for value in manifest.get("required_roles", [])]
        for role in required_roles:
            if role not in resolved_files:
                raise ValueError(f"当前图谱预设要求配置{role}")
        verified_hashes: dict[str, str] = {}
        for role, path in resolved_files.items():
            expected = str(resources.get(role, {}).get("sha256", "")).lower()
            if not expected:
                if role in required_roles:
                    raise ValueError(f"图谱校验清单缺少{role}的SHA-256")
                continue
            observed = sha256_path(path)
            if observed != expected:
                raise ValueError(
                    f"{role}校验失败：所选文件不是当前预设锁定的图谱资源"
                )
            verified_hashes[role] = observed
        manifest_summary = {
            "performed": True,
            "file": str(manifest_path),
            "sha256": sha256_path(manifest_path),
            "verified_resource_sha256": verified_hashes,
            "node_index_sequence_sha256": index_hash,
            "region_name_sequence_sha256": name_hash,
        }
    elif str(preset).lower() != "custom":
        raise ValueError("内置图谱预设必须提供atlas.manifest_file进行身份校验")

    order_summary: dict = {"performed": False}
    if matrix_node_order_file:
        order_path = Path(matrix_node_order_file).resolve()
        order = load_matrix_node_order(order_path)
        if len(order) != expected_nodes:
            raise ValueError(
                f"矩阵ROI顺序文件有{len(order)}行，但图谱要求{expected_nodes}行"
            )
        if not np.array_equal(order["node_index"].to_numpy(int), expected_index):
            raise ValueError(
                "矩阵ROI顺序验证失败：文件行顺序必须严格对应node_index 1..N"
            )
        validation_level = "indices_only"
        if "region_name" in order.columns:
            expected_names = labels["region_name"].astype(str).to_numpy()
            observed_names = order["region_name"].astype(str).to_numpy()
            mismatch = np.flatnonzero(expected_names != observed_names)
            if mismatch.size:
                node = int(mismatch[0] + 1)
                raise ValueError(f"矩阵ROI名称顺序验证失败：首个不匹配节点为{node}")
            validation_level = "indices_and_names"
        order_summary = {
            "performed": True,
            "file": str(order_path),
            "sha256": sha256_path(order_path),
            "n_nodes": expected_nodes,
            "validation_level": validation_level,
        }
    elif require_matrix_node_order:
        raise ValueError(
            "缺少矩阵ROI顺序文件。请提供GRETNA的NodalIndex.txt，或包含"
            "node_index/region_name的有序CSV、TSV或Excel侧车文件。"
        )

    return {
        "status": "passed",
        "preset": str(preset),
        "expected_nodes": expected_nodes,
        "manifest": manifest_summary,
        "matrix_node_order": order_summary,
        "matrix_atlas_image_file": (
            str(resolved_files["matrix_atlas_image_file"])
            if "matrix_atlas_image_file" in resolved_files
            else ""
        ),
    }
