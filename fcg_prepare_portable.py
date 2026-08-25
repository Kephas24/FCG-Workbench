from __future__ import annotations

import hashlib
from pathlib import Path

import toml


ROOT = Path(__file__).resolve().parent
PORTABLE_MARKER = ROOT / ".fcg_portable_bundle"


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_atlas_settings(preset: str) -> dict:
    if preset == "aal90":
        raise ValueError(
            "AAL90 resources are not bundled in the public source release. "
            "Use the custom-atlas workflow and provide properly licensed files."
        )
    if preset in {"schaefer200_17networks", "schaefer400_17networks"}:
        parcels = 200 if preset == "schaefer200_17networks" else 400
        atlas_name = f"Schaefer{parcels}_17Networks"
        atlas_root = ROOT / "resources" / "atlas" / atlas_name
        return {
            "preset": preset,
            "name": atlas_name,
            "labels_file": (
                atlas_root / f"{atlas_name}_labels.tsv"
            ).resolve().as_posix(),
            "coordinates_file": (
                atlas_root / f"{atlas_name}_coordinates.csv"
            ).resolve().as_posix(),
            "coordinates_format": "csv",
            "validation_coordinates_file": "",
            "brainnet_surface_file": "",
            "atlas_image_file": (
                atlas_root
                / f"Schaefer2018_{parcels}Parcels_17Networks_order_FSLMNI152_1mm.nii"
            ).resolve().as_posix(),
            "matrix_atlas_image_file": (
                atlas_root
                / f"Schaefer2018_{parcels}Parcels_17Networks_order_FSLMNI152_3mm.nii"
            ).resolve().as_posix(),
            "manifest_file": (
                atlas_root / f"{atlas_name}_atlas_manifest.json"
            ).resolve().as_posix(),
            "expected_nodes": parcels,
            "enable_network_analysis": True,
            "require_matrix_node_order": True,
        }
    raise ValueError(f"未知便携图谱预设：{preset}")


def update_portable_config(path: Path) -> bool:
    if not path.exists():
        return False
    config = toml.load(path)
    atlas = config.setdefault("atlas", {})
    preset = str(
        atlas.get("preset", "schaefer200_17networks")
    ).strip().lower()
    if preset == "custom":
        return False
    desired = portable_atlas_settings(preset)
    current_matrix_atlas = str(
        atlas.get("matrix_atlas_image_file", "")
    ).strip()
    if current_matrix_atlas and desired.get("matrix_atlas_image_file"):
        current_path = Path(current_matrix_atlas).expanduser()
        if not current_path.is_absolute():
            current_path = (path.parent / current_path).resolve()
        packaged_path = Path(desired["matrix_atlas_image_file"])
        if (
            current_path.exists()
            and sha256_path(current_path) == sha256_path(packaged_path)
        ):
            desired["matrix_atlas_image_file"] = current_path.resolve().as_posix()
    required_keys = [
        "labels_file",
        "coordinates_file",
        "manifest_file",
    ]
    if desired.get("brainnet_surface_file"):
        required_keys.append("brainnet_surface_file")
    if desired.get("atlas_image_file"):
        required_keys.append("atlas_image_file")
    if desired.get("matrix_atlas_image_file"):
        required_keys.append("matrix_atlas_image_file")
    for key in required_keys:
        required = Path(desired[key])
        if not required.exists():
            raise FileNotFoundError(f"便携版缺少图谱资源：{required}")
    changed = any(atlas.get(key) != value for key, value in desired.items())
    if changed:
        atlas.update(desired)
        path.write_text(toml.dumps(config), encoding="utf-8")
    return changed


def main() -> None:
    if not PORTABLE_MARKER.exists():
        return
    changed = [
        path.name
        for path in [ROOT / "fcg_config.toml", ROOT / "fcg_config_web.toml"]
        if update_portable_config(path)
    ]
    if changed:
        print("已根据便携版当前位置更新图谱绝对路径：" + "、".join(changed))


if __name__ == "__main__":
    main()
