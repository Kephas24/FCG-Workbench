from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
import toml
from flask import Flask, jsonify, render_template, request

from fcg_gradient_selection import gradient_selection_context
from fcg_prepare_portable import portable_atlas_settings
from fcg_io import (
    get_project_paths,
    get_qc_report_path,
    load_config,
    load_metadata,
    require_qc_passed,
    resolve_path,
    sha256_file,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "fcg_config.toml"
WEB_CONFIG = ROOT / "fcg_config_web.toml"

app = Flask(
    __name__,
    template_folder=str(ROOT / "webapp" / "templates"),
    static_folder=str(ROOT / "webapp" / "static"),
)

JOB_LOCK = threading.Lock()
JOB: dict[str, Any] = {
    "running": False,
    "kind": None,
    "status": "idle",
    "current_step": None,
    "completed_steps": [],
    "logs": [],
    "started_at": None,
    "finished_at": None,
    "exit_code": None,
    "qc_passed": False,
    "qc_report": None,
    "config_path": str(WEB_CONFIG),
    "output_dir": None,
    "cancel_requested": False,
    "process": None,
    "error": None,
    "gradient_selection": None,
    "failed_step": None,
}

STEPS = [
    ("01", "输入与参数质控", "01_check_fc.py"),
    ("02", "构建共同参考FC", "02_build_reference.py"),
    ("03", "计算参考梯度", "03_compute_reference_gradient.py"),
    ("04", "计算并对齐个体梯度", "04_compute_individual_gradients.py"),
    ("05", "汇总梯度指标", "05_summarize_gradients.py"),
    ("06", "被试级HC3统计", "06_global_statistics.py"),
    ("07", "区域梯度值与节点偏心度统计", "07_node_statistics.py"),
    ("08", "解剖标注与可视化", "08_annotate_and_visualize_gradients.py"),
]


def append_log(message: str) -> None:
    with JOB_LOCK:
        JOB["logs"].append(message.rstrip("\r\n"))
        if len(JOB["logs"]) > 20000:
            JOB["logs"] = JOB["logs"][-15000:]


def json_safe_job(log_from: int = 0) -> dict:
    with JOB_LOCK:
        output = {
            key: value
            for key, value in JOB.items()
            if key not in {"process", "logs"}
        }
        output["logs"] = JOB["logs"][max(0, log_from):]
        output["log_count"] = len(JOB["logs"])
    try:
        output["step_states"] = load_step_states(output["config_path"])
    except Exception:
        output["step_states"] = {}
    return output


def ensure_config_shape(config: dict) -> None:
    required_sections = [
        "project",
        "metadata",
        "matrices",
        "quality_control",
        "reference",
        "gradient",
        "individual_gradients",
        "summary",
        "statistics",
        "node_statistics",
        "atlas",
        "figures",
    ]
    missing = [section for section in required_sections if section not in config]
    if missing:
        raise ValueError(f"配置缺少必要部分：{missing}")
    if not isinstance(config["matrices"], dict) or len(config["matrices"]) < 1:
        raise ValueError("至少需要配置一个矩阵集合")


def atlas_presets_for_web() -> dict:
    return {
        key: portable_atlas_settings(key)
        for key in (
            "schaefer200_17networks",
            "schaefer400_17networks",
        )
    }


def save_config(config: dict, config_path: str | Path) -> Path:
    ensure_config_shape(config)
    path = Path(config_path).expanduser().resolve()
    if path.suffix.lower() != ".toml":
        raise ValueError("配置文件必须使用.toml扩展名")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = toml.dumps(config)
    path.write_text(text, encoding="utf-8")
    return path


def load_qc_report_for_config(config_path: str | Path) -> dict | None:
    try:
        config, base = load_config(config_path)
        report_path = get_qc_report_path(config, base)
        if not report_path.exists():
            return None
        return json.loads(report_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_gradient_selection_for_config(config_path: str | Path) -> dict | None:
    try:
        config, base = load_config(config_path)
        _, output_dir = get_project_paths(config, base)
        reference_name = str(config["reference"].get("name", "reference"))
        gradient_subdir = str(
            config["gradient"].get("output_subdir", "03_reference_gradient")
        )
        path = (
            output_dir
            / gradient_subdir
            / reference_name
            / f"{reference_name}_component_selection.json"
        )
        if not path.exists():
            return None
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("selection_context") != gradient_selection_context(config):
            return None
        if int(report.get("n_components_computed", -1)) != int(
            config["gradient"].get("n_components", 10)
        ):
            return None
        return report
    except Exception:
        return None


def step_state_directory(config_path: str | Path) -> Path:
    config, base = load_config(config_path)
    _, output_dir = get_project_paths(config, base)
    return output_dir / ".fcg_step_state"


def load_step_states(config_path: str | Path) -> dict[str, dict]:
    """Return only the sequential step markers valid for this exact config."""

    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        return {
            code: {"completed": False, "reason": "配置尚未保存"}
            for code, _, _ in STEPS
        }
    config_hash = sha256_file(path)
    state_dir = step_state_directory(path)
    states: dict[str, dict] = {}
    previous_run_id: str | None = None
    chain_valid = True
    for code, label, _ in STEPS:
        marker_file = state_dir / f"step_{code}.json"
        marker = None
        reason = "尚未运行"
        if marker_file.exists():
            try:
                marker = json.loads(marker_file.read_text(encoding="utf-8"))
            except Exception:
                reason = "步骤状态文件损坏"
        if marker is not None and marker.get("config_sha256") != config_hash:
            reason = "配置已改变，需要重新运行"
            marker = None
        if marker is not None and code != "01":
            if not chain_valid or marker.get("prerequisite_run_id") != previous_run_id:
                reason = "上一步已改变，需要重新运行"
                marker = None
        if marker is not None and code == "01":
            report = load_qc_report_for_config(path)
            if not report or report.get("status") != "passed":
                reason = "第1步质控报告无效"
                marker = None
        completed = marker is not None
        states[code] = {
            "code": code,
            "label": label,
            "completed": completed,
            "reason": "已完成" if completed else reason,
            "completed_at": marker.get("completed_at") if marker else None,
            "run_id": marker.get("run_id") if marker else None,
        }
        if completed:
            previous_run_id = str(marker["run_id"])
        else:
            chain_valid = False
            previous_run_id = None
    return states


def write_step_marker(
    config_path: str | Path,
    code: str,
    run_options: dict[str, Any] | None = None,
) -> dict:
    path = Path(config_path).expanduser().resolve()
    states = load_step_states(path)
    prerequisite_run_id = None
    if code != "01":
        previous_code = f"{int(code) - 1:02d}"
        previous = states.get(previous_code, {})
        if not previous.get("completed"):
            raise RuntimeError(
                f"第{previous_code}步状态无效，不能记录第{code}步完成"
            )
        prerequisite_run_id = previous.get("run_id")
    marker = {
        "step": code,
        "config_sha256": sha256_file(path),
        "run_id": uuid4().hex,
        "prerequisite_run_id": prerequisite_run_id,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "run_options": run_options or {},
    }
    state_dir = step_state_directory(path)
    state_dir.mkdir(parents=True, exist_ok=True)
    marker_file = state_dir / f"step_{code}.json"
    marker_file.write_text(
        json.dumps(marker, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return marker


def inspect_configuration(config: dict, config_path: str | Path) -> dict:
    ensure_config_shape(config)
    base = Path(config_path).expanduser().resolve().parent
    metadata = load_metadata(config, base)
    metadata_config = config["metadata"]
    group_column = str(metadata_config.get("group_column", ""))
    if group_column not in metadata.columns:
        raise ValueError(f"被试表中找不到分组列：{group_column}")
    groups = metadata[group_column].astype(str).str.strip()
    group_order = [str(value) for value in pd.unique(groups)]
    group_counts = {
        str(group): int(count)
        for group, count in groups.value_counts(sort=False).items()
    }
    data_dir, output_dir = get_project_paths(config, base)

    matrix_sets = []
    for name, matrix_config in config["matrices"].items():
        directory = resolve_path(data_dir, matrix_config["directory"])
        files = sorted(directory.glob(str(matrix_config["file_pattern"]))) \
            if directory.exists() else []
        matrix_sets.append(
            {
                "name": str(name),
                "directory": str(directory),
                "exists": directory.exists(),
                "file_count": len(files),
                "example_file": str(files[0]) if files else None,
            }
        )

    return {
        "n_subjects_in_metadata": int(len(metadata)),
        "metadata_columns": [str(column) for column in metadata.columns],
        "n_groups": len(group_counts),
        "group_order": group_order,
        "group_counts": group_counts,
        "n_pairwise_contrasts": int(len(group_counts) * (len(group_counts) - 1) / 2),
        "matrix_sets": matrix_sets,
        "data_dir": str(data_dir),
        "output_dir": str(output_dir),
    }


def run_commands(
    kind: str,
    config_path: Path,
    selected_steps: list[str],
    step_options: dict[str, Any] | None = None,
) -> None:
    python = Path(os.sys.executable).resolve()
    step_options = step_options or {}
    try:
        config, base = load_config(config_path)
        _, output_dir = get_project_paths(config, base)
        with JOB_LOCK:
            JOB["output_dir"] = str(output_dir)

        for code, label, script in STEPS:
            if code not in selected_steps:
                continue
            with JOB_LOCK:
                if JOB["cancel_requested"]:
                    raise InterruptedError("用户已取消运行")
                JOB["current_step"] = code
            append_log("")
            append_log(f"========== {code} {label} ==========")
            command = [
                str(python),
                str(ROOT / script),
                "--config",
                str(config_path),
            ]
            environment = os.environ.copy()
            environment["PYTHONIOENCODING"] = "utf-8"
            environment["PYTHONUTF8"] = "1"
            environment["MPLBACKEND"] = "Agg"
            current_options: dict[str, Any] = {}
            if code == "08":
                generate_thesis = bool(
                    step_options.get("generate_chinese_thesis_figures", False)
                )
                environment["FCG_GENERATE_CHINESE_THESIS_FIGURES"] = (
                    "1" if generate_thesis else "0"
                )
                current_options["generate_chinese_thesis_figures"] = generate_thesis
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=environment,
                creationflags=creation_flags,
            )
            with JOB_LOCK:
                JOB["process"] = process
            assert process.stdout is not None
            for line in process.stdout:
                append_log(line)
                with JOB_LOCK:
                    cancel_requested = bool(JOB["cancel_requested"])
                if cancel_requested and process.poll() is None:
                    process.terminate()
            exit_code = process.wait()
            with JOB_LOCK:
                JOB["process"] = None
            if exit_code != 0:
                with JOB_LOCK:
                    JOB["failed_step"] = code
                raise RuntimeError(f"第{code}步运行失败，退出码：{exit_code}")
            write_step_marker(config_path, code, current_options)
            with JOB_LOCK:
                JOB["completed_steps"] = [
                    step_code
                    for step_code, state in load_step_states(config_path).items()
                    if state.get("completed")
                ]
                if code == "03":
                    JOB["gradient_selection"] = load_gradient_selection_for_config(
                        config_path
                    )

        report = load_qc_report_for_config(config_path)
        with JOB_LOCK:
            JOB["qc_report"] = report
            JOB["qc_passed"] = bool(report and report.get("status") == "passed")
            JOB["status"] = "completed"
            JOB["exit_code"] = 0
        append_log("")
        append_log(f"第{selected_steps[-1]}步运行完成。")
    except InterruptedError as error:
        append_log(str(error))
        with JOB_LOCK:
            JOB["status"] = "cancelled"
            JOB["exit_code"] = -1
            JOB["error"] = str(error)
    except Exception as error:
        append_log("")
        append_log(f"运行终止：{error}")
        report = load_qc_report_for_config(config_path)
        with JOB_LOCK:
            JOB["status"] = "failed"
            JOB["exit_code"] = 1
            JOB["error"] = str(error)
            JOB["qc_report"] = report
            JOB["qc_passed"] = bool(report and report.get("status") == "passed")
    finally:
        with JOB_LOCK:
            JOB["running"] = False
            JOB["current_step"] = None
            JOB["process"] = None
            JOB["finished_at"] = time.time()


def start_job(
    kind: str,
    config_path: Path,
    steps: list[str],
    step_options: dict[str, Any] | None = None,
) -> None:
    existing_states = load_step_states(config_path)
    existing_completed = [
        code
        for code, state in existing_states.items()
        if state.get("completed")
    ]
    with JOB_LOCK:
        if JOB["running"]:
            raise RuntimeError("已有任务正在运行")
        JOB.update(
            {
                "running": True,
                "kind": kind,
                "status": "running",
                "current_step": None,
                "completed_steps": existing_completed,
                "logs": [],
                "started_at": time.time(),
                "finished_at": None,
                "exit_code": None,
                "config_path": str(config_path),
                "cancel_requested": False,
                "process": None,
                "error": None,
                "failed_step": None,
                "gradient_selection": load_gradient_selection_for_config(config_path),
            }
        )
    thread = threading.Thread(
        target=run_commands,
        args=(kind, config_path, steps, step_options),
        daemon=True,
    )
    thread.start()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/config")
def api_config():
    requested = request.args.get("path", "").strip()
    path = (
        Path(requested).expanduser().resolve()
        if requested
        else (WEB_CONFIG if WEB_CONFIG.exists() else DEFAULT_CONFIG)
    )
    config, _ = load_config(path)
    report = load_qc_report_for_config(path)
    try:
        require_qc_passed(path)
        qc_valid = True
    except Exception:
        qc_valid = False
    return jsonify(
        {
            "config": config,
            "source_path": str(path),
            "suggested_save_path": str(path if path == WEB_CONFIG else WEB_CONFIG),
            "qc_valid": qc_valid,
            "qc_report": report,
            "gradient_selection": load_gradient_selection_for_config(path),
            "step_states": load_step_states(path),
            "atlas_presets": atlas_presets_for_web(),
            "steps": [
                {"code": code, "label": label} for code, label, _ in STEPS
            ],
        }
    )


@app.post("/api/load-config")
def api_load_config():
    path = Path(request.json.get("path", "")).expanduser().resolve()
    config, _ = load_config(path)
    report = load_qc_report_for_config(path)
    try:
        require_qc_passed(path)
        qc_valid = True
    except Exception:
        qc_valid = False
    return jsonify(
        {
            "config": config,
            "source_path": str(path),
            "qc_valid": qc_valid,
            "qc_report": report,
            "gradient_selection": load_gradient_selection_for_config(path),
            "step_states": load_step_states(path),
            "atlas_presets": atlas_presets_for_web(),
        }
    )


@app.post("/api/inspect")
def api_inspect():
    payload = request.get_json(force=True)
    config = payload["config"]
    config_path = payload.get("config_path") or WEB_CONFIG
    return jsonify(inspect_configuration(config, config_path))


@app.post("/api/run-step")
def api_run_step():
    payload = request.get_json(force=True)
    code = str(payload.get("step", "")).zfill(2)
    valid_codes = {step_code for step_code, _, _ in STEPS}
    if code not in valid_codes:
        raise ValueError(f"无效步骤：{code}")

    if code == "01":
        if "config" not in payload:
            raise ValueError("第1步必须提交当前网页配置")
        config_path = save_config(
            payload["config"],
            payload.get("config_path") or WEB_CONFIG,
        )
    else:
        config_path = Path(
            payload.get("config_path") or WEB_CONFIG
        ).expanduser().resolve()
        require_qc_passed(config_path)
        states = load_step_states(config_path)
        previous_code = f"{int(code) - 1:02d}"
        if not states.get(previous_code, {}).get("completed"):
            reason = states.get(previous_code, {}).get(
                "reason", "上一步尚未完成"
            )
            raise RuntimeError(
                f"第{previous_code}步未就绪：{reason}"
            )

    step_options: dict[str, Any] = {}
    if code == "08":
        step_options["generate_chinese_thesis_figures"] = bool(
            payload.get("generate_chinese_thesis_figures", False)
        )
    start_job(f"step_{code}", config_path, [code], step_options)
    return jsonify(
        {
            "ok": True,
            "step": code,
            "config_path": str(config_path),
        }
    )


@app.get("/api/status")
def api_status():
    log_from = int(request.args.get("log_from", 0))
    return jsonify(json_safe_job(log_from))


@app.post("/api/cancel")
def api_cancel():
    with JOB_LOCK:
        JOB["cancel_requested"] = True
        process = JOB.get("process")
    if process is not None and process.poll() is None:
        process.terminate()
    return jsonify({"ok": True})


@app.post("/api/choose-path")
def api_choose_path():
    payload = request.get_json(force=True)
    kind = str(payload.get("kind", "directory"))
    initial = str(payload.get("initial", "")).strip()
    title = str(payload.get("title", "选择本地路径"))
    if kind not in {"directory", "save_toml", "file"}:
        raise ValueError(f"不支持的路径选择类型：{kind}")

    # Flask handles requests on worker threads, while Tk must own the main
    # thread. Running the dialog in a short-lived helper process keeps that
    # requirement true and also prevents a modal dialog from freezing Flask.
    command = [
        str(Path(os.sys.executable).resolve()),
        str(ROOT / "fcg_path_dialog.py"),
        "--kind",
        kind,
        "--title",
        title,
    ]
    if initial:
        command.extend(["--initial", initial])
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUTF8"] = "1"
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=environment,
        creationflags=creation_flags,
        check=False,
    )
    if result.returncode != 0:
        details = result.stderr.strip() or "本地文件选择窗口启动失败"
        raise RuntimeError(details)
    selected = result.stdout.strip()
    return jsonify({"path": selected or ""})


@app.post("/api/open-output")
def api_open_output():
    payload = request.get_json(force=True)
    config_path = Path(payload.get("config_path") or WEB_CONFIG).expanduser().resolve()
    config, base = load_config(config_path)
    _, output_dir = get_project_paths(config, base)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.startfile(str(output_dir))
    return jsonify({"ok": True, "path": str(output_dir)})


@app.errorhandler(Exception)
def handle_error(error: Exception):
    return jsonify({"ok": False, "error": str(error)}), 400


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="启动本地FCG网页工作台")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        choices=["127.0.0.1"],
        help="仅允许本机回环地址，以免暴露本地文件选择与分析接口。",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    return parser.parse_args()


def server_is_ready(url: str, timeout: float = 0.8) -> bool:
    """Return True only when the local FCG app answers successfully."""
    try:
        with urllib.request.urlopen(f"{url}/api/config", timeout=timeout) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError, TimeoutError):
        return False


def open_browser_when_ready(url: str, timeout_seconds: float = 30.0) -> None:
    """Wait for Flask to bind the port before opening the browser."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if server_is_ready(url):
            webbrowser.open(url)
            return
        time.sleep(0.25)
    print(f"服务在{timeout_seconds:.0f}秒内未就绪，请查看本窗口中的错误信息。")


def main() -> None:
    args = parse_args()
    url = f"http://{args.host}:{args.port}"
    if server_is_ready(url):
        print(f"检测到FCG网页工作台已经运行：{url}")
        if not args.no_browser:
            webbrowser.open(url)
        return
    if not args.no_browser:
        threading.Thread(
            target=open_browser_when_ready,
            args=(url,),
            daemon=True,
        ).start()
    print(f"正在启动FCG网页工作台：{url}")
    print("关闭此窗口或按Ctrl+C即可停止服务。")
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
