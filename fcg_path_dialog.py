from __future__ import annotations

import argparse
from pathlib import Path
import tkinter as tk
from tkinter import filedialog


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FCG本地路径选择窗口")
    parser.add_argument("--kind", choices=["directory", "save_toml", "file"], required=True)
    parser.add_argument("--initial", default="")
    parser.add_argument("--title", default="选择本地路径")
    return parser.parse_args()


def initial_location(value: str) -> tuple[Path, str]:
    if not value.strip():
        return ROOT, ""
    path = Path(value).expanduser()
    if path.is_dir():
        return path.resolve(), ""
    if path.parent.is_dir():
        return path.parent.resolve(), path.name
    return ROOT, path.name


def main() -> None:
    args = parse_args()
    initial_dir, initial_file = initial_location(args.initial)

    root = tk.Tk()
    # Keep an invisible but mapped owner window. A withdrawn Tk owner can make
    # the Windows common dialog appear behind the browser on some systems.
    root.geometry("1x1+0+0")
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    try:
        root.attributes("-alpha", 0.0)
    except tk.TclError:
        pass
    root.lift()
    root.focus_force()
    root.update()
    try:
        if args.kind == "directory":
            selected = filedialog.askdirectory(
                parent=root,
                title=args.title,
                initialdir=str(initial_dir),
                mustexist=True,
            )
        elif args.kind == "save_toml":
            selected = filedialog.asksaveasfilename(
                parent=root,
                title=args.title,
                initialdir=str(initial_dir),
                initialfile=initial_file or "fcg_config_web.toml",
                defaultextension=".toml",
                filetypes=[("TOML配置", "*.toml")],
            )
        else:
            selected = filedialog.askopenfilename(
                parent=root,
                title=args.title,
                initialdir=str(initial_dir),
                filetypes=[
                    ("支持的文件", "*.toml *.csv *.tsv *.xls *.xlsx *.txt *.node *.nv"),
                    ("TOML配置", "*.toml"),
                    ("表格文件", "*.csv *.tsv *.xls *.xlsx"),
                    ("文本或节点文件", "*.txt *.node"),
                    ("所有文件", "*.*"),
                ],
            )
    finally:
        root.destroy()
    print(selected or "", flush=True)


if __name__ == "__main__":
    main()
