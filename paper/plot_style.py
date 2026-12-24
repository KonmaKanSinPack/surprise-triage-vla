"""
共享绘图样式配置：优先使用本机 LaTeX（Times + Computer Modern 嵌入式 Type 1 字体）渲染矢量图，
与 ICML 2027 官方样例的纯 Type 1 字体要求保持一致；若运行环境未安装 LaTeX，则回退到 TrueType 嵌入。
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt

_SHIM_DIRS: list[Path] = []
_USE_TEX_ACTIVE = False


def _find_latex_bin_dir() -> Path | None:
    env_bin = os.environ.get("PDFLATEX_BIN")
    if env_bin and Path(env_bin).exists():
        return Path(env_bin).parent
    which_latex = shutil.which("latex")
    if which_latex:
        return Path(which_latex).parent
    home = Path.home()
    candidates = [
        home / "Downloads" / "TinyTeX" / "bin" / "windows" / "latex.exe",
        home / "AppData" / "Roaming" / "TinyTeX" / "bin" / "windows" / "latex.exe",
        Path(r"C:\texlive\2026\bin\windows\latex.exe"),
        Path(r"C:\texlive\2025\bin\windows\latex.exe"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand.parent
    return None


def _cleanup_shims() -> None:
    for d in _SHIM_DIRS:
        shutil.rmtree(d, ignore_errors=True)
    _SHIM_DIRS.clear()


atexit.register(_cleanup_shims)


def configure_icml_plot_style(
    font_size: float = 9.5,
    title_size: float = 10.2,
    label_size: float = 9.5,
    legend_size: float = 8.0,
) -> bool:
    """启用纯嵌入式 Type 1 Times 样式（有 LaTeX 时），返回是否启用 usetex。"""
    global _USE_TEX_ACTIVE
    base_rc: Dict[str, object] = {
        "font.size": font_size,
        "axes.titlesize": title_size,
        "axes.labelsize": label_size,
        "legend.fontsize": legend_size,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    bin_dir = _find_latex_bin_dir()
    if bin_dir is not None and os.environ.get("ICML_PLOT_NO_TEX") != "1":
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
        shim = Path(tempfile.mkdtemp(prefix="icml-tex-shim-"))
        (shim / "type1cm.sty").write_text("\\ProvidesPackage{type1cm}\n", encoding="utf-8")
        (shim / "type1ec.sty").write_text("\\ProvidesPackage{type1ec}\n", encoding="utf-8")
        (shim / "underscore.sty").write_text(
            "\\ProvidesPackage{underscore}\n\\DeclareOption*{}\\ProcessOptions\n",
            encoding="utf-8",
        )
        _SHIM_DIRS.append(shim)
        os.environ["TEXINPUTS"] = str(shim) + os.pathsep + os.environ.get("TEXINPUTS", "")
        base_rc.update({
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Times"],
            "text.latex.preamble": r"\usepackage{amsmath}",
        })
        _USE_TEX_ACTIVE = True
    else:
        _USE_TEX_ACTIVE = False
    plt.rcParams.update(base_rc)
    return _USE_TEX_ACTIVE


def fmt_lbl(text: str) -> str:
    """在启用 usetex 时转义普通文本中的 %、& 与 en-dash，确保 Type 1 与非 TeX 均正常显示。"""
    if not _USE_TEX_ACTIVE:
        return text
    out = text.replace("–", "--").replace("—", "---")
    out = out.replace(r"\%", "__PCT__").replace("%", r"\%").replace("__PCT__", r"\%")
    out = out.replace(r"\&", "__AMP__").replace("&", r"\&").replace("__AMP__", r"\&")
    return out


def save_figure_outputs(fig, out_dir: Path, fig_dir: Path, stem: str, save_png: bool = True) -> None:
    """保存纯矢量 PDF 到输出目录与论文图目录；仅当非 usetex 或本机有 dvipng 时同步导出 PNG 预览。"""
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    if save_png and (not _USE_TEX_ACTIVE or shutil.which("dvipng") is not None):
        fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=220)
        fig.savefig(fig_dir / f"{stem}.png", bbox_inches="tight", dpi=220)
