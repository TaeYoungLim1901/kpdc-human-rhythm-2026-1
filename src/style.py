"""Global matplotlib style for the KPDC competition entry.

Every plotting script MUST do::

    from src.style import apply_style, OKABE_ITO
    apply_style()

Rationale for each setting is in ``공통_보고서_및_시각화_가이드.md``.

Python 3.10+ / matplotlib >= 3.6
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Colourblind-safe categorical palette (Okabe & Ito).
# Never use tab20 or ad-hoc colours for categories.
OKABE_ITO: list[str] = [
    "#000000",  # black
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
]

# Colourmap policy. Rainbow maps distort data through non-uniform perceptual
# gradients and are unreadable to colourblind viewers.
# Crameri, Shephard & Heron (2020) Nat. Commun. 11:5444, doi:10.1038/s41467-020-19160-7
CMAP_SEQUENTIAL = "viridis"
CMAP_DIVERGING = "RdBu_r"
FORBIDDEN_CMAPS = frozenset({"jet", "rainbow", "hsv", "nipy_spectral", "gist_rainbow"})

# Korean font candidates, in preference order.
# NanumGothic is OFL-licensed and can be vendored for reproducibility;
# Malgun Gothic ships with Windows.
_KO_FONT_CANDIDATES = ("NanumGothic", "Malgun Gothic", "AppleGothic", "NanumBarunGothic")

_VENDORED_FONT = Path(__file__).resolve().parent.parent / "fonts" / "NanumGothic.ttf"


def _resolve_korean_font() -> str | None:
    """Return the name of an available Korean font, registering a vendored one if present."""
    if _VENDORED_FONT.exists():
        try:
            mpl.font_manager.fontManager.addfont(str(_VENDORED_FONT))
            return mpl.font_manager.FontProperties(fname=str(_VENDORED_FONT)).get_name()
        except Exception as exc:  # noqa: BLE001 - font registration is best-effort
            warnings.warn(f"vendored font registration failed: {exc}", stacklevel=2)

    installed = {f.name for f in mpl.font_manager.fontManager.ttflist}
    for name in _KO_FONT_CANDIDATES:
        if name in installed:
            return name
    return None


def apply_style(font_size: int = 11, *, strict_korean: bool = False) -> None:
    """Apply the project-wide plotting style.

    Parameters
    ----------
    font_size
        Base font size. Keep consistent across every figure in the report;
        mixed font sizes are an immediate amateur signal.
    strict_korean
        If True, raise instead of warning when no Korean font is found.
    """
    font = _resolve_korean_font()
    if font is None:
        msg = (
            "No Korean font found. Korean labels will render as tofu boxes. "
            "Install NanumGothic, or place NanumGothic.ttf in ./fonts/."
        )
        if strict_korean:
            raise RuntimeError(msg)
        warnings.warn(msg, stacklevel=2)
        font = mpl.rcParams["font.family"][0]

    plt.rcParams.update(
        {
            "font.family": font,
            # CRITICAL: Korean fonts map the minus sign differently from the
            # matplotlib default. Without this, every negative value in polar
            # data (temperature, latitude, dB) renders with a broken sign.
            "axes.unicode_minus": False,
            "font.size": font_size,
            "axes.titlesize": font_size + 1,
            "axes.titleweight": "bold",
            "axes.labelsize": font_size,
            "legend.fontsize": font_size - 1,
            "xtick.labelsize": font_size - 1,
            "ytick.labelsize": font_size - 1,
            # Remove chartjunk.
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.axisbelow": True,
            # Categorical colour cycle.
            "axes.prop_cycle": mpl.cycler(color=OKABE_ITO[1:]),
            # Output quality. Judges may print in greyscale.
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "figure.autolayout": False,
            "figure.constrained_layout.use": True,
        }
    )


def check_cmap(name: str) -> str:
    """Reject perceptually non-uniform colourmaps at call time."""
    if name in FORBIDDEN_CMAPS:
        raise ValueError(
            f"colormap {name!r} is forbidden (non-uniform gradient, colourblind-unsafe). "
            f"Use {CMAP_SEQUENTIAL!r} for sequential or {CMAP_DIVERGING!r} for diverging."
        )
    return name


def diverging_norm(vcenter: float = 0.0, **kw):
    """TwoSlopeNorm centred on zero.

    An off-centre diverging colourmap is a classic error that a domain judge
    spots in three seconds. Always use this for anomaly plots.
    """
    from matplotlib.colors import TwoSlopeNorm

    return TwoSlopeNorm(vcenter=vcenter, **kw)


def label_line_ends(ax, x, y, text: str, **kw) -> None:
    """Label a series at its right end instead of using a legend.

    With four or fewer series, direct labelling reads better than a legend and
    is the fastest visual signal separating professional from amateur figures.
    """
    ax.text(x[-1], y[-1], f" {text}", va="center", ha="left", **kw)


if __name__ == "__main__":
    # Smoke test: verifies Korean glyphs AND the minus sign, which is the
    # failure mode that only shows up on negative axes.
    import numpy as np

    apply_style()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    x = np.linspace(0, 10, 100)
    ax.plot(x, -5 * np.sin(x), color=OKABE_ITO[5])
    ax.set_title("한글 폰트 및 음수 부호 검증")
    ax.set_xlabel("시간 (일)")
    ax.set_ylabel("음압 편차 (Pa)")
    ax.axhline(0, color="0.6", lw=0.8)
    out = Path(__file__).resolve().parent.parent / "figures" / "_font_smoke_test.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}")
    print("확인: 제목/축 라벨의 한글이 □로 보이지 않는가? y축 음수에 '-'가 정상인가?")
