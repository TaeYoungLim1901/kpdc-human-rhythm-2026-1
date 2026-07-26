"""S4 — S1 보정·S2c null·S3 구조를 연결하는 정적 히어로 그림.

The research question remains unchanged.  This figure deliberately puts the
null periodicity result first and preserves it beside the clustering result;
it is not a source-attribution figure.

Usage::

    .venv\\Scripts\\python.exe src/s4_hero.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
REPORT = ROOT / "report"
FIGS = ROOT / "figures"

SECTOR_COLORS = {
    "ESE": "#E69F00",
    "NE": "#56B4E9",
    "S": "#009E73",
    "W-NW": "#CC79A7",
    "WSW": "#0072B2",
}
_lines: list[str] = []


def say(text: str = "") -> None:
    print(text)
    _lines.append(text)


def md_table(df: pd.DataFrame, digits: int = 4) -> str:
    lines = [
        "| " + " | ".join(str(column) for column in df.columns) + " |",
        "|" + "|".join("---" for _ in df.columns) + "|",
    ]
    for _, row in df.iterrows():
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                cells.append("" if pd.isna(value) else f"{value:.{digits}g}")
            else:
                cells.append("" if pd.isna(value) else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"필수 S1/S2c/S3 산출물 없음: {path}")
    return path


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    effort = pd.read_parquet(require(PROC / "annual_detection_effort.parquet"))
    s2c = pd.read_parquet(require(PROC / "s2c_results.parquet"))
    s3 = pd.read_parquet(require(PROC / "s3_clustering_results.parquet"))
    with require(PROC / "s1_capability_metadata.json").open(encoding="utf-8") as handle:
        s1_metadata = json.load(handle)
    summary = pd.read_parquet(require(PROC / "s3_cluster_summary.parquet"))
    return effort, s2c, s3, s1_metadata, summary


def make_figure(
    effort: pd.DataFrame,
    s2c: pd.DataFrame,
    s3: pd.DataFrame,
    s1_metadata: dict,
) -> Path:
    sys.path.insert(0, str(ROOT))
    from src.style import OKABE_ITO, apply_style  # noqa: PLC0415
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # noqa: PLC0415

    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), gridspec_kw={"width_ratios": [1.0, .9, 1.25]})
    fig.suptitle(
        "보정 뒤에도 에어건 주기성은 검출되지 않았다 — 그러나 방향별 특징의 군집 구조는 남았다",
        fontsize=16,
        fontweight="bold",
        y=1.03,
    )

    # S1: observed time is a precondition, not a result to be compared naively.
    ax = axes[0]
    years = effort["year"].to_numpy()
    eligible = effort["trend_eligible"].to_numpy()
    observed_colors = np.where(eligible, OKABE_ITO[3], "0.72")
    ax.bar(years, effort["observed_days"], color=observed_colors, width=.72)
    ax.bar(
        years,
        effort["gap_days"],
        bottom=effort["observed_days"],
        color="0.86",
        width=.72,
        label="7일 이상 연속 무검출",
    )
    ax.set_ylim(0, 380)
    ax.set_xticks(years)
    ax.tick_params(axis="x", rotation=45)
    ax.set_ylabel("일수")
    ax.set_title("S1  보정 없이는 이 판정 자체가 불가능")
    threshold = float(s1_metadata["common_threshold_pa"])
    ax.text(
        .02,
        .97,
        "초록: 추세 사용 HDF 노출일\n회색: 7일 이상 연속 무검출\n\n유효 5개년 · 공통 임계\n"
        f"≥ {threshold:.5f} Pa\n불변 부분카탈로그 1,847건",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": .96, "pad": 5},
    )

    # S2c: all min_n=20 sectors were tested under a high-resolution null.
    ax = axes[1]
    tested = s2c.loc[s2c["min_n"].eq(20) & s2c["status"].eq("tested")].copy()
    tested = tested.sort_values("p_fdr_bh")
    y = np.arange(len(tested))
    colors = [SECTOR_COLORS[str(value)] for value in tested["sector"]]
    ax.hlines(y, 0, tested["p_fdr_bh"], color=colors, lw=2)
    ax.scatter(tested["p_fdr_bh"], y, color=colors, s=55, zorder=3)
    ax.axvline(.05, color="black", lw=1.1, ls="--")
    ax.text(.052, .98, "FDR 0.05", transform=ax.get_xaxis_transform(), fontsize=8, va="top")
    ax.set_xlim(0, 1.02)
    ax.set_yticks(y, tested["sector"])
    ax.set_xlabel("BH-FDR q-value (낮을수록 귀무 기각에 가까움)")
    ax.set_title("S2c  고해상도 주기성 검정도 모두 비유의")
    ax.text(
        .02,
        .03,
        "85,825개 주파수 탐색\n날짜 내 재배치 400회\n최소 q = 0.648 (W–NW)\nESE q = 0.860",
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": .96, "pad": 5},
    )

    # S3: clustering is shown as a structure, not re-labelled as human/natural.
    ax = axes[2]
    for label in sorted(s3["hdbscan_cluster"].unique()):
        mask = s3["hdbscan_cluster"].eq(label)
        color = "0.72" if label == -1 else OKABE_ITO[(int(label) + 1) % len(OKABE_ITO)]
        label_text = "미분류" if label == -1 else f"군집 {label}"
        ax.scatter(s3.loc[mask, "umap_1"], s3.loc[mask, "umap_2"], s=9, alpha=.70,
                   color=color, label=label_text, linewidths=0)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("S3  방향별 물리 특징은 부분적으로 군집화")
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
    ax.text(
        .98,
        .03,
        "HDBSCAN: 5군집 + 미분류 8.6%\n제공 sector와 ARI = 0.411\n귀속 라벨로 해석하지 않음",
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": .96, "pad": 5},
    )
    inset = inset_axes(ax, width="43%", height="35%", loc="lower left", borderpad=1.3)
    table = pd.crosstab(s3["sector"], s3["hdbscan_cluster"]).sort_index()
    image = inset.imshow(table.to_numpy(), cmap="viridis", aspect="auto")
    inset.set_xticks(np.arange(table.shape[1]), ["N" if v == -1 else str(v) for v in table.columns], fontsize=6)
    inset.set_yticks(np.arange(table.shape[0]), table.index, fontsize=6)
    inset.set_title("sector × 군집", fontsize=7)
    for row in range(table.shape[0]):
        for col in range(table.shape[1]):
            value = int(table.iat[row, col])
            color = "white" if value > table.to_numpy().max() * .55 else "black"
            inset.text(col, row, str(value), ha="center", va="center", fontsize=5, color=color)
    fig.colorbar(image, ax=inset, fraction=.08, pad=.04)

    fig.text(
        .5,
        -.02,
        "자료: KPDC KOPRI-KPDC-00003159 v1 (2017–2026). S1은 v1 HDF 노출일과 공통 완전성 임계로 보정; "
        "S2c는 탐색적 보조 분석이며 H0-a를 재판정하지 않음; S3 sector는 사후 외부 평가에만 사용.",
        ha="center",
        va="top",
        fontsize=8.5,
    )
    out = FIGS / "S4_히어로_보정_null_군집.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    for directory in (REPORT, FIGS):
        directory.mkdir(parents=True, exist_ok=True)
    effort, s2c, s3, s1_metadata, summary = load_inputs()
    out = make_figure(effort, s2c, s3, s1_metadata)

    hdb = summary.loc[summary["method"].eq("HDBSCAN")]
    noise = hdb.loc[hdb["cluster"].eq("-1")].iloc[0]
    tested = s2c.loc[s2c["min_n"].eq(20) & s2c["status"].eq("tested")]
    min_q = float(tested["p_fdr_bh"].min())
    ese_q = float(tested.loc[tested["sector"].eq("ESE"), "p_fdr_bh"].iloc[0])

    say("# S4 — 히어로 그림 프레임")
    say("")
    say("> 제목: **인간의 리듬을 찾지 못한 9년 — 남극 인프라사운드의 검출능력 보정과 군집 구조**")
    say("> 연구 질문은 `AGENTS.md` §2 원문을 유지한다. 이 그림은 연구 질문의 음성 1절을 숨기지 않고, S3의")
    say("> 군집 결과를 인위/자연 귀속으로 확대하지 않는다.")
    say("")
    say("## 한 장의 결론")
    say("")
    say("**보정 뒤에도 에어건 주기성은 검출되지 않았다.** 그러나 관측능력 불변 1,847건에서는")
    say("방향·지속시간·일관성·속도·진폭의 조합이 5개 군집과 8.6% 미분류 구조를 보였다.")
    say("이는 발생원 귀속이 아니라, 다음 검증에서 다뤄야 할 재현 가능한 카탈로그 구조다.")
    say("")
    say("## 세 패널의 역할")
    say("")
    say("1. **S1 전제** — HDF 노출일 공백과 공통 완전성 임계(0.03090 Pa)를 먼저 보여준다.")
    say("   보정 없이는 연도·소스 구성을 비교하거나 이 결론을 말할 수 없다.")
    say("2. **S2c null** — 85,825개 주파수의 날짜 내 재배치 검정에서 min_n=20의 다섯 sector 모두")
    say(f"   BH-FDR 비유의(최소 q={min_q:.3f}, ESE q={ese_q:.3f})임을 삭제하지 않고 남긴다.")
    say("3. **S3 구조** — `sector` 비입력 HDBSCAN은 5개 군집과 미분류 8.6%를 만들었고, 제공 sector와")
    say("   ARI=0.411이다. 이는 방위 라벨의 부분적 재현이지 인위/자연 라벨의 확인이 아니다.")
    say("")
    say("## S3 수치")
    say("")
    say(md_table(hdb[["cluster", "n", "share_pct", "dominant_sector", "sector_purity_pct"]]))
    say("")
    say(f"- 미분류: **{int(noise['n']):,}건** ({noise['share_pct']:.1f}%). 화산 기원은 파형·진원·동시 지진 자료가 없어 **INFERRED**다.")
    say("- `app_velocity_ms <300` 9건은 별도 HDBSCAN 계열이 아니며, 기존 군집/미분류에 분산한다.")
    say("")
    say("## 규약 준수")
    say("")
    say("- 정적 1×3 small multiples; 애니메이션 없음.")
    say("- `src/style.py`의 한글·음수·Okabe-Ito/viridis 규약을 사용하고 `dpi=200`, `bbox_inches='tight'`로 저장.")
    say("- S2/S2c null 패널을 보존했으며, S3 결과로 그것을 덮어쓰지 않는다.")
    say("- 자료: KPDC `KOPRI-KPDC-00003159`; 원본 CSV·이벤트 단위 파생 데이터는 공개 저장소에 재배포하지 않는다.")
    say("")
    say(f"그림: `{out.relative_to(ROOT)}`")
    report_path = REPORT / "S4_히어로_프레임.md"
    report_path.write_text("\n".join(_lines), encoding="utf-8")
    print(f"[리포트] {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
