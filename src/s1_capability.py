"""S1 — 검출능력 보정과 추세 분석용 불변 부분카탈로그 생성.

두 교란을 추세 분석보다 먼저 고정한다.

1. 관측 공백: 7일 이상 연속 무검출 구간을 가동 중단 후보로 보고 연도별
   ``log(observed_days)`` offset을 만든다.
2. 검출 임계: v1의 유효 5개년별 ``log10(peak_pressure_Pa)`` 분포에
   maximum-curvature(MAXC) + 0.2 dex 보정을 적용하고, 가장 높은 임계 이상만
   capability-invariant subcatalog로 남긴다.

v2는 20 Hz BDF 구간이 추가된 설정 변경 자료이므로 추세에는 섞지 않고,
검출률 민감도 사례로만 정량화한다.

사용::

    python src/s1_capability.py

입력:
    data/processed/catalog_qc.parquet
    data/raw/00003159/KIS_infrasound_transient_catalog_2017-2026_v2.csv

출력:
    data/processed/annual_detection_effort.parquet
    data/processed/completeness_by_year.parquet
    data/processed/capability_invariant_catalog.parquet
    data/processed/s1_capability_metadata.json
    report/S1_검출능력_보정.md
    figures/S1_검출능력.png
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "00003159"
PROC = ROOT / "data" / "processed"
REPORT = ROOT / "report"
FIGS = ROOT / "figures"

GAP_MIN_DAYS = 7
MAJOR_GAP_DAYS = 365
MAXC_BIN_WIDTHS = (0.04, 0.05, 0.06)
MAXC_CORRECTION_DEX = 0.20
MIN_EVENTS_FOR_MAXC = 200

_lines: list[str] = []


def say(text: str = "") -> None:
    print(text)
    _lines.append(text)


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = [
        "| " + " | ".join(cols) + " |",
        "|" + "|".join("---" for _ in cols) + "|",
    ]
    for _, row in df.iterrows():
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                cells.append("" if pd.isna(value) else f"{value:.5g}")
            else:
                cells.append("" if pd.isna(value) else str(value))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def gap_blocks(daily: pd.Series, min_days: int = GAP_MIN_DAYS) -> pd.DataFrame:
    """연속 무검출 구간을 반환한다. 일별 검출 수는 전체 기간으로 reindex되어야 한다."""
    zero = daily.eq(0)
    group_id = zero.ne(zero.shift()).cumsum()
    rows: list[dict] = []
    for _, block in daily.groupby(group_id):
        if block.iloc[0] == 0 and len(block) >= min_days:
            rows.append(
                {
                    "start": block.index[0],
                    "end": block.index[-1],
                    "days": int(len(block)),
                }
            )
    return pd.DataFrame(rows)


def build_effort(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    dt = pd.to_datetime(df["_dt"], utc=True, errors="raise")
    dates = pd.DatetimeIndex(dt.dt.floor("D"))
    full_index = pd.date_range(dates.min(), dates.max(), freq="D", tz="UTC")
    daily = pd.Series(1, index=dates).resample("D").sum().reindex(full_index, fill_value=0)
    gaps = gap_blocks(daily)

    gap_mask = pd.Series(False, index=full_index)
    major_mask = pd.Series(False, index=full_index)
    for row in gaps.itertuples(index=False):
        gap_mask.loc[row.start:row.end] = True
        if row.days >= MAJOR_GAP_DAYS:
            major_mask.loc[row.start:row.end] = True

    rows = []
    for year, year_daily in daily.groupby(daily.index.year):
        idx = year_daily.index
        calendar_days = int(len(idx))
        gap_days = int(gap_mask.loc[idx].sum())
        observed_days = calendar_days - gap_days
        event_count = int(year_daily.sum())
        full_calendar_year = calendar_days in (365, 366)
        major_gap_overlap = bool(major_mask.loc[idx].any())
        trend_eligible = full_calendar_year and not major_gap_overlap and year <= 2025
        rows.append(
            {
                "year": int(year),
                "calendar_days_in_scope": calendar_days,
                "zero_detection_days": int(year_daily.eq(0).sum()),
                "gap_days": gap_days,
                "observed_days": observed_days,
                "coverage_fraction": observed_days / calendar_days,
                "event_count": event_count,
                "events_per_observed_day": event_count / observed_days,
                "log_observed_days": float(np.log(observed_days)),
                "major_gap_overlap": major_gap_overlap,
                "full_calendar_year": full_calendar_year,
                "trend_eligible": trend_eligible,
            }
        )
    return pd.DataFrame(rows), daily, gaps


def maxc_threshold(log_pressure: np.ndarray, bin_width: float) -> tuple[float, float]:
    """비누적 빈도분포의 최빈 bin 중심(MAXC)과 +0.2 dex 보정값을 반환한다."""
    values = np.asarray(log_pressure, dtype=float)
    values = values[np.isfinite(values)]
    lo = np.floor(values.min() / bin_width) * bin_width
    hi = np.ceil(values.max() / bin_width) * bin_width + bin_width
    edges = np.arange(lo, hi + bin_width / 2, bin_width)
    counts, edges = np.histogram(values, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2
    mode = float(centers[int(np.argmax(counts))])
    return mode, mode + MAXC_CORRECTION_DEX


def estimate_completeness(
    df: pd.DataFrame,
    effort: pd.DataFrame,
) -> tuple[pd.DataFrame, float]:
    work = df.copy()
    work["year"] = pd.to_datetime(work["_dt"], utc=True).dt.year
    work["log10_peak_pressure"] = np.log10(work["peak_pressure_Pa"])
    eligible = set(effort.loc[effort["trend_eligible"], "year"].astype(int))

    rows: list[dict] = []
    for year in sorted(eligible):
        values = work.loc[work["year"].eq(year), "log10_peak_pressure"].dropna().to_numpy()
        if len(values) < MIN_EVENTS_FOR_MAXC:
            continue
        thresholds = []
        modes = []
        for width in MAXC_BIN_WIDTHS:
            mode, corrected = maxc_threshold(values, width)
            modes.append(mode)
            thresholds.append(corrected)
        conservative_log = max(thresholds)
        rows.append(
            {
                "year": year,
                "n_events": len(values),
                "maxc_mode_log10_median": float(np.median(modes)),
                "threshold_log10_min": min(thresholds),
                "threshold_log10_median": float(np.median(thresholds)),
                "threshold_log10_max": conservative_log,
                "threshold_pa_conservative": 10**conservative_log,
            }
        )

    result = pd.DataFrame(rows)
    if result.empty:
        raise RuntimeError("완전성 임계를 계산할 유효 연도가 없다")
    common_threshold_pa = float(result["threshold_pa_conservative"].max())
    return result, common_threshold_pa


def compare_v2(v1: pd.DataFrame) -> dict:
    path = RAW / "KIS_infrasound_transient_catalog_2017-2026_v2.csv"
    if not path.exists():
        return {"available": False}
    v2 = pd.read_csv(path, encoding="utf-8-sig")
    if "source_channel" not in v2:
        raise RuntimeError("v2에 source_channel 컬럼이 없다")
    bdf = v2.loc[v2["source_channel"].eq("BDF")].copy()
    hdf = v2.loc[v2["source_channel"].eq("HDF")].copy()
    bdf_dt = pd.to_datetime(bdf["datetime_utc"], utc=True, errors="raise")
    v1_dt = pd.to_datetime(v1["_dt"], utc=True, errors="raise")
    v2_dt = pd.to_datetime(v2["datetime_utc"], utc=True, errors="raise")

    compare_cols = [
        "datetime_utc", "year", "julday", "duration_s", "coherence",
        "back_azimuth_deg", "app_velocity_ms", "snr", "peak_pressure_Pa", "sector",
    ]
    v1_compare = v1.copy()
    v1_compare["datetime_utc"] = pd.to_datetime(
        v1_compare["_dt"], utc=True
    ).dt.strftime("%Y-%m-%dT%H:%M:%S")
    v1_hash = np.sort(
        pd.util.hash_pandas_object(v1_compare[compare_cols], index=False).to_numpy()
    )
    hdf_hash = np.sort(
        pd.util.hash_pandas_object(hdf[compare_cols], index=False).to_numpy()
    )

    annual = {}
    for year in sorted(bdf_dt.dt.year.unique()):
        base = int(v1_dt.dt.year.eq(year).sum())
        total = int(v2_dt.dt.year.eq(year).sum())
        annual[str(int(year))] = {
            "v1_hdf_events": base,
            "v2_all_events": total,
            "bdf_added_events": total - base,
            "increase_fraction": total / base - 1,
        }
    base_2021_2022 = int(v1_dt.dt.year.isin([2021, 2022]).sum())
    total_2021_2022 = int(v2_dt.dt.year.isin([2021, 2022]).sum())
    return {
        "available": True,
        "v1_rows": len(v1),
        "v2_rows": len(v2),
        "hdf_rows": len(hdf),
        "bdf_rows": len(bdf),
        "hdf_matches_v1_physical_fields": bool(np.array_equal(v1_hash, hdf_hash)),
        "bdf_start_utc": bdf_dt.min().isoformat(),
        "bdf_end_utc": bdf_dt.max().isoformat(),
        "annual": annual,
        "v1_2021_2022_events": base_2021_2022,
        "v2_2021_2022_events": total_2021_2022,
        "increase_2021_2022_fraction": total_2021_2022 / base_2021_2022 - 1,
    }


def make_figure(
    df: pd.DataFrame,
    effort: pd.DataFrame,
    completeness: pd.DataFrame,
    common_threshold_pa: float,
) -> Path:
    sys.path.insert(0, str(ROOT))
    from src.style import OKABE_ITO, apply_style  # noqa: PLC0415
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.patches import Patch  # noqa: PLC0415
    from matplotlib.ticker import FixedLocator, FixedFormatter  # noqa: PLC0415

    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    years = effort["year"].to_numpy()
    ax1.bar(
        years,
        effort["observed_days"],
        color=np.where(effort["trend_eligible"], OKABE_ITO[3], "0.75"),
        label="offset에 반영한 관측일",
    )
    ax1.bar(
        years,
        effort["gap_days"],
        bottom=effort["observed_days"],
        color=OKABE_ITO[6],
        alpha=0.75,
        label="7일 이상 연속 무검출",
    )
    ax1.set_ylim(0, 380)
    ax1.set_xticks(years)
    ax1.tick_params(axis="x", rotation=45)
    ax1.set_ylabel("일수")
    ax1.set_title("v1 HDF 공백 873일을 연도별 offset으로 분리")
    ax1.legend(
        handles=[
            Patch(facecolor=OKABE_ITO[3], label="추세 사용 HDF 노출일"),
            Patch(facecolor="0.75", label="추세 제외 HDF 노출일"),
            Patch(facecolor=OKABE_ITO[6], alpha=0.75, label="7일 이상 연속 무검출"),
        ],
        frameon=False,
        fontsize=8,
        loc="center right",
    )

    plot_df = df.copy()
    plot_df["year"] = pd.to_datetime(plot_df["_dt"], utc=True).dt.year
    eligible_years = completeness["year"].astype(int).tolist()
    bins = np.logspace(
        np.log10(plot_df["peak_pressure_Pa"].min()),
        np.log10(plot_df["peak_pressure_Pa"].max()),
        70,
    )
    for i, year in enumerate(eligible_years):
        values = plot_df.loc[plot_df["year"].eq(year), "peak_pressure_Pa"]
        ax2.hist(
            values,
            bins=bins,
            histtype="step",
            density=True,
            lw=1.5,
            color=OKABE_ITO[1 + i % 7],
            label=str(year),
        )
    ax2.axvline(common_threshold_pa, color="black", ls="--", lw=1.5)
    ax2.annotate(
        f"공통 임계\n{common_threshold_pa:.4f} Pa",
        xy=(common_threshold_pa, ax2.get_ylim()[1] * 0.55),
        xytext=(common_threshold_pa * 2.0, ax2.get_ylim()[1] * 0.78),
        arrowprops={"arrowstyle": "-", "color": "black", "lw": 1},
        ha="left",
        va="center",
        fontsize=9,
    )
    ax2.set_xscale("log")
    ticks = [0.002, 0.005, 0.01, 0.03, 0.1, 0.5]
    ax2.xaxis.set_major_locator(FixedLocator(ticks))
    ax2.xaxis.set_major_formatter(
        FixedFormatter(["0.002", "0.005", "0.01", "0.03", "0.1", "0.5"])
    )
    ax2.xaxis.set_minor_formatter(FixedFormatter([]))
    ax2.set_xlabel("최대 음압 섭동 (Pa)")
    ax2.set_ylabel("밀도")
    ax2.set_title("최악 연도 완전성 임계 이상만 추세에 사용")
    ax2.legend(frameon=False, fontsize=8, ncol=2)

    out = FIGS / "S1_검출능력.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    source = PROC / "catalog_qc.parquet"
    if not source.exists():
        print(f"[!] 없음: {source}\n먼저 실행: python src/s0_ingest.py", file=sys.stderr)
        return 1
    for directory in (PROC, REPORT, FIGS):
        directory.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(source)
    effort, _, gaps = build_effort(df)
    completeness, common_threshold_pa = estimate_completeness(df, effort)

    trend_years = set(effort.loc[effort["trend_eligible"], "year"].astype(int))
    years = pd.to_datetime(df["_dt"], utc=True).dt.year
    invariant = df.loc[
        df["peak_pressure_Pa"].ge(common_threshold_pa)
        & years.isin(trend_years)
    ].copy()
    invariant["trend_year"] = pd.to_datetime(invariant["_dt"], utc=True).dt.year
    invariant["completeness_threshold_pa"] = common_threshold_pa

    complete_counts = invariant.groupby("trend_year").size()
    effort["complete_event_count"] = (
        effort["year"].map(complete_counts).fillna(0).astype(int)
    )
    effort["complete_events_per_observed_day"] = (
        effort["complete_event_count"] / effort["observed_days"]
    )

    sensitivity = compare_v2(df)

    effort_path = PROC / "annual_detection_effort.parquet"
    completeness_path = PROC / "completeness_by_year.parquet"
    invariant_path = PROC / "capability_invariant_catalog.parquet"
    effort.to_parquet(effort_path, index=False)
    completeness.to_parquet(completeness_path, index=False)
    invariant.to_parquet(invariant_path, index=False)

    metadata = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "input": {
            "path": str(source.relative_to(ROOT)),
            "sha256": sha256(source),
            "kpdc_entry_id": "KOPRI-KPDC-00003159",
            "doi": "10.22663/KOPRI-KPDC-00003159",
        },
        "parameters": {
            "gap_min_days": GAP_MIN_DAYS,
            "major_gap_days": MAJOR_GAP_DAYS,
            "maxc_bin_widths_log10": MAXC_BIN_WIDTHS,
            "maxc_correction_dex": MAXC_CORRECTION_DEX,
            "min_events_for_maxc": MIN_EVENTS_FOR_MAXC,
        },
        "common_threshold_pa": common_threshold_pa,
        "trend_eligible_years": sorted(trend_years),
        "output_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (effort_path, completeness_path, invariant_path)
        },
        "v2_sensitivity": sensitivity,
    }
    metadata_path = PROC / "s1_capability_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    say("# S1 — 검출능력 보정")
    say("")
    say(f"생성 {metadata['generated_at']}")
    say("")
    say("> 추세를 계산하기 전에 관측일 offset, v1 한정, 공통 완전성 임계를 고정했다.")
    say("> **보정 전 연도별 건수나 추세는 결과로 해석하지 않는다.**")

    say("\n## 1. 관측 노력 offset")
    say("")
    say("7일 이상 연속 무검출을 관측 공백 후보로 정의했다. 실제 가동 로그가 없으므로")
    say("이 노출량은 카탈로그 자체에서 추론한 값이며 **INFERRED**다.")
    say("")
    effort_view = effort[[
        "year", "calendar_days_in_scope", "gap_days", "observed_days",
        "coverage_fraction", "event_count", "log_observed_days",
        "major_gap_overlap", "trend_eligible",
    ]].copy()
    say(md_table(effort_view))
    say("")
    say(f"- 장기 공백 {len(gaps)}개, 합계 **{int(gaps['days'].sum())}일**")
    say(f"- 추세 사용 연도: **{', '.join(map(str, sorted(trend_years)))}**")
    say("- 365일 이상 공백과 겹치는 2017·2018·2021·2022, 부분연도 2026은 제외했다.")
    say("- 이후 연도별 count GLM의 offset은 반드시 `log_observed_days`를 사용한다.")

    say("\n## 2. 음압 완전성 임계")
    say("")
    say("유효 연도별 `log10(peak_pressure_Pa)` 비누적 빈도분포의 최빈 bin(MAXC)에")
    say(f"+{MAXC_CORRECTION_DEX:.1f} dex를 더했다. bin 폭 "
        f"{', '.join(map(str, MAXC_BIN_WIDTHS))} dex 민감도 중 가장 보수적인 값을 사용했다.")
    say("방법 선례: Wiemer & Wyss (2000), *BSSA* 90(4), 859–869, "
        "doi:`10.1785/0119990114`.")
    say("")
    say(md_table(completeness))
    say("")
    say(f"- 연도 간 최악 임계: **{common_threshold_pa:.5f} Pa**")
    say(f"- 불변 부분카탈로그: **{len(invariant):,}건** "
        f"(v1 전체 {len(df):,}건의 {len(invariant)/len(df)*100:.1f}%)")
    say("- 이 임계는 지진학적 완전성 개념을 음압 카탈로그에 차용한 진단값이다.")
    say("  음압 분포가 Gutenberg–Richter 법칙을 따른다고 가정하지 않으며, "
        "절대적 검출확률 100%를 뜻하지 않는다.")

    say("\n## 3. v2 설정 변경 민감도")
    if sensitivity["available"]:
        say(f"- v2 HDF **{sensitivity['hdf_rows']:,}건**은 `event_id` 제외 "
            f"물리·시간 필드 기준 v1과 "
            f"{'일치 ✅' if sensitivity['hdf_matches_v1_physical_fields'] else '불일치 ❌'}")
        say(f"- BDF **{sensitivity['bdf_rows']:,}건**, "
            f"**{sensitivity['bdf_start_utc']} ~ {sensitivity['bdf_end_utc']}**")
        for year, values in sensitivity["annual"].items():
            say(f"- {year}: v1 HDF {values['v1_hdf_events']:,}건 → "
                f"v2 합계 {values['v2_all_events']:,}건 "
                f"(BDF +{values['bdf_added_events']:,}, "
                f"**+{values['increase_fraction']*100:.1f}%**)")
        say(f"- 2021–2022 합계 v1 {sensitivity['v1_2021_2022_events']:,}건 → "
            f"v2 {sensitivity['v2_2021_2022_events']:,}건 "
            f"(**+{sensitivity['increase_2021_2022_fraction']*100:.1f}%**)")
        say("- 따라서 추세에는 v2를 섞지 않고 v1만 사용한다.")
    else:
        say("- ⚠️ v2 파일 없음 — 설정 변경 민감도를 계산하지 못했다.")

    figure_path = make_figure(df, effort, completeness, common_threshold_pa)
    say(f"\n그림: `{figure_path.relative_to(ROOT)}`")

    say("\n## 4. 산출물")
    for path in (effort_path, completeness_path, invariant_path, metadata_path):
        say(f"- `{path.relative_to(ROOT)}`")

    say("\n## 5. H0-b 진행 조건")
    say("- 관측일 offset: ✅")
    say("- 20 Hz BDF 에폭 배제(v1만 사용): ✅")
    say("- 최악 연도 완전성 임계 적용: ✅")
    say("- **H0-b 검정 가능.** 단, H0-a 미기각으로 ESE=인위 라벨은 독립 확인되지 않았다.")
    say("  따라서 인위 비율 추세를 계산하려면 먼저 비지도 분류 결과로 귀속을 재검토해야 한다.")

    report_path = REPORT / "S1_검출능력_보정.md"
    report_path.write_text("\n".join(_lines), encoding="utf-8")
    print(f"\n[리포트] {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
