"""S2b — exploratory day-level Rayleigh-power sensitivity analysis.

This file deliberately does not alter the preregistered S2 analysis.  It
combines within-UTC-day Rayleigh powers, so phase alignment is not required
between days.  Because this analysis was added after inspecting S2, every
result it produces is exploratory rather than confirmatory.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
REPORT = ROOT / "report"
FIGS = ROOT / "figures"
sys.path.insert(0, str(ROOT))

from src.s2_periodicity import (  # noqa: E402
    ALPHA,
    N_BOOT,
    REFERENCE_SHOT_INTERVAL_S,
    RNG_SEED,
    bh_adjust,
    md_table,
)
from src.style import OKABE_ITO, apply_style  # noqa: E402


_BOOT_OFFSETS: np.ndarray | None = None
_BOOT_DAY_CODES: np.ndarray | None = None
_BOOT_DAY_COUNTS: np.ndarray | None = None
_BOOT_PERIODS: np.ndarray | None = None


def day_level_power(
    offsets_s: np.ndarray,
    day_codes: np.ndarray,
    day_counts: np.ndarray,
    periods: np.ndarray,
    chunk_size: int = 64,
) -> np.ndarray:
    """Return sum_d Z_d for every trial period.

    The sparse membership matrix makes the daily cosine/sine sums explicit
    without constructing a dense day-by-event array.
    """
    n_days = day_counts.size
    membership = sparse.csr_matrix(
        (
            np.ones(offsets_s.size, dtype=float),
            (day_codes, np.arange(offsets_s.size)),
        ),
        shape=(n_days, offsets_s.size),
    )
    out = np.empty(periods.size, dtype=float)
    for start in range(0, periods.size, chunk_size):
        stop = min(start + chunk_size, periods.size)
        trial = periods[start:stop]
        phase = (2.0 * np.pi * offsets_s[:, None]) / trial[None, :]
        cosine = membership @ np.cos(phase)
        sine = membership @ np.sin(phase)
        out[start:stop] = np.sum(
            (cosine * cosine + sine * sine) / day_counts[:, None], axis=0
        )
    return out


def _init_boot_worker(
    offsets_s: np.ndarray,
    day_codes: np.ndarray,
    day_counts: np.ndarray,
    periods: np.ndarray,
) -> None:
    global _BOOT_OFFSETS, _BOOT_DAY_CODES, _BOOT_DAY_COUNTS, _BOOT_PERIODS
    _BOOT_OFFSETS = offsets_s
    _BOOT_DAY_CODES = day_codes
    _BOOT_DAY_COUNTS = day_counts
    _BOOT_PERIODS = periods


def _bootstrap_one(seed: int) -> float:
    """Use the S2 arrival-time reassignment null with the S2b statistic.

    S2 retains each event's day label and permutes the within-day offsets
    across those labels.  This preserves daily event counts while removing
    sub-day timing structure; the same reassignment is used here.
    """
    if any(value is None for value in (
        _BOOT_OFFSETS, _BOOT_DAY_CODES, _BOOT_DAY_COUNTS, _BOOT_PERIODS
    )):
        raise RuntimeError("Bootstrap worker was not initialized")
    rng = np.random.default_rng(seed)
    shuffled_offsets = rng.permutation(_BOOT_OFFSETS)
    return float(
        day_level_power(
            shuffled_offsets,
            _BOOT_DAY_CODES,
            _BOOT_DAY_COUNTS,
            _BOOT_PERIODS,
        ).max()
    )


def bootstrap_max_power(
    offsets_s: np.ndarray,
    day_codes: np.ndarray,
    day_counts: np.ndarray,
    periods: np.ndarray,
    n_boot: int,
    jobs: int,
    seed: int,
) -> np.ndarray:
    """Generate the empirical maximum-statistic null distribution."""
    seeds = np.random.SeedSequence(seed).generate_state(n_boot)
    if jobs == 1:
        _init_boot_worker(offsets_s, day_codes, day_counts, periods)
        return np.asarray([_bootstrap_one(int(item)) for item in seeds], dtype=float)

    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=jobs,
        initializer=_init_boot_worker,
        initargs=(offsets_s, day_codes, day_counts, periods),
    ) as pool:
        return np.asarray(pool.map(_bootstrap_one, map(int, seeds)), dtype=float)


def prepare_selected_days(
    sector_df: pd.DataFrame,
    min_n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Select UTC days meeting min_n and return offsets plus daily grouping."""
    daily_n = sector_df.groupby("_utc_day", observed=True).size()
    eligible = daily_n[daily_n >= min_n]
    if eligible.size < 2:
        return None

    selected = sector_df[sector_df["_utc_day"].isin(eligible.index)].copy()
    codes, dates = pd.factorize(selected["_utc_day"], sort=True)
    counts = np.bincount(codes, minlength=len(dates)).astype(float)
    offsets = selected["_utc_offset_s"].to_numpy(dtype=float)
    return offsets, codes.astype(int), counts


def analyse_combination(
    sector: str,
    sector_df: pd.DataFrame,
    min_n: int,
    periods: np.ndarray,
    n_boot: int,
    jobs: int,
    seed: int,
) -> tuple[dict[str, object], np.ndarray | None]:
    """Analyse one sector/minimum-daily-count combination."""
    prepared = prepare_selected_days(sector_df, min_n)
    total_days = int(sector_df["_utc_day"].nunique())
    if prepared is None:
        return {
            "sector": sector,
            "min_n": min_n,
            "n_events": 0,
            "n_days": 0,
            "available_days": total_days,
            "status": "qualifying_days_lt_2",
            "best_period_s": np.nan,
            "sum_Z": np.nan,
            "p_empirical": np.nan,
            "null_sum_Z_p99": np.nan,
        }, None

    offsets, day_codes, day_counts = prepared
    observed = day_level_power(offsets, day_codes, day_counts, periods)
    best_index = int(np.argmax(observed))
    null_max = bootstrap_max_power(
        offsets,
        day_codes,
        day_counts,
        periods,
        n_boot=n_boot,
        jobs=jobs,
        seed=seed,
    )
    observed_max = float(observed[best_index])
    return {
        "sector": sector,
        "min_n": min_n,
        "n_events": int(offsets.size),
        "n_days": int(day_counts.size),
        "available_days": total_days,
        "status": "tested",
        "best_period_s": float(periods[best_index]),
        "sum_Z": observed_max,
        "p_empirical": float(((null_max >= observed_max).sum() + 1) / (n_boot + 1)),
        "null_sum_Z_p99": float(np.percentile(null_max, 99)),
    }, observed


def contrast_verdict(frame: pd.DataFrame) -> str:
    """Describe the ESE/W-NW exploratory pattern without confirming H0-a."""
    tested = frame.set_index("sector")
    ese = tested.loc["ESE"] if "ESE" in tested.index else None
    wnw = tested.loc["W-NW"] if "W-NW" in tested.index else None
    if ese is None or wnw is None or wnw["status"] != "tested":
        return "W–NW가 두 개 이상의 적격 날짜를 갖지 않아 이 하한에서 대조 판정 불가"
    ese_sig = bool(ese["p_fdr_bh"] < ALPHA)
    wnw_sig = bool(wnw["p_fdr_bh"] < ALPHA)
    if ese_sig and not wnw_sig:
        return "ESE만 탐색적으로 유의. 사전등록 H0-a의 확인 또는 귀속 증명은 아님"
    if ese_sig and wnw_sig:
        return "ESE와 W–NW 모두 탐색적으로 유의. 기원 판별력은 없음"
    return "ESE의 탐색적 유의성 없음"


def make_figure(
    periods: np.ndarray,
    periodograms: dict[tuple[int, str], np.ndarray],
    results: pd.DataFrame,
) -> Path:
    """Create the static sensitivity plot from calculated S2b periodograms."""
    apply_style()
    import matplotlib.pyplot as plt

    min_values = sorted(results["min_n"].unique())
    fig, axes = plt.subplots(1, len(min_values), figsize=(5.1 * len(min_values), 4.3), sharey=True)
    if len(min_values) == 1:
        axes = [axes]
    colors = {"ESE": OKABE_ITO[1], "W-NW": OKABE_ITO[5]}
    for ax, min_n in zip(axes, min_values, strict=True):
        section = results[results["min_n"] == min_n].set_index("sector")
        for sector in sorted(section.index):
            pgram = periodograms.get((int(min_n), sector))
            if pgram is None:
                continue
            threshold = float(section.loc[sector, "null_sum_Z_p99"])
            normalized = pgram / threshold if np.isfinite(threshold) else pgram
            if sector in colors:
                ax.plot(periods, normalized, color=colors[sector], lw=1.5, label=sector, zorder=3)
            else:
                ax.plot(periods, normalized, color="0.65", lw=0.7, alpha=0.55, zorder=1)
        ax.axhline(1.0, color="0.25", ls="--", lw=1)
        ax.axvline(REFERENCE_SHOT_INTERVAL_S, color=OKABE_ITO[6], lw=1, alpha=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("시행 주기 (s)")
        ax.set_title(f"일별 최소 사건 수 {min_n}")
        ax.text(0.02, 0.03, "점선: 섹터별 귀무 99% 경계", transform=ax.transAxes,
                fontsize=8, color="0.3")
        if min_n == min_values[0]:
            ax.legend(frameon=False, fontsize=9, loc="upper left")
    axes[0].set_ylabel("ΣZ_d / 귀무 99% 경계")
    fig.suptitle("탐색적 일별 위상 결합: 일 사이 위상 일치는 요구하지 않음", y=1.07)
    path = FIGS / "S2b_일별위상.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tmax", type=float, default=300.0, help="탐색 주기 상한(초)")
    parser.add_argument("--tmin", type=float, default=2.0, help="탐색 주기 하한(초)")
    parser.add_argument("--nper", type=int, default=4000, help="주기 격자 수")
    parser.add_argument("--n-boot", type=int, default=N_BOOT, help="경험적 귀무 반복 수")
    parser.add_argument("--seed", type=int, default=RNG_SEED, help="난수 시드")
    parser.add_argument(
        "--min-n",
        type=int,
        nargs="+",
        default=[20, 50, 100],
        help="날짜별 최소 사건 수 민감도 하한",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=max(1, min(7, (os.cpu_count() or 1) - 1)),
        help="부트스트랩 병렬 작업자 수",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="기존 S2b 결과의 관측 periodogram만 다시 계산해 그림을 생성",
    )
    args = parser.parse_args()
    if args.tmin <= 0 or args.tmax <= args.tmin or args.nper < 2 or args.n_boot < 1:
        parser.error("tmin > 0, tmax > tmin, nper >= 2, n_boot >= 1 이어야 한다")
    if any(value < 3 for value in args.min_n):
        parser.error("min_n은 Rayleigh 통계량을 위해 3 이상이어야 한다")

    source = PROC / "catalog_qc.parquet"
    if not source.exists():
        print(f"[!] 없음: {source}\n먼저 실행: python src/s0_ingest.py", file=sys.stderr)
        return 1
    df = pd.read_parquet(source)
    tcol = "_dt" if "_dt" in df else "datetime_utc"
    timestamp = pd.to_datetime(df[tcol], utc=True, errors="coerce")
    df = df.loc[timestamp.notna()].copy()
    timestamp = timestamp[timestamp.notna()]
    if "sector" not in df:
        print("[!] `sector` 열이 없어 5개 섹터 비교를 수행할 수 없다", file=sys.stderr)
        return 1

    df["_utc_day"] = timestamp.dt.floor("D").to_numpy()
    df["_utc_offset_s"] = (
        timestamp.dt.hour * 3600 + timestamp.dt.minute * 60
        + timestamp.dt.second + timestamp.dt.microsecond / 1_000_000
    ).to_numpy(dtype=float)
    periods = np.logspace(np.log10(args.tmin), np.log10(args.tmax), args.nper)
    for directory in (PROC, REPORT, FIGS):
        directory.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        result_path = PROC / "s2b_daylevel_results.parquet"
        if not result_path.exists():
            print(f"[!] 없음: {result_path}", file=sys.stderr)
            return 1
        results = pd.read_parquet(result_path)
        expected = {"tmin_s": args.tmin, "tmax_s": args.tmax, "n_periods": args.nper}
        for column, expected_value in expected.items():
            values = results[column].dropna().unique() if column in results else []
            if len(values) != 1 or not np.isclose(float(values[0]), expected_value):
                print(f"[!] 결과와 현재 {column} 설정이 다르다. 원 설정으로 실행할 것", file=sys.stderr)
                return 1
        periodograms: dict[tuple[int, str], np.ndarray] = {}
        for _, row in results[results["status"] == "tested"].iterrows():
            sector = str(row["sector"])
            min_n = int(row["min_n"])
            prepared = prepare_selected_days(df[df["sector"].astype(str) == sector], min_n)
            if prepared is None:
                continue
            offsets, day_codes, day_counts = prepared
            periodograms[(min_n, sector)] = day_level_power(
                offsets, day_codes, day_counts, periods
            )
        figure_path = make_figure(periods, periodograms, results)
        print(f"[그림] {figure_path}")
        return 0

    rows: list[dict[str, object]] = []
    periodograms: dict[tuple[int, str], np.ndarray] = {}
    sectors = sorted(df["sector"].dropna().astype(str).unique())
    for min_i, min_n in enumerate(sorted(set(args.min_n))):
        for sector_i, sector in enumerate(sectors):
            sector_df = df[df["sector"].astype(str) == sector]
            row, observed = analyse_combination(
                sector,
                sector_df,
                min_n,
                periods,
                n_boot=args.n_boot,
                jobs=args.jobs,
                seed=args.seed + min_i * 100 + sector_i,
            )
            rows.append(row)
            if observed is not None:
                periodograms[(min_n, sector)] = observed

    results = pd.DataFrame(rows)
    results["p_fdr_bh"] = np.nan
    for min_n, index in results.groupby("min_n").groups.items():
        results.loc[index, "p_fdr_bh"] = bh_adjust(results.loc[index, "p_empirical"].to_numpy())
    results["exploratory_significant"] = results["p_fdr_bh"] < ALPHA
    results["analysis"] = "S2b_exploratory_post_hoc"
    results["n_boot"] = args.n_boot
    results["seed"] = args.seed
    results["tmin_s"] = args.tmin
    results["tmax_s"] = args.tmax
    results["n_periods"] = args.nper
    results.to_parquet(PROC / "s2b_daylevel_results.parquet", index=False)

    figure_path = make_figure(periods, periodograms, results)
    lines = [
        "# S2b — 일별 위상 Rayleigh power 탐색적 민감도 분석",
        "",
        f"생성 {pd.Timestamp.now(tz='UTC').isoformat()}",
        "",
        "> **탐색적(post-hoc) 분석이다.** S2 전역 위상 검정 결과를 본 뒤 추가했으므로 확증 검정이 아니다.",
        "> S2의 사전등록 전역 `t mod T` 검정을 대체하지 않고 병기한다. S2 H0-a 판정은 그대로 ESE·W–NW 모두 미기각이다.",
        "> UTC 날짜 안에서만 위상을 계산해 `Z_d=N_d R_d²`를 구하고, 주기별 결합 통계량은 `Σ Z_d`이다. 날짜 사이 위상 일치는 요구하지 않는다.",
        "> 경험적 귀무는 S2와 같은 도착시각 재배치(날짜별 사건 수 보존)로 생성했고, 각 반복에서 주기 격자 최대값을 사용했다.",
        "",
        "## 설정",
        "",
        f"- 탐색 주기: {args.tmin:g}–{args.tmax:g} s, 로그 격자 {args.nper:,}점",
        f"- 경험적 귀무: {args.n_boot:,}회, 시드 {args.seed}, 섹터·하한별 최대 통계량",
        f"- 날짜별 최소 사건 수 민감도: {', '.join(str(value) for value in sorted(set(args.min_n)))}",
        f"- 다중비교: 각 최소 사건 수 하한 안에서 5개 섹터의 경험적 p값에 BH-FDR (α={ALPHA})",
        "",
        "## 결과",
        "",
        md_table(results[[
            "min_n", "sector", "status", "n_events", "n_days", "best_period_s",
            "sum_Z", "null_sum_Z_p99", "p_empirical", "p_fdr_bh",
            "exploratory_significant",
        ]]),
        "",
        "## ESE(검정) 대 W–NW(대조) 탐색 판정",
        "",
    ]
    for min_n in sorted(results["min_n"].unique()):
        lines.append(f"- min_n={min_n}: {contrast_verdict(results[results['min_n'] == min_n])}")

    significant = results[results["exploratory_significant"].fillna(False)]
    lines.extend([
        "",
        "## 10.8 s 참조값 대조 — 탐색 완료 후 수행",
        "",
    ])
    if significant.empty:
        lines.append("BH-FDR 유의 조합이 없어 10.8 s와의 수치 대조를 수행하지 않았다.")
    else:
        for _, row in significant.iterrows():
            ratio = float(row["best_period_s"]) / REFERENCE_SHOT_INTERVAL_S
            lines.append(
                f"- min_n={int(row['min_n'])}, {row['sector']}: 탐색 최대 주기 "
                f"{row['best_period_s']:.3f} s / 10.8 s = {ratio:.3f}배. "
                "이 사후 대조는 귀속의 증명이 아니다."
            )

    lines.extend([
        "",
        "## 해석과 한계",
        "",
        "- 이 분석은 결과를 본 뒤 추가한 **탐색적(post-hoc) 민감도 분석**이다. 유의성이 나와도 S0 사전등록 H0-a를 확증하거나 대체하지 않는다.",
        "- 날짜별 최소 사건 수 하한은 활동이 집중된 날짜를 선택한다. 따라서 캠페인 활동일 선택 편향이 생길 수 있으며, 하한 간 일관성 자체도 확증 증거가 아니다.",
        "- 적격 날짜가 두 개 미만인 조합은 검정하지 않았다. 이는 특히 W–NW의 높은 min_n에서 대조 검정력을 제한한다.",
        "- 카탈로그는 이벤트 표이며 원시 파형·선박 운항 기록이 없다. 주기 패턴이 관측되어도 에어건 귀속이나 생태·규제 영향을 단정할 수 없다.",
        "- S2 전역 검정은 ESE·W–NW 모두 미기각으로 남는다. S2b는 전역 위상 안정성 가정의 민감도를 보여 주는 보조 분석일 뿐이다.",
        "",
        f"그림: `figures/{figure_path.name}`",
        f"파생 결과: `data/processed/s2b_daylevel_results.parquet`",
    ])
    report_path = REPORT / "S2b_일별위상_민감도.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[결과] {PROC / 's2b_daylevel_results.parquet'}")
    print(f"[그림] {figure_path}")
    print(f"[리포트] {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
