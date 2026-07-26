"""S2c — high-resolution exploratory day-level Rayleigh-power analysis.

S2b used the preregistered 4,000-point log-period grid.  That grid is too
coarse to resolve a 10.8 s phase within one UTC day, so S2c evaluates the
same day-level statistic on a uniform-frequency FFT grid instead.  It is an
exploratory correction and never changes the preregistered S2 result.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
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
sys.path.insert(0, str(ROOT))

from src.s2_periodicity import (  # noqa: E402
    ALPHA,
    N_BOOT,
    REFERENCE_SHOT_INTERVAL_S,
    RNG_SEED,
    bh_adjust,
    md_table,
)
from src.s2b_daylevel import prepare_selected_days  # noqa: E402
from src.style import OKABE_ITO, apply_style  # noqa: E402


DAY_SECONDS = 86_400.0
BIN_WIDTH_S = 0.05
N_TIME_BINS = int(round(DAY_SECONDS / BIN_WIDTH_S))
N_FFT = 2 * N_TIME_BINS
FREQ_STEP_HZ = 1.0 / (N_FFT * BIN_WIDTH_S)
FREQ_MIN_HZ = 1.0 / 300.0
FREQ_MAX_HZ = 1.0 / 2.0
FREQ_START = int(np.ceil(FREQ_MIN_HZ / FREQ_STEP_HZ - 1e-12))
FREQ_STOP = int(np.floor(FREQ_MAX_HZ / FREQ_STEP_HZ + 1e-12)) + 1
FREQUENCIES_HZ = np.arange(FREQ_START, FREQ_STOP, dtype=float) * FREQ_STEP_HZ

_BOOT_OFFSETS: np.ndarray | None = None
_BOOT_DAY_CODES: np.ndarray | None = None
_BOOT_DAY_COUNTS: np.ndarray | None = None


def fft_day_level_power(
    offsets_s: np.ndarray,
    day_codes: np.ndarray,
    day_counts: np.ndarray,
) -> np.ndarray:
    """Return sum_d |X_d(f)|² / N_d over the fixed high-resolution grid."""
    out = np.zeros(FREQUENCIES_HZ.size, dtype=float)
    for day_index, count in enumerate(day_counts.astype(int)):
        day_offsets = offsets_s[day_codes == day_index]
        bin_index = np.floor(day_offsets / BIN_WIDTH_S).astype(int)
        bin_index = np.clip(bin_index, 0, N_TIME_BINS - 1)
        histogram = np.bincount(bin_index, minlength=N_TIME_BINS)
        spectrum = np.fft.rfft(histogram, n=N_FFT)
        out += (np.abs(spectrum[FREQ_START:FREQ_STOP]) ** 2) / count
    return out


def _init_boot_worker(
    offsets_s: np.ndarray,
    day_codes: np.ndarray,
    day_counts: np.ndarray,
) -> None:
    global _BOOT_OFFSETS, _BOOT_DAY_CODES, _BOOT_DAY_COUNTS
    _BOOT_OFFSETS = offsets_s
    _BOOT_DAY_CODES = day_codes
    _BOOT_DAY_COUNTS = day_counts


def _bootstrap_one(seed: int) -> float:
    """Apply the same S2b offset reassignment null through the FFT path."""
    if any(value is None for value in (_BOOT_OFFSETS, _BOOT_DAY_CODES, _BOOT_DAY_COUNTS)):
        raise RuntimeError("Bootstrap worker was not initialized")
    rng = np.random.default_rng(seed)
    shuffled_offsets = rng.permutation(_BOOT_OFFSETS)
    return float(fft_day_level_power(shuffled_offsets, _BOOT_DAY_CODES, _BOOT_DAY_COUNTS).max())


def bootstrap_max_power(
    offsets_s: np.ndarray,
    day_codes: np.ndarray,
    day_counts: np.ndarray,
    n_boot: int,
    jobs: int,
    seed: int,
) -> np.ndarray:
    """Generate the maximum-statistic null on the identical FFT grid."""
    seeds = np.random.SeedSequence(seed).generate_state(n_boot)
    if jobs == 1:
        _init_boot_worker(offsets_s, day_codes, day_counts)
        return np.asarray([_bootstrap_one(int(item)) for item in seeds], dtype=float)

    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=jobs,
        initializer=_init_boot_worker,
        initargs=(offsets_s, day_codes, day_counts),
    ) as pool:
        return np.asarray(pool.map(_bootstrap_one, map(int, seeds)), dtype=float)


def analyse_combination(
    sector: str,
    sector_df: pd.DataFrame,
    min_n: int,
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
            "best_frequency_hz": np.nan,
            "best_period_s": np.nan,
            "sum_Z": np.nan,
            "p_empirical": np.nan,
            "null_sum_Z_p99": np.nan,
        }, None

    offsets, day_codes, day_counts = prepared
    observed = fft_day_level_power(offsets, day_codes, day_counts)
    best_index = int(np.argmax(observed))
    null_max = bootstrap_max_power(
        offsets,
        day_codes,
        day_counts,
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
        "best_frequency_hz": float(FREQUENCIES_HZ[best_index]),
        "best_period_s": float(1.0 / FREQUENCIES_HZ[best_index]),
        "sum_Z": observed_max,
        "p_empirical": float(((null_max >= observed_max).sum() + 1) / (n_boot + 1)),
        "null_sum_Z_p99": float(np.percentile(null_max, 99)),
    }, observed


def contrast_verdict(frame: pd.DataFrame) -> str:
    """Describe the ESE/W-NW pattern without re-adjudicating H0-a."""
    tested = frame.set_index("sector")
    ese = tested.loc["ESE"] if "ESE" in tested.index else None
    wnw = tested.loc["W-NW"] if "W-NW" in tested.index else None
    if ese is None or wnw is None or wnw["status"] != "tested":
        return "W–NW가 두 개 이상의 적격 날짜를 갖지 않아 이 하한에서 대조 판정 불가"
    ese_sig = bool(ese["p_fdr_bh"] < ALPHA)
    wnw_sig = bool(wnw["p_fdr_bh"] < ALPHA)
    if ese_sig and not wnw_sig:
        return "ESE만 탐색적으로 유의. S0 H0-a의 확인 또는 에어건 귀속 증명은 아님"
    if ese_sig and wnw_sig:
        return "ESE와 W–NW 모두 탐색적으로 유의. 기원 판별력은 없음"
    return "ESE의 탐색적 유의성 없음"


def interval_histograms(df: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, dict[str, float]]]:
    """Calculate 0.1 s inter-event histograms for the two comparison sectors."""
    bins = np.arange(5.0, 60.0 + 0.1, 0.1)
    centers = (bins[:-1] + bins[1:]) / 2.0
    histograms: dict[str, np.ndarray] = {}
    summary: dict[str, dict[str, float]] = {}
    for sector in ("ESE", "W-NW"):
        timestamp = pd.to_datetime(df.loc[df["sector"] == sector, "_dt"], utc=True)
        seconds = np.sort(timestamp.astype("int64").to_numpy(dtype=float) / 1_000_000_000.0)
        intervals = np.diff(seconds)
        counts, _ = np.histogram(intervals, bins=bins)
        histograms[sector] = counts
        total = int(counts.sum())
        peak_index = int(np.argmax(counts))
        summary[sector] = {
            "n_intervals_5_60": total,
            "peak_bin_s": float(centers[peak_index]),
            "peak_bin_count": int(counts[peak_index]),
        }
    return histograms, centers, summary


def make_periodogram_figure(results: pd.DataFrame, periodograms: dict[tuple[int, str], np.ndarray]) -> Path:
    """Create the high-resolution day-level sensitivity figure."""
    apply_style()
    import matplotlib.pyplot as plt

    min_values = sorted(results["min_n"].unique())
    periods = 1.0 / FREQUENCIES_HZ
    order = np.argsort(periods)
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
                ax.plot(periods[order], normalized[order], color=colors[sector], lw=1.1, label=sector, zorder=3)
            else:
                ax.plot(periods[order], normalized[order], color="0.65", lw=0.55, alpha=0.5, zorder=1)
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
    fig.suptitle("탐색적 고해상도 일별 위상 결합: df = 0.5 / 86,400 Hz", y=1.07)
    path = FIGS / "S2c_고해상도_일별위상.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_interval_figure(histograms: dict[str, np.ndarray], centers: np.ndarray) -> Path:
    """Create the resolution-independent inter-event interval comparison figure."""
    apply_style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.5), sharex=True, sharey=False)
    colors = {"ESE": OKABE_ITO[1], "W-NW": OKABE_ITO[5]}
    for ax, sector in zip(axes, ("ESE", "W-NW"), strict=True):
        counts = histograms[sector]
        density = counts / counts.sum() / 0.1 if counts.sum() else counts
        ax.step(centers, density, where="mid", color=colors[sector], lw=1.1)
        ax.set_ylabel("밀도 (s⁻¹)")
        ax.set_title(f"{sector} — 5–60 s 이벤트 간격 (0.1 s 빈)")
        ax.text(0.99, 0.91, "참조 주기선 없이 탐색", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color="0.35")
    axes[-1].set_xlabel("이벤트 간 시간 Δt (s)")
    fig.suptitle("격자 해상도와 독립적인 보조 증거: Δt 빗살 구조", y=1.03)
    path = FIGS / "S2c_간격히스토그램.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def s2b_resolution_diagnosis() -> dict[str, float]:
    """Calculate S2b's day-scale phase mismatch near the 10.8 s reference."""
    periods = np.logspace(np.log10(2.0), np.log10(300.0), 4000)
    nearest_index = int(np.abs(periods - REFERENCE_SHOT_INTERVAL_S).argmin())
    nearest = float(periods[nearest_index])
    local_step = float(periods[nearest_index + 1] - periods[nearest_index])
    nearest_drift = DAY_SECONDS * abs(1.0 / nearest - 1.0 / REFERENCE_SHOT_INTERVAL_S)
    one_step_drift = DAY_SECONDS * abs(
        1.0 / (REFERENCE_SHOT_INTERVAL_S + local_step) - 1.0 / REFERENCE_SHOT_INTERVAL_S
    )
    amplitude_loss = 1.0 - float(np.sinc(FREQ_MAX_HZ * BIN_WIDTH_S))
    power_loss = 1.0 - float(np.sinc(FREQ_MAX_HZ * BIN_WIDTH_S) ** 2)
    return {
        "s2b_nearest_period_s": nearest,
        "s2b_local_step_s": local_step,
        "s2b_nearest_day_drift_cycles": nearest_drift,
        "s2b_one_step_day_drift_cycles": one_step_drift,
        "sinc_amplitude_loss_pct": 100.0 * amplitude_loss,
        "sinc_power_loss_pct": 100.0 * power_loss,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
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
    args = parser.parse_args()
    if args.n_boot < 1:
        parser.error("n_boot은 1 이상이어야 한다")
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
    for directory in (PROC, REPORT, FIGS):
        directory.mkdir(parents=True, exist_ok=True)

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
                n_boot=args.n_boot,
                jobs=args.jobs,
                seed=args.seed + min_i * 100 + sector_i,
            )
            rows.append(row)
            if observed is not None:
                periodograms[(min_n, sector)] = observed

    results = pd.DataFrame(rows)
    results["p_fdr_bh"] = np.nan
    for _, index in results.groupby("min_n").groups.items():
        results.loc[index, "p_fdr_bh"] = bh_adjust(results.loc[index, "p_empirical"].to_numpy())
    results["exploratory_significant"] = results["p_fdr_bh"] < ALPHA
    results["analysis"] = "S2c_exploratory_post_hoc_fft"
    results["n_boot"] = args.n_boot
    results["seed"] = args.seed
    results["bin_width_s"] = BIN_WIDTH_S
    results["n_fft"] = N_FFT
    results["frequency_step_hz"] = FREQ_STEP_HZ
    results["n_frequency"] = FREQUENCIES_HZ.size
    results.to_parquet(PROC / "s2c_results.parquet", index=False)

    diagnosis = s2b_resolution_diagnosis()
    interval_counts, interval_centers, interval_summary = interval_histograms(df)
    periodogram_path = make_periodogram_figure(results, periodograms)
    interval_path = make_interval_figure(interval_counts, interval_centers)

    lines = [
        "# S2c — 고해상도 일별 위상 FFT 탐색 분석",
        "",
        f"생성 {pd.Timestamp.now(tz='UTC').isoformat()}",
        "",
        "> **탐색적(post-hoc) 분석이다.** S2b의 격자 해상도 한계를 진단한 뒤 추가했으며, S0 사전등록 H0-a나 S2 전역 검정의 미기각을 대체하지 않는다.",
        "> UTC 날짜 안에서만 Rayleigh power를 결합하고, 도착시각 재배치 귀무·look-elsewhere 최대통계량·BH-FDR 구조는 S2b와 동일하다.",
        "",
        "## S2b 격자 해상도 진단",
        "",
        f"- S2b 4,000점 로그 격자에서 10.8 s 최근접값은 {diagnosis['s2b_nearest_period_s']:.9f} s, 인접 격자 간격은 {diagnosis['s2b_local_step_s']:.5f} s다.",
        f"- 10.8 s에서 이 격자 한 칸은 하루 {diagnosis['s2b_one_step_day_drift_cycles']:.2f}주기 위상 드리프트에 해당하며, 실제 최근접값도 하루 {diagnosis['s2b_nearest_day_drift_cycles']:.3f}주기 어긋난다. 둘 다 검출에 필요한 0.5주기 이내 조건을 넘는다.",
        "- 따라서 S2b의 음성은 ‘일별 위상에도 주기가 없다’가 아니라, 4,000점 로그 격자에서 일별 위상을 충분히 분해하지 못했다는 결과로 정정한다. S2b 파일·결과는 삭제하지 않는다.",
        "",
        "## S2c FFT 설정",
        "",
        f"- UTC 날짜별 도착시각을 {BIN_WIDTH_S:.2f} s 빈({N_TIME_BINS:,}개)에 histogram한 뒤 {N_FFT:,}점 rFFT(2배 영패딩)를 계산했다.",
        f"- 주파수 범위 {FREQ_MIN_HZ:.9f}–{FREQ_MAX_HZ:.9f} Hz (주기 300–2 s), 균등 간격 df={FREQ_STEP_HZ:.9g} Hz, {FREQUENCIES_HZ.size:,}개 주파수다.",
        f"- 빈 적분의 sinc 진폭 감쇠는 0.5 Hz에서 {diagnosis['sinc_amplitude_loss_pct']:.3f}% (power {diagnosis['sinc_power_loss_pct']:.3f}%)로 약 0.1% 수준이므로 무시했다.",
        f"- 귀무: 날짜별 사건 수를 보존한 S2b와 같은 도착시각 offset 재배치 {args.n_boot}회. 각 반복에서도 동일 FFT 격자 최대값을 사용해 look-elsewhere를 흡수했다.",
        "",
        "## 고해상도 결과",
        "",
        md_table(results[[
            "min_n", "sector", "status", "n_events", "n_days", "best_frequency_hz",
            "best_period_s", "sum_Z", "null_sum_Z_p99", "p_empirical", "p_fdr_bh",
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
        lines.append("이제는 물리적으로 타당한 일별 주파수 해상도에서 검정했으며, 그 조건에서도 음성이다.")
    else:
        for _, row in significant.iterrows():
            ratio = float(row["best_period_s"]) / REFERENCE_SHOT_INTERVAL_S
            nearest_integer = round(ratio)
            relation = "정수배에 근접" if abs(ratio - nearest_integer) < 0.05 else "정수배에 근접하지 않음"
            lines.append(
                f"- min_n={int(row['min_n'])}, {row['sector']}: 탐색 최대 주기 "
                f"{row['best_period_s']:.6f} s / 10.8 s = {ratio:.3f}배 ({relation}). "
                "이 사후 대조는 에어건 귀속의 증명이 아니다."
            )

    lines.extend([
        "",
        "## Δt 간격 히스토그램 — 격자와 독립적인 보조 증거",
        "",
        f"- ESE: 5–60 s 범위 {int(interval_summary['ESE']['n_intervals_5_60']):,}개, 최다 0.1 s 빈 중심 {interval_summary['ESE']['peak_bin_s']:.2f} s ({int(interval_summary['ESE']['peak_bin_count'])}건)",
        f"- W–NW: 5–60 s 범위 {int(interval_summary['W-NW']['n_intervals_5_60']):,}개, 최다 0.1 s 빈 중심 {interval_summary['W-NW']['peak_bin_s']:.2f} s ({int(interval_summary['W-NW']['peak_bin_count'])}건)",
        "- 이 그림은 10.8 s 참조선을 넣지 않은 탐색용 보조 증거다. 빗살 모양의 해석은 S2c 유의성·대조군·외부 운항기록 없이 에어건 귀속으로 단정하지 않는다.",
        "",
        "## 해석과 한계",
        "",
        "- S2c는 S2b보다 물리적으로 타당한 일별 주파수 해상도를 제공하지만, 결과를 보고 추가한 **탐색적(post-hoc)** 분석이다.",
        "- 날짜별 최소 사건 수 하한은 사건이 집중된 캠페인 활동일을 선택한다. 따라서 선택 편향이 있으며 높은 하한은 W–NW 대조군의 날짜 수를 줄인다.",
        "- 카탈로그는 이벤트 표이며 원시 파형·선박 운항 기록이 없다. 유의 주기나 Δt 빗살이 관측돼도 에어건 귀속, 생태 영향, 규제 위반을 단정할 수 없다.",
        "- S0 사전등록 H0-a와 S2 전역 위상 검정의 미기각은 그대로 병기한다. S2c는 그 결론을 대체하지 않는다.",
        "",
        f"그림: `figures/{periodogram_path.name}`, `figures/{interval_path.name}`",
        "파생 결과: `data/processed/s2c_results.parquet`",
    ])
    report_path = REPORT / "S2c_고해상도_일별위상.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[결과] {PROC / 's2c_results.parquet'}")
    print(f"[그림] {periodogram_path}")
    print(f"[그림] {interval_path}")
    print(f"[리포트] {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
