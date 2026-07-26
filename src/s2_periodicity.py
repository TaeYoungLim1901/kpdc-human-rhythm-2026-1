"""S2 — 핵심 검정: 발생 시각 간격의 주기성만으로 인위/자연을 분리한다.

이 프로젝트의 심장. 여기서 결과가 갈린다.

논리
----
에어건 배열은 **고정 간격으로 발파**한다. 모든 발파가 검출을 트리거하지는 않지만,
검출된 것들은 여전히 **같은 위상**에 놓인다. 따라서 이벤트 간 시간 히스토그램보다
**에폭 폴딩(Rayleigh 검정)** 이 훨씬 강력하다 — 결측 발파에 강건하기 때문이다.

주 통계량 (Rayleigh)
    시행 주기 T에 대해 위상 φ_k = 2π·(t_k mod T)/T
    R = (1/N)|Σ exp(i φ_k)|,   Z = N·R²
    귀무(위상 균일) 하에서 P(Z > z) ≈ exp(-z)

귀무가설은 `S0_사전선언.md` §2 H0-a에 사전 확정되어 있다. **결과를 보고 바꾸지 않는다.**

사용::

    python src/s2_periodicity.py                 # 전 섹터
    python src/s2_periodicity.py --tmax 600      # 탐색 주기 상한(초)

입력  : data/processed/catalog_qc.parquet  (s0_ingest.py 산출)
출력  : report/S2_주기성_검정.md
        figures/S2_주기성.png
        data/processed/rayleigh_periodogram.parquet

Python 3.10+
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
REPORT = ROOT / "report"
FIGS = ROOT / "figures"

# 사전선언 §2: α = 0.01 (H0-a)
ALPHA = 0.01
# 부트스트랩 반복. 최대 Z의 경험적 귀무분포를 만든다.
N_BOOT = 400
RNG_SEED = 20260725

# 참조값. **탐색 후에만 대조한다.** 사전선언 §2 경고 참조.
#   R/V 아라온 GI건 2정(710 in^3) 펄스 간격 ≈10.8 s
#   Lee et al. 2024, doi:10.3389/fmars.2024.1370294
REFERENCE_SHOT_INTERVAL_S = 10.8

_lines: list[str] = []


def say(s: str = "") -> None:
    print(s)
    _lines.append(s)


def md_table(df: pd.DataFrame) -> str:
    """의존성 없는 마크다운 표 (pandas.to_markdown 은 tabulate 를 요구)."""
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |",
           "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, float):
                cells.append("" if pd.isna(v) else f"{v:.4g}")
            else:
                cells.append("" if v is None else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------- 통계

def rayleigh_z(t: np.ndarray, period: float) -> float:
    """에폭 폴딩 Rayleigh 통계량. 결측 발파에 강건."""
    phi = 2.0 * np.pi * np.mod(t, period) / period
    n = t.size
    if n < 3:
        return 0.0
    c, s = np.cos(phi).sum(), np.sin(phi).sum()
    return (c * c + s * s) / n


def periodogram(t: np.ndarray, periods: np.ndarray) -> np.ndarray:
    return np.array([rayleigh_z(t, p) for p in periods])


_BOOT_T: np.ndarray | None = None
_BOOT_PERIODS: np.ndarray | None = None


def _init_boot_worker(t: np.ndarray, periods: np.ndarray) -> None:
    """Windows spawn 작업자에 읽기 전용 입력을 한 번만 전달한다."""
    global _BOOT_T, _BOOT_PERIODS
    _BOOT_T = t
    _BOOT_PERIODS = periods


def _bootstrap_one(seed: int) -> float:
    if _BOOT_T is None or _BOOT_PERIODS is None:
        raise RuntimeError("부트스트랩 작업자가 초기화되지 않았다")
    rng = np.random.default_rng(seed)
    day = np.floor(_BOOT_T / 86400.0)
    offset = _BOOT_T - day * 86400.0
    shuffled = day * 86400.0 + rng.permutation(offset)
    shuffled.sort()
    return float(periodogram(shuffled, _BOOT_PERIODS).max())


def bootstrap_max_z(
    t: np.ndarray,
    periods: np.ndarray,
    n_boot: int,
    jobs: int,
    seed: int,
) -> np.ndarray:
    """귀무분포: 일(day) 안에서 도착시각을 무작위 재배치.

    일별 검출률(계절성·캠페인 구조)은 보존하고 **일 내부의 미세 시간 구조만 파괴**한다.
    단순 균일 난수로 만든 귀무는 계절성 때문에 과도하게 관대해진다.
    """
    seeds = np.random.SeedSequence(seed).generate_state(n_boot)
    if jobs == 1:
        _init_boot_worker(t, periods)
        return np.array([_bootstrap_one(int(s)) for s in seeds])

    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=jobs,
        initializer=_init_boot_worker,
        initargs=(t, periods),
    ) as pool:
        return np.asarray(pool.map(_bootstrap_one, map(int, seeds)), dtype=float)


def bh_adjust(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR 보정. NaN은 유지한다."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    valid = np.isfinite(p)
    pv = p[valid]
    if pv.size == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    adjusted = ranked * pv.size / np.arange(1, pv.size + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0.0, 1.0)
    out[valid] = restored
    return out


def ks_exponential(dt: np.ndarray) -> tuple[float, float]:
    """이벤트 간 시간의 지수분포 적합도. 척도는 데이터에서 추정(loc 고정 0)."""
    dt = dt[dt > 0]
    if dt.size < 20:
        return np.nan, np.nan
    scale = dt.mean()
    return stats.kstest(dt, "expon", args=(0.0, scale))


def fano_factor(t: np.ndarray, window_s: float = 3600.0) -> float:
    """계수 분산/평균. 포아송이면 1. >1 = 뭉침(과분산)."""
    if t.size < 20:
        return np.nan
    bins = np.arange(t.min(), t.max() + window_s, window_s)
    counts = np.histogram(t, bins=bins)[0]
    counts = counts[counts.size and slice(None)]
    m = counts.mean()
    return float(counts.var() / m) if m > 0 else np.nan


# ---------------------------------------------------------------- 실행

def analyse_sector(
    name: str,
    times_s: np.ndarray,
    periods: np.ndarray,
    jobs: int,
    seed: int,
) -> dict:
    n = times_s.size
    res: dict = {"sector": name, "n": n}
    if n < 50:
        say(f"\n### {name} — 이벤트 {n}건. 50건 미만이라 검정 생략")
        res["verdict"] = "표본부족"
        return res

    t = np.sort(times_s)
    dt = np.diff(t)

    ks_d, ks_p = ks_exponential(dt)
    ff = fano_factor(t)
    z = periodogram(t, periods)
    imax = int(np.argmax(z))
    z_max, p_best = float(z[imax]), float(periods[imax])

    null_max = bootstrap_max_z(t, periods, N_BOOT, jobs=jobs, seed=seed)
    p_emp = float((null_max >= z_max).sum() + 1) / (N_BOOT + 1)

    res |= {
        "ks_D": ks_d, "ks_p": ks_p, "fano": ff,
        "best_period_s": p_best, "rayleigh_Z": z_max,
        "p_empirical": p_emp,
        "null_Z_p99": float(np.percentile(null_max, 99)),
        "dt_median_s": float(np.median(dt)),
        "dt_p01_s": float(np.percentile(dt, 1)),
    }

    # 사전선언 §2 H0-a 기각 조건 3가지
    c1 = bool(ks_p < ALPHA)
    c2 = bool(ff > 1.5)
    c3_raw = bool(p_emp < ALPHA)
    res |= {"cond_ks": c1, "cond_fano": c2, "cond_period_raw": c3_raw}

    say(f"\n### {name}")
    say(f"- 이벤트 {n:,}건, 간격 중앙값 {np.median(dt):.2f} s (p01 {np.percentile(dt,1):.2f} s)")
    say(f"- **조건1** KS vs 지수분포: D={ks_d:.4f}, p={ks_p:.3g} → "
        f"{'✅ 기각' if c1 else '❌ 미기각'} (α={ALPHA})")
    say(f"- **조건2** Fano factor = {ff:.2f} → {'✅ >1.5' if c2 else '❌ ≤1.5'}")
    say(f"- **조건3** Rayleigh 최대 Z={z_max:.1f} @ T={p_best:.3f} s, "
        f"경험적 p={p_emp:.3g} (귀무 99%p = {res['null_Z_p99']:.1f}) → "
        f"{'✅ 원시 p 유의' if c3_raw else '❌ 원시 p 비유의'}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmax", type=float, default=300.0, help="탐색 주기 상한(초)")
    ap.add_argument("--tmin", type=float, default=2.0, help="탐색 주기 하한(초)")
    ap.add_argument("--nper", type=int, default=4000, help="주기 격자 수")
    ap.add_argument(
        "--jobs",
        type=int,
        default=max(1, min(7, (os.cpu_count() or 1) - 1)),
        help="부트스트랩 병렬 작업자 수",
    )
    args = ap.parse_args()

    src = PROC / "catalog_qc.parquet"
    if not src.exists():
        print(f"[!] 없음: {src}\n먼저 실행: python src/s0_ingest.py", file=sys.stderr)
        return 1
    df = pd.read_parquet(src)

    tcol = "_dt" if "_dt" in df else "datetime_utc"
    t = pd.to_datetime(df[tcol], utc=True, errors="coerce")
    df = df.loc[t.notna()].copy()
    t = t[t.notna()]
    sec_since = (t - t.min()).dt.total_seconds().to_numpy()

    for d in (REPORT, FIGS):
        d.mkdir(parents=True, exist_ok=True)

    periods = np.logspace(np.log10(args.tmin), np.log10(args.tmax), args.nper)

    say("# S2 — 주기성 검정 (핵심)")
    say("")
    say(f"생성 {pd.Timestamp.now(tz='UTC').isoformat()}")
    say("")
    say("> 귀무가설 H0-a는 `S0_사전선언.md` §2에 **데이터 열람 전** 확정되었다.")
    say("> H0-a: *ESE 섹터 이벤트의 발생 시각 간격 분포는 동차 포아송 과정과 구별되지 않는다.*")
    say(">")
    say("> 기각에는 세 조건이 **모두** 필요하다 — KS 기각(α=0.01), Fano>1.5, Rayleigh 유의.")
    say(f"> 주 통계량은 에폭 폴딩 Rayleigh Z. 귀무분포는 **일 내부 시각 재배치** {N_BOOT}회로 생성한다")
    say("> (일별 검출률의 계절성·캠페인 구조를 보존하기 위함).")
    say("> 10.8 s 참조값은 탐색 후에만 대조한다: Lee et al. (2024), "
        "doi:`10.3389/fmars.2024.1370294`.")
    say("")
    say(f"탐색 주기 {args.tmin}–{args.tmax} s, 격자 {args.nper}점. 전체 이벤트 {len(df):,}건.")

    if "sector" not in df:
        say("\n⚠️ `sector` 컬럼 없음 → 전체를 단일 집단으로 검정")
        results = [analyse_sector("ALL", sec_since, periods, args.jobs, RNG_SEED)]
        pgrams = {"ALL": periodogram(np.sort(sec_since), periods)}
    else:
        results, pgrams = [], {}
        for sector_i, (name, idx) in enumerate(df.groupby("sector").groups.items()):
            tt = np.sort(sec_since[df.index.get_indexer(idx)])
            results.append(
                analyse_sector(
                    str(name),
                    tt,
                    periods,
                    args.jobs,
                    RNG_SEED + sector_i,
                )
            )
            if tt.size >= 50:
                pgrams[str(name)] = periodogram(tt, periods)

    res = pd.DataFrame(results)
    if "p_empirical" in res:
        res["p_fdr_bh"] = bh_adjust(res["p_empirical"].to_numpy())
        res["cond_period"] = res["p_fdr_bh"] < ALPHA
        res["reject_H0a"] = (
            res["cond_ks"].fillna(False)
            & res["cond_fano"].fillna(False)
            & res["cond_period"].fillna(False)
        )

        say("\n---\n\n## 5개 섹터 다중비교 보정")
        say("")
        say("사전선언 §3-9 및 개정 A-1에 따라 경험적 p값에 "
            "**Benjamini–Hochberg FDR**을 적용했다.")
        say(f"부트스트랩 {N_BOOT}회의 최소 경험적 p값은 {1/(N_BOOT+1):.4g}다.")
        say("")
        say(md_table(res[[
            "sector", "p_empirical", "p_fdr_bh", "cond_ks",
            "cond_fano", "cond_period", "reject_H0a",
        ]]))

        for _, row in res.loc[res["reject_H0a"].fillna(False)].iterrows():
            r = row["best_period_s"] / REFERENCE_SHOT_INTERVAL_S
            say(f"\n- {row['sector']} 참조 대조 (탐색 **후** 수행): "
                f"검출 주기 {row['best_period_s']:.3f} s / "
                f"아라온 GI건 {REFERENCE_SHOT_INTERVAL_S} s = **{r:.3f}배**")
            if abs(r - round(r)) < 0.05 and 1 <= round(r) <= 12:
                say(f"  → 정수배 {round(r)}에 근접. 발파 중 일부만 검출을 "
                    "트리거한 패턴과 일치")
            else:
                say("  → 정수배 아님. 다른 음원 또는 다른 발파 간격일 수 있음. "
                    "**단정하지 말 것**")

    # ---- 대조 판정 (사전선언 §2) --------------------------------------
    say("\n---\n\n## 대조 판정 — 사전선언 §2 결과 해석표")

    def _find(pat: str) -> pd.Series | None:
        m = res[res["sector"].str.upper().str.replace("-", "").str.contains(pat, na=False)]
        return m.iloc[0] if len(m) else None

    ese, wnw = _find("ESE"), _find("WNW")
    if ese is not None and wnw is not None:
        a = bool(ese.get("reject_H0a", False))
        b = bool(wnw.get("reject_H0a", False))
        say(f"- ESE: H0-a {'기각' if a else '미기각'}")
        say(f"- W–NW: H0-a {'기각' if b else '미기각'}")
        say("")
        if a and not b:
            say("### ✅ 주장 성립")
            say("주기성만으로 인위 귀속이 **라벨·외부데이터·모델 없이** 독립 확인되었다.")
            say("→ 히어로 그림(양극 이면화)의 좌측 패널이 성립한다. S3으로 진행.")
        elif a and b:
            say("### ⚠️ 판별력 부족")
            say("두 섹터 모두 기각 — 주기성이 인위 신호에 특이적이지 않다.")
            say("→ 주기의 **값**이 다른지(정수배 구조 vs 무관 주기) 확인하고,")
            say("   그래도 갈리지 않으면 이 검정을 주 논거에서 보조로 강등한다.")
        else:
            say("### ⚠️ 사전등록 전역 위상 검정 미기각")
            say("ESE에서 사전등록한 전역 위상 주기성이 검출되지 않았다. **이것도 결과다.**")
            say("→ 사전선언 §4대로, 에어건 귀속을 전제가 아닌 검증 대상으로 다뤘으므로")
            say("   \"이 전역 위상 검정은 기탁자 귀속을 독립 확인하지 못했다\"로 보고한다.")
            say("→ **주기 자체가 없다고 결론내리지 않는다.** 서로 다른 캠페인의 시작 위상과")
            say("   전파 지연은 같지 않을 수 있고, 9년 전역 위상에는 훨씬 촘촘한 격자가 필요하다.")
    else:
        say("⚠️ ESE 또는 W–NW 섹터를 찾지 못함. 실제 `sector` 값:")
        say(f"  {list(res['sector'])}")
        say("  → `S0_사전선언.md` §2의 섹터명을 실제 값으로 갱신하고 재실행할 것.")

    say("\n## 요약표")
    say("")
    cols = [c for c in ["sector", "n", "ks_p", "fano", "best_period_s",
                        "rayleigh_Z", "p_empirical", "p_fdr_bh",
                        "reject_H0a"] if c in res]
    say(md_table(res[cols]))

    res.to_parquet(PROC / "s2_periodicity_results.parquet", index=False)
    pd.DataFrame(pgrams, index=pd.Index(periods, name="period_s")).to_parquet(
        PROC / "rayleigh_periodogram.parquet")

    # ---- 그림 --------------------------------------------------------
    try:
        sys.path.insert(0, str(ROOT))
        from src.style import apply_style, OKABE_ITO  # noqa: PLC0415
        import matplotlib.pyplot as plt  # noqa: PLC0415

        apply_style()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))

        comparison_colors = {"ESE": OKABE_ITO[1], "W-NW": OKABE_ITO[5]}
        for name in ("ESE", "W-NW"):
            if name not in pgrams:
                continue
            idx = df["sector"] == name if "sector" in df else slice(None)
            tt = np.sort(sec_since[df.index.get_indexer(df[idx].index)]) \
                if "sector" in df else np.sort(sec_since)
            if tt.size < 50:
                continue
            d = np.diff(tt)
            d = d[(d > 0) & (d < args.tmax)]
            ax1.hist(d, bins=np.logspace(np.log10(args.tmin), np.log10(args.tmax), 80),
                     histtype="step", lw=1.8, label=name,
                     color=comparison_colors[name], density=True)
        ax1.set_xscale("log")
        ax1.set_xlabel("이벤트 간 시간 (s)")
        ax1.set_ylabel("밀도")
        ax1.set_title("사전등록 검정은 ESE와 W–NW를 가르지 못했다")
        ax1.legend(frameon=False, fontsize=9)

        threshold_by_sector = res.set_index("sector")["null_Z_p99"].to_dict()
        for name, z in pgrams.items():
            threshold = threshold_by_sector.get(name, np.nan)
            normalized = z / threshold if np.isfinite(threshold) else z
            if name in comparison_colors:
                ax2.plot(
                    periods,
                    normalized,
                    lw=1.5,
                    label=name,
                    color=comparison_colors[name],
                    zorder=3,
                )
            else:
                ax2.plot(
                    periods,
                    normalized,
                    lw=0.7,
                    color="0.65",
                    alpha=0.35,
                    zorder=1,
                )
        ax2.axhline(1.0, color="0.25", ls="--", lw=1)
        ax2.text(periods[0], 1.0, " 섹터별 귀무 99% 경계", va="bottom",
                 fontsize=9, color="0.3")
        ax2.axvline(REFERENCE_SHOT_INTERVAL_S, color=OKABE_ITO[6], lw=1, alpha=.6)
        ax2.text(REFERENCE_SHOT_INTERVAL_S, ax2.get_ylim()[1],
                 f" 아라온 GI건 {REFERENCE_SHOT_INTERVAL_S}s", rotation=90,
                 va="top", fontsize=8, color=OKABE_ITO[6])
        ax2.set_xscale("log")
        ax2.set_xlabel("시행 주기 (s)")
        ax2.set_ylabel("Rayleigh Z / 귀무 99% 경계")
        ax2.set_title("전역 위상 검정에서 어느 섹터도 귀무경계를 넘지 못했다")
        ax2.legend(frameon=False, fontsize=9)

        p = FIGS / "S2_주기성.png"
        fig.savefig(p)
        say(f"\n그림: `{p.relative_to(ROOT)}`")
    except Exception as exc:  # noqa: BLE001
        say(f"\n⚠️ 그림 생성 실패: {exc}")

    say("\n## 한계 — 보고서에 그대로 옮길 것")
    say("- 카탈로그는 **이벤트 표**이며 파형이 아니다. 재검출·재빔포밍은 불가능하다.")
    say("- 검출 트리거가 발파마다 걸리지 않으므로 검출 주기는 실제 발파 간격의 정수배일 수 있다.")
    say("- 부트스트랩 귀무는 일 내부 재배치이므로, **일 단위보다 긴 시간척도의 구조는 귀무에 보존**된다.")
    say("  즉 계절성으로 인한 뭉침은 유의성으로 잡히지 않는다(의도된 보수적 설계).")
    say("- 주기 검출이 곧 에어건 귀속의 증명은 아니다. 고정 주기 인공 음원 전반과 양립한다.")
    say("- 전역 `t mod T`는 서로 다른 캠페인의 시작 위상과 전파 지연이 안정적이라고 가정한다.")
    say("  이 가정은 외부 운항기록·파형 없이 확인할 수 없으므로 미기각은 주기 부재의 증거가 아니다.")
    nearest = periods[int(np.abs(periods - REFERENCE_SHOT_INTERVAL_S).argmin())]
    baseline_s = float(sec_since.max() - sec_since.min())
    phase_drift = baseline_s * abs(
        1.0 / nearest - 1.0 / REFERENCE_SHOT_INTERVAL_S
    )
    say(f"- 4,000점 로그 격자의 10.8 s 최근접값은 {nearest:.9f} s이며, "
        f"9년 기준 약 {phase_drift:,.0f}주기 위상 드리프트에 해당한다.")
    say("  따라서 이 결과는 **사전등록한 유한 격자 전역 위상 검정의 미기각**으로 한정한다.")
    say("- 일별 위상을 독립 허용해 day-level Rayleigh power를 결합하는 검정은 물리적으로 더")
    say("  적합할 수 있으나, 결과 확인 뒤 추가되는 방법이므로 사용자 승인 후 S2b 민감도로 분리한다.")

    rp = REPORT / "S2_주기성_검정.md"
    rp.write_text("\n".join(_lines), encoding="utf-8")
    print(f"\n[리포트] {rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
