"""S0 — 카탈로그 수집, 스키마 발견, QC.

CSV를 처음 여는 스크립트. 스키마를 **가정하지 않고 발견한다**.
S0 사전선언 §6의 확인 항목을 전부 자동으로 점검하고 리포트를 쓴다.

사용::

    python src/s0_ingest.py

입력  : data/raw/00003159/KIS_infrasound_transient_catalog_2017-2026_v{1,2}.csv
        data/raw/00003159/KIS_array_stations.csv
        data/raw/00003159/README.md
출력  : data/processed/catalog_qc.parquet
        report/S0_스키마_리포트.md
        figures/S0_관측공백.png

Python 3.10+
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera import Check

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "00003159"
PROC = ROOT / "data" / "processed"
REPORT = ROOT / "report"
FIGS = ROOT / "figures"

# 사전선언에서 확정된 기대값. 어긋나면 리포트에 경고로 남긴다.
EXPECTED_ROWS_V1 = 22_750
EXPECTED_COLS = [
    "event_id", "datetime_utc", "year", "julday", "duration_s",
    "coherence", "back_azimuth_deg", "app_velocity_ms", "snr",
    "peak_pressure_Pa", "sector",
]
STATION_LAT, STATION_LON = -74.61795, 164.21925
SNR_MASK_THRESHOLD = 1e3

_lines: list[str] = []


def say(s: str = "") -> None:
    print(s)
    _lines.append(s)


def md_table(df: pd.DataFrame) -> str:
    """의존성 없는 마크다운 표. pandas.to_markdown 은 tabulate 를 요구하므로 쓰지 않는다."""
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |",
           "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(out)


def sanity_checks(df: pd.DataFrame) -> None:
    """물리적으로 불가능한 값 탐지. 발견 즉시 보고서 QC 절에 옮긴다."""
    say("\n### 물리 타당성 점검 (QC)")
    flags = 0

    if "snr" in df:
        s = df["snr"].dropna()
        # SNR 은 선형비. 1e3 을 넘으면 60 dB 초과로 인프라사운드 트랜지언트에서 비현실적.
        for thr in (1e3, 1e6, 1e12):
            n = int((s > thr).sum())
            if n:
                say(f"- ⚠️ `snr` > {thr:.0e} 인 이벤트 **{n}건** (최대 {s.max():.3g})")
                flags += 1
                break
        if s.max() > 1e12:
            say("  → **물리적으로 불가능하다.** 오버플로 또는 0-분모 나눗셈 산출물로 추정된다.")
            say("  → 조치: 상한 임계로 마스킹하고 **제거 건수를 보고서에 명시**한다. 조용히 지우지 않는다.")
            bad = df.loc[df["snr"] > 1e12, ["event_id", "datetime_utc", "snr", "sector"]]
            say("")
            say(md_table(bad.head(10)))

    if "app_velocity_ms" in df:
        v = df["app_velocity_ms"].dropna()
        # 평면파 겉보기(trace) 속도는 음속(≈330 m/s) 이상이어야 한다.
        n_sub = int((v < 300).sum())
        if n_sub:
            say(f"- ⚠️ `app_velocity_ms` < 300 m/s 인 이벤트 **{n_sub}건** "
                f"({n_sub/len(v)*100:.1f}%), 최소 {v.min():.0f}")
            say("  → 원거리 평면파라면 겉보기 속도는 음속(≈330 m/s) 이상이어야 한다.")
            say("  → 국지 음원·강풍·비평면 파면 가능성. **군집화에서 별도 계열로 나오는지 확인할 것**")
            flags += 1

    if "coherence" in df:
        c = df["coherence"].dropna()
        say(f"- `coherence` 최솟값 {c.min():.2f} — **검출 임계로 보인다(하드 컷).**")
        say("  → 선택 효과다. 임계 미만 신호는 카탈로그에 존재하지 않는다. 한계 절에 명시할 것")

    dup = df["datetime_utc"].duplicated(keep=False)
    if dup.any():
        d = df.loc[dup].sort_values("datetime_utc")
        say(f"- 동일 타임스탬프 이벤트 **{int(dup.sum())}건**")
        cols = [c for c in ["event_id", "datetime_utc", "back_azimuth_deg", "sector", "snr"]
                if c in d.columns]
        say("")
        say(md_table(d[cols].head(12)))
        say("  → 방위가 다르면 동시 도래(서로 다른 음원), 같으면 중복 레코드다. 위 표로 판별할 것")
        flags += 1

    if flags == 0:
        say("- 특이사항 없음")


def load(path: Path) -> pd.DataFrame:
    """구분자·인코딩을 추정해서 읽는다. KPDC 파일 규약이 문서화되어 있지 않다."""
    for enc in ("utf-8-sig", "utf-8", "cp949", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc, sep=None, engine="python")
            say(f"  읽기 성공: encoding={enc}, 구분자 자동추정, shape={df.shape}")
            return df
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    raise RuntimeError(f"파싱 실패: {path}")


def validate_schema_contract(df: pd.DataFrame) -> None:
    """v1의 기계 판독 가능한 스키마 계약. 실패하면 산출물을 만들지 않는다."""
    schema = pa.DataFrameSchema(
        {
            "event_id": pa.Column(str, Check.str_matches(r"^KIS\d{5}$"), nullable=False),
            "datetime_utc": pa.Column(str, nullable=False),
            "year": pa.Column(int, Check.in_range(2017, 2026), nullable=False),
            "julday": pa.Column(int, Check.in_range(1, 366), nullable=False),
            "duration_s": pa.Column(float, Check.gt(0), nullable=False),
            "coherence": pa.Column(float, Check.in_range(0, 1), nullable=False),
            "back_azimuth_deg": pa.Column(float, Check.in_range(0, 359), nullable=False),
            "app_velocity_ms": pa.Column(int, Check.in_range(250, 500), nullable=False),
            "snr": pa.Column(float, Check.ge(0), nullable=False),
            "peak_pressure_Pa": pa.Column(float, Check.gt(0), nullable=False),
            "sector": pa.Column(str, Check.isin(["ESE", "NE", "S", "W-NW", "WSW"]),
                                nullable=False),
        },
        strict=True,
        coerce=False,
        unique=["event_id"],
        name="KOPRI-KPDC-00003159-v1",
    )
    schema.validate(df, lazy=True)
    say("- pandera 스키마 계약: ✅ (11열·범위·event_id 고유성)")


def add_qc_columns(df: pd.DataFrame) -> pd.DataFrame:
    """원값은 보존하고 분석용 마스킹 열과 중복 구조를 명시적으로 추가한다."""
    out = df.copy()
    out["snr_qc_flag"] = out["snr"].gt(SNR_MASK_THRESHOLD)
    out["snr_qc"] = out["snr"].mask(out["snr_qc_flag"])
    out["duplicate_timestamp_count"] = out.groupby("datetime_utc")["event_id"].transform("size")
    say(f"- 분석용 `snr_qc`: >{SNR_MASK_THRESHOLD:.0f}인 "
        f"{int(out['snr_qc_flag'].sum())}건을 NaN 마스킹(원본 `snr` 보존)")
    say(f"- `duplicate_timestamp_count` 추가: >1인 행 "
        f"{int(out['duplicate_timestamp_count'].gt(1).sum())}건")
    return out


def describe_schema(df: pd.DataFrame, name: str) -> None:
    say(f"\n### {name} — 스키마")
    say("")
    say("| 컬럼 | dtype | 결측 | 결측% | 고유값 | 예시 |")
    say("|---|---|---|---|---|---|")
    for c in df.columns:
        s = df[c]
        na = int(s.isna().sum())
        ex = s.dropna().iloc[0] if s.notna().any() else "—"
        ex = str(ex)[:28]
        say(f"| `{c}` | {s.dtype} | {na} | {na / len(df) * 100:.2f}% | {s.nunique()} | {ex} |")

    extra = [c for c in df.columns if c not in EXPECTED_COLS]
    missing = [c for c in EXPECTED_COLS if c not in df.columns]
    if extra:
        say(f"\n⚠️ README에 없던 컬럼: {extra}")
    if missing:
        say(f"\n⚠️ README에 있으나 파일에 없는 컬럼: {missing}")


def numeric_ranges(df: pd.DataFrame) -> None:
    say("\n### 수치 범위")
    say("")
    say("| 컬럼 | min | p01 | median | p99 | max |")
    say("|---|---|---|---|---|---|")
    for c in df.select_dtypes("number").columns:
        s = df[c].dropna()
        if s.empty:
            continue
        say(f"| `{c}` | {s.min():.4g} | {s.quantile(.01):.4g} | {s.median():.4g} "
            f"| {s.quantile(.99):.4g} | {s.max():.4g} |")

    # 사전선언 §6 점검
    if "back_azimuth_deg" in df:
        b = df["back_azimuth_deg"].dropna()
        ok = (b >= 0).all() and (b < 360).all()
        say(f"\n- `back_azimuth_deg` 범위 [0,360): {'✅' if ok else '❌ 범위 이탈'}")
    if "coherence" in df:
        c = df["coherence"].dropna()
        ok = (c >= 0).all() and (c <= 1).all()
        say(f"- `coherence` 범위 [0,1]: {'✅' if ok else '❌ 범위 이탈'}")
    if "peak_pressure_Pa" in df:
        p = df["peak_pressure_Pa"].dropna()
        # README: 약 0.001–0.5 Pa, 중앙값 ≈0.017
        say(f"- `peak_pressure_Pa` 중앙값 {p.median():.4f} Pa "
            f"(README 기대 ≈0.017) {'✅' if 0.010 <= p.median() <= 0.030 else '⚠️ 불일치'}")


def check_time(df: pd.DataFrame) -> pd.DataFrame:
    say("\n### 시간축 정합")
    dt = pd.to_datetime(df["datetime_utc"], utc=True, errors="coerce")
    bad = int(dt.isna().sum())
    say(f"- 파싱 실패: {bad}건")
    df = df.assign(_dt=dt)

    if "year" in df:
        mism = int((dt.dt.year != df["year"]).sum())
        say(f"- `year` 불일치: {mism}건 {'✅' if mism == 0 else '❌'}")
    if "julday" in df:
        mism = int((dt.dt.dayofyear != df["julday"]).sum())
        say(f"- `julday` 불일치: {mism}건 {'✅' if mism == 0 else '❌'}")

    mono = bool(dt.is_monotonic_increasing)
    say(f"- 시간순 정렬: {'✅' if mono else '⚠️ 비정렬 (event_id는 시간순이라고 README에 기재)'}")
    say(f"- 범위: {dt.min()} ~ {dt.max()}")
    dup_after_first = int(dt.duplicated().sum())
    dup_rows = int(dt.duplicated(keep=False).sum())
    dup_groups = int(dt[dt.duplicated(keep=False)].nunique())
    say(f"- 동일 타임스탬프: {dup_groups}개 그룹 / {dup_rows}행 "
        f"(첫 행 이후 중복 {dup_after_first}행)")
    return df


def find_gaps(df: pd.DataFrame, min_days: int = 7) -> pd.DataFrame:
    """검출이 0인 연속 구간 = 관측 공백 후보."""
    say(f"\n### 관측 공백 (검출 0이 {min_days}일 이상 연속)")
    daily = df.set_index("_dt").resample("D").size()
    full = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D", tz="UTC"),
                         fill_value=0)
    zero = full == 0
    grp = (zero != zero.shift()).cumsum()
    gaps = []
    for _, blk in full.groupby(grp):
        if blk.iloc[0] == 0 and len(blk) >= min_days:
            gaps.append({"start": blk.index[0].date(), "end": blk.index[-1].date(),
                         "days": len(blk)})
    g = pd.DataFrame(gaps)
    if g.empty:
        say(f"- {min_days}일 이상 공백 없음")
    else:
        say(f"- 총 {len(g)}개 구간, 합계 {int(g['days'].sum())}일 "
            f"(전체 기간의 {g['days'].sum() / len(full) * 100:.1f}%)")
        say("")
        say("| 시작 | 종료 | 일수 |")
        say("|---|---|---|")
        for _, r in g.sort_values("days", ascending=False).head(15).iterrows():
            say(f"| {r['start']} | {r['end']} | {r['days']} |")
    return full


def sector_summary(df: pd.DataFrame) -> None:
    if "sector" not in df:
        say("\n⚠️ `sector` 컬럼 없음")
        return
    say("\n### 섹터 분포 — 사전선언 §6 핵심 확인 항목")
    say("")
    say("| sector | 건수 | 비율 | back_az 중앙값 | peak_pressure 중앙값 | duration 중앙값 |")
    say("|---|---|---|---|---|---|")
    for sec, g in df.groupby("sector"):
        ba = g["back_azimuth_deg"].median() if "back_azimuth_deg" in g else np.nan
        pp = g["peak_pressure_Pa"].median() if "peak_pressure_Pa" in g else np.nan
        du = g["duration_s"].median() if "duration_s" in g else np.nan
        say(f"| **{sec}** | {len(g):,} | {len(g)/len(df)*100:.1f}% "
            f"| {ba:.1f}° | {pp:.4f} Pa | {du:.2f} s |")
    say("\n→ README 기대: 최대 진폭 ESE(에어건), 최소 W–NW(바람). 위 표와 대조할 것.")


def compare_versions(v1: pd.DataFrame, v2: pd.DataFrame) -> None:
    """v1/v2 에폭 경계 식별 — H0-b 검정의 전제."""
    say("\n## v1 vs v2 — 검출능력 에폭 경계")
    say(f"- v1 {len(v1):,}행 / v2 {len(v2):,}행 / 차이 {len(v2)-len(v1):+,}행")
    say("- README: v1 = HDF 전용, v2 = 20 Hz BDF 구간 추가")

    if "source_channel" not in v2:
        say("⚠️ v2에 `source_channel` 없음 — HDF/BDF 직접 분리 불가")
        return

    hdf = v2.loc[v2["source_channel"].eq("HDF")].copy()
    bdf = v2.loc[v2["source_channel"].eq("BDF")].copy()
    compare_cols = [c for c in EXPECTED_COLS if c != "event_id"]
    v1_hash = np.sort(pd.util.hash_pandas_object(v1[compare_cols], index=False).to_numpy())
    hdf_hash = np.sort(pd.util.hash_pandas_object(hdf[compare_cols], index=False).to_numpy())
    same_physics = np.array_equal(v1_hash, hdf_hash)
    say(f"- v2 HDF: {len(hdf):,}건 / BDF: {len(bdf):,}건")
    say(f"- `event_id` 제외 10개 물리·시간 필드로 대조: "
        f"{'v1 = v2 HDF ✅' if same_physics else '불일치 ❌'}")

    if "event_id" in v1 and "event_id" in hdf:
        v1_ids = v1.set_index("datetime_utc")["event_id"]
        hdf_ids = hdf.set_index("datetime_utc")["event_id"]
        shared_times = v1_ids.index.intersection(hdf_ids.index)
        stable_ids = 0
        for timestamp in shared_times:
            left = v1_ids.loc[timestamp]
            right = hdf_ids.loc[timestamp]
            if np.isscalar(left) and np.isscalar(right) and left == right:
                stable_ids += 1
        say(f"- 고유 시각 기준 같은 `event_id`: {stable_ids:,}/{len(shared_times):,}")
        say("  → BDF 행이 중간에 삽입되어 이후 ID가 재번호화된다. "
            "**버전 간 `event_id` 집합 차이로 신규 이벤트를 찾으면 안 된다.**")

    if not bdf.empty:
        bdf_dt = pd.to_datetime(bdf["datetime_utc"], utc=True, errors="raise")
        say(f"\n**BDF 시간 범위: {bdf_dt.min()} ~ {bdf_dt.max()}**")
        say("\n연도별 BDF 이벤트 수:")
        say("")
        say("| 연도 | BDF 추가 | v1 HDF | v2 합계 | 증가율 |")
        say("|---|---|---|---|---|")
        v1_year = pd.to_datetime(v1["datetime_utc"], utc=True).dt.year.value_counts()
        v2_year = pd.to_datetime(v2["datetime_utc"], utc=True).dt.year.value_counts()
        for year, count in bdf_dt.dt.year.value_counts().sort_index().items():
            base = int(v1_year.get(year, 0))
            total = int(v2_year.get(year, 0))
            pct = count / base * 100 if base else np.nan
            say(f"| {year} | {count:,} | {base:,} | {total:,} | {pct:.1f}% |")
        say("\n⚠️ BDF는 README가 명시한 2021–2022 기록설정 공백을 채운다.")
        say("   추세에는 HDF-only v1을 사용하고, v2는 설정 민감도로만 보고한다.")


def main() -> int:
    v1p = RAW / "KIS_infrasound_transient_catalog_2017-2026_v1.csv"
    v2p = RAW / "KIS_infrasound_transient_catalog_2017-2026_v2.csv"
    if not v1p.exists():
        print(f"[!] 없음: {v1p}", file=sys.stderr)
        print("\n다운로드: https://kpdc.kopri.re.kr/search/"
              "5f877563-7393-4b65-bb3c-336fb76ee341?v=1", file=sys.stderr)
        print(f"저장 위치: {RAW}", file=sys.stderr)
        return 1

    for d in (PROC, REPORT, FIGS):
        d.mkdir(parents=True, exist_ok=True)

    say("# S0 스키마 리포트 — KOPRI-KPDC-00003159")
    say("")
    say(f"생성 {pd.Timestamp.now(tz='UTC').isoformat()}")
    say("")
    say("> 이 리포트는 `S0_사전선언.md` §6의 확인 항목을 자동 점검한다.")

    say("\n## v1")
    v1 = load(v1p)
    n = len(v1)
    say(f"- 행수 {n:,} (기대 {EXPECTED_ROWS_V1:,}) "
        f"{'✅' if n == EXPECTED_ROWS_V1 else '⚠️ 불일치 — 검증대장 갱신 필요'}")
    validate_schema_contract(v1)
    describe_schema(v1, "v1")
    numeric_ranges(v1)
    sanity_checks(v1)
    v1 = check_time(v1)
    sector_summary(v1)
    daily = find_gaps(v1)
    say("\n### 분석용 QC 열")
    v1 = add_qc_columns(v1)

    if v2p.exists():
        say("\n## v2")
        v2 = load(v2p)
        compare_versions(v1.drop(columns=["_dt"]), v2)
    else:
        say("\n⚠️ v2 파일 없음 — H0-b 에폭 경계 식별 불가")

    st = RAW / "KIS_array_stations.csv"
    if st.exists():
        say("\n## 배열 소자")
        s = load(st)
        say("")
        say(md_table(s))
        say(f"\n기지 좌표 대조: ({STATION_LAT}, {STATION_LON})")

    # 산출물
    out = PROC / "catalog_qc.parquet"
    v1.to_parquet(out, index=False)
    say(f"\n---\n\n산출물: `{out.relative_to(ROOT)}`")

    # 관측 공백 그림
    try:
        sys.path.insert(0, str(ROOT))
        from src.style import apply_style  # noqa: PLC0415
        import matplotlib.pyplot as plt  # noqa: PLC0415

        apply_style()
        fig, ax = plt.subplots(figsize=(11, 3.2))
        ax.fill_between(daily.index, daily.values, step="mid", lw=0, color="#0072B2", alpha=.85)
        ax.set_title("검출 이벤트 수와 관측 공백 — 추세 해석 전 반드시 확인")
        ax.set_ylabel("일별 검출 수")
        ax.margins(x=0)
        p = FIGS / "S0_관측공백.png"
        fig.savefig(p)
        say(f"그림: `{p.relative_to(ROOT)}`")
    except Exception as exc:  # noqa: BLE001
        say(f"⚠️ 그림 생성 실패: {exc}")

    say("\n## 다음 단계")
    say("1. 위 표를 `90_검증로그/데이터_검증대장.md`에 반영 (기대와 다른 값 전부)")
    say("2. `python src/s2_periodicity.py` — **핵심 검정.** 여기서 결과가 갈린다")
    say("3. `python src/s1_capability.py` — 완전성 임계 추정 (추세 분석 전제)")

    rp = REPORT / "S0_스키마_리포트.md"
    rp.write_text("\n".join(_lines), encoding="utf-8")
    print(f"\n[리포트] {rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
