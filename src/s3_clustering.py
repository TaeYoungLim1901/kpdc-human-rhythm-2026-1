"""S3 — capability-invariant infrasound catalog의 비지도 소스 분리.

S1에서 고정한 관측능력 불변 부분카탈로그(1,847 events)를 사용한다. ``sector``는
군집화 입력에서 절대 사용하지 않고, 적합 후 독립적인 외부 평가에만 쓴다.

Workflow
--------
1. log / circular feature engineering
2. QuantileTransformer -> UMAP -> HDBSCAN
3. full-covariance GMM의 BIC 선택을 대조군으로 사용
4. sector 대비 ARI, 군집-섹터 교차표, naive baseline을 보고

Usage::

    .venv\\Scripts\\python.exe src/s3_clustering.py

Inputs
------
``data/processed/capability_invariant_catalog.parquet`` (S1 output)

Outputs
-------
``data/processed/s3_clustering_results.parquet``
``data/processed/s3_cluster_summary.parquet``
``data/processed/s3_gmm_bic.parquet``
``data/processed/s3_clustering_metadata.json``
``report/S3_군집화.md`` and ``figures/S3_*.png``
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
import umap
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
REPORT = ROOT / "report"
FIGS = ROOT / "figures"

SEED = 20260727
N_NEIGHBORS = 30
MIN_DIST = 0.10
HDBSCAN_MIN_CLUSTER_SIZE = 25
HDBSCAN_MIN_SAMPLES = 10
# Full-covariance components remain supported by at least about 90 events at
# the largest candidate k (1,847 / 20); this prevents a boundary-only BIC
# result while retaining a conservative comparison range.
GMM_COMPONENTS = tuple(range(1, 21))

FEATURE_COLUMNS = (
    "log10_duration_s",
    "coherence",
    "app_velocity_ms",
    "log10_snr",
    "log10_peak_pressure_pa",
    "back_azimuth_sin",
    "back_azimuth_cos",
)
RAW_FEATURE_COLUMNS = (
    "duration_s",
    "coherence",
    "app_velocity_ms",
    "snr_qc",
    "peak_pressure_Pa",
    "back_azimuth_deg",
)

_lines: list[str] = []


def say(text: str = "") -> None:
    print(text)
    _lines.append(text)


def md_table(df: pd.DataFrame, digits: int = 4) -> str:
    """Write a Markdown table without the optional tabulate dependency."""
    out = [
        "| " + " | ".join(str(c) for c in df.columns) + " |",
        "|" + "|".join("---" for _ in df.columns) + "|",
    ]
    for _, row in df.iterrows():
        values: list[str] = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append("" if pd.isna(value) else f"{value:.{digits}g}")
            else:
                values.append("" if pd.isna(value) else str(value))
        out.append("| " + " | ".join(values) + " |")
    return "\n".join(out)


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def feature_frame(catalog: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the declared feature matrix and make exclusions auditable."""
    missing = [col for col in RAW_FEATURE_COLUMNS if col not in catalog]
    if missing:
        raise RuntimeError(f"S1 불변 카탈로그에 필요한 열이 없다: {missing}")

    work = catalog.copy()
    # S0에서 불가능한 SNR은 snr_qc으로 마스킹했다. 원본 snr을 되살리지 않는다.
    work["log10_duration_s"] = np.log10(work["duration_s"])
    work["log10_snr"] = np.log10(work["snr_qc"])
    work["log10_peak_pressure_pa"] = np.log10(work["peak_pressure_Pa"])
    azimuth_rad = np.deg2rad(work["back_azimuth_deg"])
    work["back_azimuth_sin"] = np.sin(azimuth_rad)
    work["back_azimuth_cos"] = np.cos(azimuth_rad)

    finite = np.isfinite(work.loc[:, FEATURE_COLUMNS]).all(axis=1)
    analysis = work.loc[finite].copy()
    excluded = work.loc[~finite].copy()
    if analysis.empty:
        raise RuntimeError("유한한 S3 특징을 가진 이벤트가 없다")
    return analysis, excluded


def quantile_transform(features: pd.DataFrame) -> tuple[np.ndarray, Pipeline]:
    """Fit only the transform declared before inspecting sector agreement."""
    transformer = QuantileTransformer(
        n_quantiles=min(1000, len(features)),
        output_distribution="normal",
        random_state=SEED,
    )
    # A Pipeline makes the serialized methodological sequence unambiguous.
    pipeline = Pipeline([("quantile", transformer)])
    matrix = pipeline.fit_transform(features.loc[:, FEATURE_COLUMNS])
    return matrix, pipeline


def fit_hdbscan(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Embed standardized ranks in 2D, then density-cluster that embedding."""
    embedding = umap.UMAP(
        n_neighbors=N_NEIGHBORS,
        min_dist=MIN_DIST,
        n_components=2,
        metric="euclidean",
        random_state=SEED,
        transform_seed=SEED,
    ).fit_transform(matrix)
    model = hdbscan.HDBSCAN(
        min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
        min_samples=HDBSCAN_MIN_SAMPLES,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=False,
    ).fit(embedding)
    return embedding, model.labels_, model.probabilities_, model.outlier_scores_


def fit_gmm(matrix: np.ndarray) -> tuple[np.ndarray, pd.DataFrame, int]:
    """Select the number of full-covariance GMM components solely by minimum BIC."""
    rows: list[dict[str, float | int]] = []
    models: dict[int, GaussianMixture] = {}
    for n_components in GMM_COMPONENTS:
        model = GaussianMixture(
            n_components=n_components,
            covariance_type="full",
            n_init=10,
            reg_covar=1e-6,
            random_state=SEED,
        ).fit(matrix)
        models[n_components] = model
        rows.append(
            {
                "n_components": n_components,
                "bic": float(model.bic(matrix)),
                "aic": float(model.aic(matrix)),
                "log_likelihood": float(model.score(matrix) * len(matrix)),
            }
        )
    criteria = pd.DataFrame(rows)
    selected = int(criteria.loc[criteria["bic"].idxmin(), "n_components"])
    return models[selected].predict(matrix), criteria, selected


def contingency(sector: pd.Series, cluster: pd.Series) -> pd.DataFrame:
    return pd.crosstab(sector, cluster, dropna=False).sort_index()


def hungarian_accuracy(sector: pd.Series, cluster: pd.Series) -> float:
    """Best one-to-one post-hoc matching accuracy; separate from ARI."""
    table = contingency(sector, cluster)
    if table.empty:
        return float("nan")
    row, col = linear_sum_assignment(-table.to_numpy())
    return float(table.to_numpy()[row, col].sum() / table.to_numpy().sum())


def label_metrics(sector: pd.Series, cluster: pd.Series) -> dict[str, float]:
    return {
        "adjusted_rand_index": float(adjusted_rand_score(sector, cluster)),
        "hungarian_matched_accuracy": hungarian_accuracy(sector, cluster),
        "n_clusters_including_noise": int(pd.Series(cluster).nunique()),
    }


def cluster_summary(
    analysis: pd.DataFrame,
    label_column: str,
    method: str,
) -> pd.DataFrame:
    """Summarize labels without treating sector agreement as model training."""
    rows: list[dict[str, object]] = []
    total_sub300 = int(analysis["app_velocity_ms"].lt(300).sum())
    base_sub300_rate = total_sub300 / len(analysis)
    for label, group in analysis.groupby(label_column, sort=True):
        sector_counts = group["sector"].value_counts()
        row: dict[str, object] = {
            "method": method,
            "cluster": str(label),
            "n": len(group),
            "share_pct": len(group) / len(analysis) * 100,
            "dominant_sector": sector_counts.index[0],
            "sector_purity_pct": sector_counts.iloc[0] / len(group) * 100,
            "median_duration_s": group["duration_s"].median(),
            "median_coherence": group["coherence"].median(),
            "median_app_velocity_ms": group["app_velocity_ms"].median(),
            "median_snr_qc": group["snr_qc"].median(),
            "median_peak_pressure_pa": group["peak_pressure_Pa"].median(),
            "median_back_azimuth_deg": group["back_azimuth_deg"].median(),
            "sub300_n": int(group["app_velocity_ms"].lt(300).sum()),
            "sub300_pct": group["app_velocity_ms"].lt(300).mean() * 100,
            "sub300_enrichment": (
                (group["app_velocity_ms"].lt(300).mean() / base_sub300_rate)
                if base_sub300_rate
                else np.nan
            ),
        }
        for sector_name in sorted(analysis["sector"].unique()):
            row[f"sector_{sector_name}_n"] = int((group["sector"] == sector_name).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def velocity_separation(summary: pd.DataFrame) -> dict[str, object]:
    """Use a predeclared 80% composition threshold for a separate low-v cluster."""
    tested = summary.loc[summary["method"].eq("HDBSCAN")].copy()
    candidates = tested.loc[
        tested["sub300_n"].gt(0) & tested["sub300_pct"].ge(80.0)
    ]
    return {
        "n_app_velocity_lt_300": int(tested["sub300_n"].sum()),
        "criterion": "HDBSCAN cluster with >=80% app_velocity_ms <300",
        "separate_cluster_found": bool(not candidates.empty),
        "candidate_clusters": candidates[["cluster", "n", "sub300_n", "sub300_pct"]]
        .to_dict(orient="records"),
    }


def make_figures(
    analysis: pd.DataFrame,
    gmm_bic: pd.DataFrame,
    hdb_table: pd.DataFrame,
    gmm_table: pd.DataFrame,
) -> tuple[Path, Path]:
    sys.path.insert(0, str(ROOT))
    from src.style import OKABE_ITO, apply_style  # noqa: PLC0415
    import matplotlib.pyplot as plt  # noqa: PLC0415

    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    x = analysis["umap_1"].to_numpy()
    y = analysis["umap_2"].to_numpy()

    # Cluster labels are the primary display; sector colors are withheld until evaluation.
    ax = axes[0, 0]
    for label in sorted(analysis["hdbscan_cluster"].unique()):
        mask = analysis["hdbscan_cluster"].eq(label)
        color = "0.70" if label == -1 else OKABE_ITO[(int(label) + 1) % len(OKABE_ITO)]
        name = "noise / unclassified" if label == -1 else f"HDBSCAN {label}"
        ax.scatter(x[mask], y[mask], s=10, alpha=.72, color=color, label=name, linewidths=0)
    ax.set_title("입력 특징의 UMAP — HDBSCAN 결과")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(frameon=False, ncol=2, loc="best", fontsize=8)

    ax = axes[0, 1]
    for i, sector in enumerate(sorted(analysis["sector"].unique())):
        mask = analysis["sector"].eq(sector)
        ax.scatter(x[mask], y[mask], s=10, alpha=.68, color=OKABE_ITO[(i + 1) % len(OKABE_ITO)],
                   label=sector, linewidths=0)
    ax.set_title("같은 임베딩, sector는 사후 외부 평가만")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(title="제공된 sector", frameon=False, ncol=2, loc="best", fontsize=8)

    for ax, table, title in (
        (axes[1, 0], hdb_table, "HDBSCAN 군집 × 제공 sector (건수)"),
        (axes[1, 1], gmm_table, "BIC 선택 GMM 군집 × 제공 sector (건수)"),
    ):
        image = ax.imshow(table.to_numpy(), aspect="auto", cmap="viridis")
        ax.set_xticks(np.arange(table.shape[1]), [str(c) for c in table.columns])
        ax.set_yticks(np.arange(table.shape[0]), table.index.tolist())
        ax.set_xlabel("비지도 군집")
        ax.set_ylabel("제공된 sector")
        ax.set_title(title)
        for row in range(table.shape[0]):
            for col in range(table.shape[1]):
                value = int(table.iat[row, col])
                color = "white" if value > table.to_numpy().max() * .55 else "black"
                ax.text(col, row, str(value), ha="center", va="center", color=color, fontsize=8)
        fig.colorbar(image, ax=ax, fraction=.046, pad=.04, label="이벤트 수")
    p1 = FIGS / "S3_군집화.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    ax = axes[0]
    ax.plot(gmm_bic["n_components"], gmm_bic["bic"], marker="o", color=OKABE_ITO[5])
    best = gmm_bic.loc[gmm_bic["bic"].idxmin()]
    ax.scatter([best["n_components"]], [best["bic"]], s=75, color=OKABE_ITO[6], zorder=3)
    ax.annotate(f"BIC minimum: k={int(best['n_components'])}",
                (best["n_components"], best["bic"]), xytext=(8, 10),
                textcoords="offset points", fontsize=9)
    ax.set_xticks(gmm_bic["n_components"])
    ax.set_xlabel("GMM components (k)")
    ax.set_ylabel("BIC (lower is preferred)")
    ax.set_title("대조군: BIC로 선택한 GMM")

    ax = axes[1]
    profile = analysis.groupby("hdbscan_cluster")[
        ["duration_s", "coherence", "app_velocity_ms", "snr_qc", "peak_pressure_Pa"]
    ].median().T
    # Robust row-wise scale is a visual profile only; raw medians are in the table.
    centered = profile.sub(profile.median(axis=1), axis=0)
    scaled = centered.div(profile.quantile(.75, axis=1) - profile.quantile(.25, axis=1), axis=0)
    image = ax.imshow(scaled.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    ax.set_yticks(np.arange(len(scaled.index)), [
        "duration", "coherence", "app. velocity", "SNR (QC)", "peak pressure"
    ])
    ax.set_xticks(np.arange(scaled.shape[1]), [str(c) for c in scaled.columns])
    ax.set_xlabel("HDBSCAN cluster (-1 = unclassified)")
    ax.set_title("군집별 특징 중앙값의 상대 프로필")
    fig.colorbar(image, ax=ax, fraction=.046, pad=.04, label="within-feature robust deviation")
    p2 = FIGS / "S3_군집_특징.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p1, p2


def main() -> int:
    source = PROC / "capability_invariant_catalog.parquet"
    if not source.exists():
        print(f"[!] 없음: {source}\n먼저 실행: .venv\\Scripts\\python.exe src/s1_capability.py", file=sys.stderr)
        return 1
    for directory in (PROC, REPORT, FIGS):
        directory.mkdir(parents=True, exist_ok=True)

    catalog = pd.read_parquet(source)
    analysis, excluded = feature_frame(catalog)
    matrix, _ = quantile_transform(analysis)
    embedding, hdb_labels, hdb_probability, hdb_outlier = fit_hdbscan(matrix)
    gmm_labels, gmm_bic, gmm_k = fit_gmm(matrix)

    analysis["umap_1"] = embedding[:, 0]
    analysis["umap_2"] = embedding[:, 1]
    analysis["hdbscan_cluster"] = hdb_labels
    analysis["hdbscan_membership_probability"] = hdb_probability
    analysis["hdbscan_outlier_score"] = hdb_outlier
    analysis["gmm_cluster"] = gmm_labels

    sector = analysis["sector"].astype(str)
    hdb_metrics = label_metrics(sector, analysis["hdbscan_cluster"])
    gmm_metrics = label_metrics(sector, analysis["gmm_cluster"])
    naive_cluster = pd.Series(0, index=analysis.index)
    naive_ari = float(adjusted_rand_score(sector, naive_cluster))
    sector_mode = sector.value_counts().idxmax()
    naive_sector_accuracy = float(sector.eq(sector_mode).mean())

    hdb_table = contingency(sector, analysis["hdbscan_cluster"])
    gmm_table = contingency(sector, analysis["gmm_cluster"])
    hdb_summary = cluster_summary(analysis, "hdbscan_cluster", "HDBSCAN")
    gmm_summary = cluster_summary(analysis, "gmm_cluster", "GMM")
    summary = pd.concat([hdb_summary, gmm_summary], ignore_index=True)
    velocity = velocity_separation(hdb_summary)
    hdb_noise_n = int(analysis["hdbscan_cluster"].eq(-1).sum())

    results_path = PROC / "s3_clustering_results.parquet"
    summary_path = PROC / "s3_cluster_summary.parquet"
    bic_path = PROC / "s3_gmm_bic.parquet"
    analysis.to_parquet(results_path, index=False)
    summary.to_parquet(summary_path, index=False)
    gmm_bic.to_parquet(bic_path, index=False)
    figures = make_figures(analysis, gmm_bic, hdb_table, gmm_table)

    metadata = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "input": {
            "path": str(source.relative_to(ROOT)),
            "sha256": sha256(source),
            "n_input": len(catalog),
            "n_analysis": len(analysis),
            "n_excluded_nonfinite_features": len(excluded),
            "kpdc_entry_id": "KOPRI-KPDC-00003159",
            "doi": "10.22663/KOPRI-KPDC-00003159",
        },
        "features": list(FEATURE_COLUMNS),
        "sector_used_for_model_input": False,
        "parameters": {
            "seed": SEED,
            "quantile_output_distribution": "normal",
            "quantile_n_quantiles": min(1000, len(analysis)),
            "umap_n_neighbors": N_NEIGHBORS,
            "umap_min_dist": MIN_DIST,
            "hdbscan_min_cluster_size": HDBSCAN_MIN_CLUSTER_SIZE,
            "hdbscan_min_samples": HDBSCAN_MIN_SAMPLES,
            "gmm_components_tested": list(GMM_COMPONENTS),
            "gmm_covariance_type": "full",
            "gmm_n_init": 10,
        },
        "hdbscan": {
            **hdb_metrics,
            "noise_n": hdb_noise_n,
            "noise_pct": hdb_noise_n / len(analysis) * 100,
        },
        "gmm": {**gmm_metrics, "bic_selected_components": gmm_k},
        "naive_baseline": {
            "one_cluster_adjusted_rand_index": naive_ari,
            "sector_majority_label": sector_mode,
            "sector_majority_accuracy": naive_sector_accuracy,
        },
        "app_velocity_lt_300": velocity,
        "output_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (results_path, summary_path, bic_path)
        },
    }
    metadata_path = PROC / "s3_clustering_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    say("# S3 — 비지도 소스 분리")
    say("")
    say(f"생성: {metadata['generated_at']}")
    say("")
    say("> S1에서 고정한 관측능력 불변 부분카탈로그만 사용했다. `sector`는 모델 입력에")
    say("> 넣지 않고, 군집화 완료 후 독립 외부 평가에만 사용했다.")
    say("")
    say("## 1. 분석 표본과 QC")
    say("")
    say(f"- 입력: KPDC `KOPRI-KPDC-00003159` v1 HDF 기반 불변 부분카탈로그 **{len(catalog):,}건**")
    say(f"- 유한 특징으로 분석: **{len(analysis):,}건**; 제외: **{len(excluded):,}건**")
    say("- S0의 물리적으로 불가능한 SNR은 원본 `snr`이 아니라 마스킹 열 `snr_qc`를 사용했다.")
    say("- 입력 특징: `log10(duration_s)`, `coherence`, `app_velocity_ms`, `log10(snr_qc)`,")
    say("  `log10(peak_pressure_Pa)`, `sin(back_azimuth)`, `cos(back_azimuth)`.")
    say("- 방위각은 원형 변수이므로 sin/cos 쌍으로 바꾸어 359°와 1°의 인접성을 보존했다.")

    say("\n## 2. 사전 고정한 방법")
    say("")
    say(f"- `QuantileTransformer(output_distribution='normal', n_quantiles={min(1000, len(analysis))})`")
    say(f"  → UMAP (n_neighbors={N_NEIGHBORS}, min_dist={MIN_DIST}, 2D, seed={SEED})")
    say(f"  → HDBSCAN (min_cluster_size={HDBSCAN_MIN_CLUSTER_SIZE}, min_samples={HDBSCAN_MIN_SAMPLES}).")
    say("- 대조군: 같은 7개 변환 특징에서 full-covariance GMM의 k=1…20 BIC를 비교했다.")
    say("- 이 단계에서 `sector`를 입력·하이퍼파라미터 선택·시각화 기반 튜닝에 사용하지 않았다.")

    say("\n## 3. 외부 라벨 평가와 naive baseline")
    say("")
    metric_table = pd.DataFrame([
        {
            "method": "naive: all events = one cluster",
            "ARI vs sector": naive_ari,
            "Hungarian matched accuracy": np.nan,
            "clusters": 1,
        },
        {
            "method": "UMAP + HDBSCAN",
            "ARI vs sector": hdb_metrics["adjusted_rand_index"],
            "Hungarian matched accuracy": hdb_metrics["hungarian_matched_accuracy"],
            "clusters": hdb_metrics["n_clusters_including_noise"],
        },
        {
            "method": f"GMM (BIC k={gmm_k})",
            "ARI vs sector": gmm_metrics["adjusted_rand_index"],
            "Hungarian matched accuracy": gmm_metrics["hungarian_matched_accuracy"],
            "clusters": gmm_metrics["n_clusters_including_noise"],
        },
    ])
    say(md_table(metric_table))
    say("")
    say(f"- 별도 naive 분류 기준: 모두 `{sector_mode}`로 예측하면 정확도 **{naive_sector_accuracy*100:.1f}%**.")
    say("  이 값은 군집이 아니라 제공 sector의 불균형을 드러내는 기준선이다.")
    say("- ARI는 라벨 순열과 군집 수에 보정된 지표다. Hungarian 정확도는 보고용 사후 일대일")
    say("  대응이므로, 여러 실제 군집이 같은 sector로 대응될 수 있는 과학적 불일치를 축소할 수 있다.")
    say("  따라서 ARI·교차표·특징 프로필을 함께 해석한다.")

    say("\n### HDBSCAN × 제공 sector")
    say("")
    display_hdb = hdb_table.copy()
    display_hdb.columns = ["noise" if c == -1 else f"cluster {c}" for c in display_hdb.columns]
    say(md_table(display_hdb.reset_index(names="sector")))
    say("\n### BIC 기반 GMM")
    say("")
    say(md_table(gmm_bic))
    say(f"\n→ 최소 BIC: **k={gmm_k}**. GMM은 모든 이벤트를 성분에 배정하므로 HDBSCAN의 noise와 동등한")
    say("‘확신 없는 미분류’ 상태를 표현하지 못한다.")
    say("\n### BIC 기반 GMM × 제공 sector")
    say("")
    say(md_table(gmm_table.reset_index(names="sector")))

    say("\n## 4. 군집 특징 프로필")
    say("")
    profile_cols = [
        "method", "cluster", "n", "share_pct", "dominant_sector", "sector_purity_pct",
        "median_duration_s", "median_coherence", "median_app_velocity_ms",
        "median_snr_qc", "median_peak_pressure_pa", "sub300_n", "sub300_pct",
    ]
    say(md_table(summary.loc[:, profile_cols]))
    say("")
    say("- `dominant_sector`와 purity는 사후 설명용이다. 그것이 군집의 물리적 기원을 확정하지 않는다.")
    say("- sector 불일치는 오류가 아니라, 동일 방위 안의 지속시간·일관성·속도·진폭 구조가 다름을")
    say("  시사하는 과학적 내용일 수 있다. 3소자 배열의 방위 해상도 한계도 함께 고려해야 한다.")

    say("\n## 5. §9.3 점검: 낮은 겉보기 속도와 미분류")
    say("")
    say(f"- `app_velocity_ms <300` 이벤트: **{velocity['n_app_velocity_lt_300']}건** / {len(analysis):,}건")
    say(f"- 별도 계열 판정 기준: {velocity['criterion']}.")
    if velocity["separate_cluster_found"]:
        say(f"- 결과: **별도 계열 후보 있음** — {velocity['candidate_clusters']}")
    else:
        say("- 결과: **별도 계열 후보 없음.** 9건의 소표본은 기존 군집/미분류에 흩어져 있어, 이 분석만으로")
        say("  독립 소스 계열이라고 말할 근거가 없다.")
    say(f"- HDBSCAN noise / 미분류: **{hdb_noise_n}건** ({hdb_noise_n/len(analysis)*100:.1f}%).")
    say("  미분류 신호는 화산 기원을 포함할 수 있다는 가설만 **INFERRED**로 남긴다. 현 카탈로그에는")
    say("  주파수 파형·진원 위치·동시 지진 자료가 없어 화산 기원을 검증하거나 귀속할 수 없다.")

    say("\n## 6. 한계와 다음 연결")
    say("")
    say("- 입력 카탈로그는 coherence ≥0.60 검출 임계 이후의 사건만 담는다. 군집은 전체 음장 소스 비율이 아니다.")
    say("- UMAP 2D는 밀도 군집화를 위한 표현이지만, 시각적 거리만으로 물리적 거리를 해석하면 안 된다.")
    say("- S2/S2b/S2c에서 주기성 귀무는 미기각이었다. 따라서 이 군집 결과를 에어건/인위 라벨의 독립 확인으로")
    say("  확대하지 않는다. 다음 추세 분석은 ‘인위 비율’이 아니라 재현 가능한 군집 구성·사건률 변화로만 시작한다.")
    say("- S1의 `log(observed_days)` offset과 0.03090 Pa 공통 임계는 이후 연도별 GLM에도 유지한다.")

    say("\n## 7. 산출물")
    for path in (results_path, summary_path, bic_path, metadata_path, *figures):
        say(f"- `{path.relative_to(ROOT)}`")

    report_path = REPORT / "S3_군집화.md"
    report_path.write_text("\n".join(_lines), encoding="utf-8")
    print(f"\n[리포트] {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
