# KPDC Infrasound Analysis Code

Reproducible analysis code for the 2026 KPDC polar-data competition entry.

## Public-repository scope

This repository intentionally contains **code and dependency manifests only**.
It does not contain:

- KPDC source files or waveform/catalog CSVs;
- event-level or other derived data products;
- provenance sidecars, contact details, draft correspondence, or internal planning documents;
- generated figures and reports that embed data-derived results.

The analysis uses KPDC entry `KOPRI-KPDC-00003159` as its primary data source.
Obtain data directly from KPDC and comply with its terms before running the pipeline.
No dataset license is granted by this code repository.

## Synchronization policy

This is the canonical public code mirror for the project:
https://github.com/TaeYoungLim1901/kpdc-human-rhythm-2026-1

For each completed analysis stage, reviewed changes to analysis code and dependency manifests are synchronized here. KPDC source files, derived event-level data, provenance sidecars, reports, figures, and personal or internal materials remain only in the private project workspace.

## Pipeline

1. `s0_ingest.py` validates the catalog and records quality-control flags.
2. `s1_capability.py` derives observation effort and a conservative completeness threshold.
3. `s2_periodicity.py`, `s2b_daylevel.py`, and `s2c_daylevel_fft.py` test periodicity.
4. `s3_clustering.py` runs label-free clustering; provided sector values are used only for post-fit evaluation.
5. `s4_hero.py` renders a static summary from the local S1–S3 outputs.

All plotting scripts use `src/style.py` and save static PNG figures at 200 dpi.

## Local setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The code expects local input and intermediate files under `data/`, which are deliberately ignored by Git.
