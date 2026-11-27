import os
import sys
from pathlib import Path

_ENV_ROOT = Path(sys.executable).resolve().parent
for _sub in ("Library\\bin", "Library\\mingw-w64\\bin", "DLLs"):
    _p = _ENV_ROOT / _sub
    if _p.exists():
        os.environ["PATH"] = str(_p) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(_p))
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import csv
import gzip
import hashlib
import io
import json
import zipfile
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "SpectralLeakageBounds/1.0 (mailto:ezekiel.ahn@usda.gov)"})

# Uncompressed text files that we store losslessly gzipped to keep workspace <= 100 MB
COMPRESS_TEXT_FILES = {
    "pollen_fresh_ftir.txt",
    "pine_ftir.csv",
    "multi_nir.csv",
    "timber_nir.txt",
    "plant_div_spectra.csv",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_uncompressed_gz(p: Path) -> str:
    h = hashlib.sha256()
    with gzip.open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def raw_path_for(local_name: str) -> Path:
    if local_name in COMPRESS_TEXT_FILES:
        gz_p = RAW_DIR / f"{local_name}.gz"
        if gz_p.exists():
            return gz_p
    return RAW_DIR / local_name


def open_raw_bytes(local_name: str) -> bytes:
    p = raw_path_for(local_name)
    if p.name.endswith(".gz") and not local_name.endswith(".gz"):
        with gzip.open(p, "rb") as gz:
            return gz.read()
    return p.read_bytes()


def stage_raw_files(verify_existing: bool = True):
    expected_path = RAW_DIR / "expected_sha256.json"
    expected_manifest = json.loads(expected_path.read_text(encoding="utf-8")) if (verify_existing and expected_path.exists()) else None
    checksums = {}
    for slug, meta in CFG["datasets"].items():
        for rf in meta["raw_files"]:
            fname = rf["local_name"]
            want_gz = fname in COMPRESS_TEXT_FILES
            disk_name = f"{fname}.gz" if want_gz else fname
            dst = RAW_DIR / disk_name
            uncomp_existing = RAW_DIR / fname

            if want_gz and uncomp_existing.exists() and not dst.exists():
                with uncomp_existing.open("rb") as fin, gzip.open(dst, "wb", compresslevel=9) as fout:
                    fout.write(fin.read())
                uncomp_existing.unlink()
            elif want_gz and uncomp_existing.exists() and dst.exists():
                uncomp_existing.unlink()
            elif not dst.exists():
                print(f"Downloading {disk_name} from {rf['url']} ...", flush=True)
                r = SESSION.get(rf["url"], timeout=120)
                r.raise_for_status()
                if rf.get("gzip_on_save") or want_gz:
                    with gzip.open(dst, "wb", compresslevel=9) as gz:
                        gz.write(r.content)
                else:
                    dst.write_bytes(r.content)

            sz = dst.stat().st_size
            assert sz <= 15 * 1024 * 1024, f"File {disk_name} exceeds 15 MB ({sz})"
            entry = {
                "dataset": slug,
                "url": rf["url"],
                "size_bytes": sz,
                "sha256_disk": sha256_file(dst),
            }
            if disk_name.endswith(".gz"):
                entry["sha256_uncompressed"] = sha256_uncompressed_gz(dst)
            if expected_manifest is not None:
                if disk_name not in expected_manifest:
                    raise KeyError(f"Unexpected raw file not listed in expected_sha256.json: {disk_name}")
                exp_e = expected_manifest[disk_name]
                if disk_name.endswith(".gz") and "sha256_uncompressed" in exp_e:
                    assert entry["sha256_uncompressed"] == exp_e["sha256_uncompressed"], (
                        f"Uncompressed SHA-256 mismatch on {disk_name}: {entry['sha256_uncompressed']} != {exp_e['sha256_uncompressed']}"
                    )
                else:
                    assert entry["sha256_disk"] == exp_e["sha256_disk"], (
                        f"Disk SHA-256 mismatch on {disk_name}: {entry['sha256_disk']} != {exp_e['sha256_disk']}"
                    )
            checksums[disk_name] = entry
    if expected_manifest is None:
        expected_path.write_text(
            json.dumps(checksums, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
    return checksums


def write_excluded_log():
    excluded = [
        ("zen_ash_ftir", "10.5281/zenodo.17708464", "Zenodo", "Duplicate parent study (shares Zenodo record 17708464 with zen_pine_ftir)"),
        ("zen_tomato_nir", "10.5281/zenodo.10633732", "Zenodo", "Pre-averaged 1 spectrum per sample (no within-specimen replicate groups, r=1.00)"),
        ("zen_chicken_nir", "10.5281/zenodo.22772884", "Zenodo", "Pre-averaged spectra without biological replicate IDs (r=1.01)"),
        ("zen_oliveoil_nir", "10.5281/zenodo.15576646", "Zenodo", "Small pre-averaged mixture matrix (N=48, r=1.00 per mixture)"),
        ("zen_honey_ftir", "10.5281/zenodo.15648108", "Zenodo", "Insufficient sample count (N=28 spectra total)"),
        ("dryad_avocado_felix", "10.5061/dryad.98sf7m0rj", "Dryad", "Pre-averaged spectra per fruit ID (Variety x Sample ID r=1.00; Harvest Date confounded with Variety)"),
        ("dryad_avocado_oo", "10.5061/dryad.98sf7m0rj", "Dryad", "Pre-averaged spectra (Sample ID r=1.00, 1 scan per fruit)"),
        ("dryad_metabolite_nir", "10.5061/dryad.324ch00", "Dryad", "Proprietary binary .spc spectral files (non-tabular)"),
        ("dryad_walnut_nir", "10.5061/dryad.xksn02vfp", "Dryad", "Dryad v2 file endpoint returned HTTP 401 without Zenodo mirror"),
        ("dryad_litter_ground", "10.5061/dryad.hdr7sqvrk", "Dryad", "Dryad v2 file endpoint returned HTTP 401 without Zenodo mirror"),
        ("figshare_wheat_bread", "10.1021/acsfoodscitech.6c00754.s001", "Figshare", "Archive contains Word prediction logs (.docx), not raw spectral matrix"),
        ("zen_wheat_don_nir", "10.5281/zenodo.20931697", "Zenodo", "Individual Excel files exceed 15 MB per-file disk cap (15.26-15.84 MB)"),
        ("zen_mangrove_hsi", "10.5281/zenodo.22827229", "Zenodo", "Long-format plot averages with only 15 plots and mixed illumination/sensor classes"),
        ("zen_tewes_raman", "10.5281/zenodo.17018212", "Zenodo", "Pre-averaged mean Raman curves only (no replicate scans)"),
        ("eco_oak_wilt", "10.21232/h90m-mg68", "EcoSIS", "Exceeds 15 MB per-file cap (20.58 MB compressed)"),
        ("eco_drydowns", "10.21232/egGyynzX", "EcoSIS", "Exceeds 15 MB per-file cap (16.09 MB compressed)"),
        ("eco_sorghum_n", "ecosis:eb492231-a217-4aaa-9857-dae642a85ed3", "EcoSIS", "Omitted for workspace <=100 MB budget (13.37 MB compressed)"),
        ("eco_maize_n", "10.21232/y5TTxY3N", "EcoSIS", "Omitted for workspace <=100 MB budget (11.87 MB compressed)"),
        ("eco_soybean_aphid", "ecosis:cdbb6b09-b481-4022-a0da-ad95a8b085d8", "EcoSIS", "Omitted for workspace <=100 MB budget (11.18 MB compressed)"),
        ("eco_sierra_dried", "ecosis:9708be68-e6d6-4f1e-8145-b4710f4d3142", "EcoSIS", "Duplicate Sierra Nevada 2023 campaign (eco_sierra_fresh retained; 10.03 MB)"),
        ("eco_pepper_kn", "10.21232/C2RP4W", "EcoSIS", "Replicates per plant are four incompatible optical modes (reflectance/transmittance/absorbance/dry)"),
        ("eco_pvy_hawaii", "ecosis:6f1f8aa6-93c0-4fb1-ab1a-b0eaab0b2252", "EcoSIS", "Same UW EnSpec PVY program (eco_pvy_greenhouse retained) and low row_id infection purity (0.637)"),
        ("eco_wheat_hessian", "10.21232/qpx6-2145", "EcoSIS", "Exported CSV lacks metadata/target columns (0 metadata columns)"),
        ("eco_eight_crops", "10.21232/C2GM2Z", "EcoSIS", "Only 1 spectrum per leaf specimen (r=1.00) and only 8 crop species"),
        ("eco_ngee_panama", "ecosis:22dc6b53-5d4a-45c6-9d02-000d0f0ec5a0", "EcoSIS", "Single barcode per leaf (BNL_Barcode r=1.00) and large compressed size (7.47 MB)"),
        ("eco_cedar_creek_2014", "ecosis:acbe2150-2fa7-467c-bd56-889ba7284d00", "EcoSIS", "Omitted for workspace <=100 MB budget (8.00 MB) and mixed diversity-plot purity (0.859)"),
    ]
    out_csv = ROOT / "data" / "EXCLUDED_DATASETS_LOG.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["candidate_slug", "doi_or_id", "repository", "exclusion_reason"])
        w.writerows(excluded)
    return len(excluded)


def extract_ecosis_numeric_spectra(df: pd.DataFrame, deduplicate_suffix: bool = False):
    spec_cols, wls = [], []
    seen_wl = set()
    for c in df.columns:
        cs = str(c).strip()
        if deduplicate_suffix and cs.endswith(".1"):
            continue
        clean = cs.replace(" nm", "")
        try:
            v = float(clean)
            if v in seen_wl:
                continue
            seen_wl.add(v)
            spec_cols.append(c)
            wls.append(v)
        except Exception:
            pass
    order = np.argsort(wls)
    spec_cols = [spec_cols[i] for i in order]
    wls = np.array([wls[i] for i in order], dtype=np.float64)
    X = df[spec_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    return X, wls, spec_cols


def clean_matrix(X: np.ndarray, groups: np.ndarray, y: np.ndarray, task: str):
    col_ok = np.mean(np.isfinite(X), axis=0) >= 0.80
    X = X[:, col_ok]
    row_ok = np.all(np.isfinite(X), axis=1) & pd.notna(groups) & pd.notna(y)
    if task == "reg":
        y_num = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=np.float64)
        row_ok &= np.isfinite(y_num) & (y_num > -900)
        y_out = y_num[row_ok]
    else:
        y_str = pd.Series(y).astype(str).str.strip().to_numpy()
        row_ok &= (y_str != "") & (y_str != "nan") & (y_str != "noData")
        y_out = y_str[row_ok]
    X_out = X[row_ok]
    g_out = pd.Series(groups[row_ok]).astype(str).str.strip().to_numpy()
    std_ok = np.std(X_out, axis=0) > 1e-12
    X_out = X_out[:, std_ok]
    return X_out, g_out, y_out, col_ok, std_ok


GROUP_TAXONOMY = {
    "dryad_pollen_ftir": ("Specimen replicate", True),
    "zen_pulp_nir": ("Specimen replicate", True),
    "eco_pvy_greenhouse": ("Individual plant", True),
    "eco_lopex93": ("Leaf sample lot", True),
    "zen_pine_ftir": ("Individual tree (2 tissues)", True),
    "zen_raman_oils": ("Oil x batch replicate", True),
    "zen_bacteria_nir": ("Strain x culture replicate", True),
    "eco_cucurbita": ("Field plot (multi-leaf)", False),
    "eco_corn_varieties": ("Field plot (2 scans)", False),
    "eco_purdue_plsr": ("Individual seedling", True),
    "eco_calcareous": ("Date x species cluster", False),
    "eco_knotweed": ("Individual cane stem", True),
    "zen_timber_nir": ("Timber lamella specimen", True),
    "zen_pea_forage": ("Field plot (3 leaves)", False),
    "eco_paddy_rice": ("Field plot (N treatment)", False),
    "eco_angers": ("Taxonomic species", False),
    "eco_sierra_fresh": ("Plant specimen (sample_id)", True),
    "eco_rosa_rugosa": ("Field plot (multi-species)", False),
    "eco_talladega": ("Individual canopy tree", True),
    "dryad_plant_div": ("Geographic elevation site", False),
}


def load_dataset(slug: str):
    """Load and harmonize a dataset directly from data/raw/ (no duplicated .npz cache on disk)."""
    meta = CFG["datasets"][slug]
    task = meta["task"]
    group_col_desc = ""
    target_col_desc = ""
    raw_rows = 0

    if slug == "dryad_pollen_ftir":
        X = np.loadtxt(io.BytesIO(open_raw_bytes("pollen_fresh_ftir.txt")))
        wls = np.loadtxt(RAW_DIR / "pollen_wn.txt")
        dfm = pd.read_excel(RAW_DIR / "pollen_meta.xlsx")
        raw_rows = len(dfm)
        dfm["Spec_block"] = (dfm["Species"].notna()).cumsum()
        dfm["Rod_ff"] = dfm["Rod"].ffill()
        groups = dfm["Spec_block"].astype(str).to_numpy()
        y = dfm["Rod_ff"].astype(str).to_numpy()
        group_col_desc = "Spec_block (forward-filled contiguous Species replicate blocks)"
        target_col_desc = "Rod (forward-filled taxonomic order)"

    elif slug == "zen_pulp_nir":
        df_ex = pd.read_excel(RAW_DIR / "data_nir_21789850.xlsx", sheet_name="extractive contents", header=1)
        df_raw = pd.read_excel(RAW_DIR / "data_nir_21789850.xlsx", sheet_name="raw", header=1)
        raw_rows = len(df_raw)
        df_ex["code_key"] = df_ex["code"].astype(str).str.strip()
        df_raw["code_key"] = df_raw.iloc[:, 0].astype(str).str.strip()
        merged = df_raw.merge(df_ex[["code_key", "TOTAL GC EXTRACTIVES"]], on="code_key", how="inner")
        spec_cols = [c for c in df_raw.columns[1:] if c != "code_key"]
        wls = np.array([float(c) for c in spec_cols], dtype=np.float64)
        X = merged[spec_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        groups = merged["code_key"].str.split(".").str[0].to_numpy()
        y = merged["TOTAL GC EXTRACTIVES"].to_numpy()
        group_col_desc = "code prefix before '.' (biological pulp specimen)"
        target_col_desc = "TOTAL GC EXTRACTIVES (mg/kg)"

    elif slug == "eco_pvy_greenhouse":
        df = pd.read_csv(RAW_DIR / "ecosis_pvy_greenhouse.csv.gz", low_memory=False)
        raw_rows = len(df)
        X, wls, _ = extract_ecosis_numeric_spectra(df)
        groups = df["Plant_ID"].to_numpy()
        y = df["PVY_Strain"].to_numpy()
        group_col_desc = "Plant_ID"
        target_col_desc = "PVY_Strain"

    elif slug == "eco_lopex93":
        df = pd.read_csv(RAW_DIR / "ecosis_lopex93.csv.gz", low_memory=False)
        raw_rows = len(df)
        df = df[df["Measurement_type"].astype(str).str.lower() == "reflectance"].copy()
        X, wls, _ = extract_ecosis_numeric_spectra(df)
        groups = (df["Latin Name"].astype(str).str.strip() + "__" + df["Chlorophyll_a+b (µg/cm²)"].round(4).astype(str)).to_numpy()
        y = df["Chlorophyll_a+b (µg/cm²)"].to_numpy()
        group_col_desc = "Latin Name + Chlorophyll_a+b wet-chemistry lot (reflectance-only filter)"
        target_col_desc = "Chlorophyll_a+b (µg/cm²)"

    elif slug == "zen_pine_ftir":
        df = pd.read_csv(raw_path_for("pine_ftir.csv"), low_memory=False)
        raw_rows = len(df)
        spec_cols = [c for c in df.columns if str(c).startswith("X") and str(c)[1:].isdigit()]
        wls = np.array([float(c[1:]) for c in spec_cols], dtype=np.float64)
        X = df[spec_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        groups = df["Tree"].to_numpy()
        y = df["Inoculation2"].to_numpy()
        group_col_desc = "Tree"
        target_col_desc = "Inoculation2"

    elif slug == "zen_raman_oils":
        with zipfile.ZipFile(RAW_DIR / "raman_oils.zip") as zf:
            dfm = pd.read_csv(zf.open("Oil_data/metadata.csv"))
            dfs = pd.read_csv(zf.open("Oil_data/spec.csv"))
        raw_rows = len(dfm)
        wls = np.arange(dfs.shape[1], dtype=np.float64)
        try:
            wls = np.array([float(c) for c in dfs.columns], dtype=np.float64)
        except Exception:
            pass
        X = dfs.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        groups = (dfm["batches"].astype(str).str.strip() + "__" + dfm["labels"].astype(str).str.strip()).to_numpy()
        y = dfm["labels"].astype(str).str.strip().to_numpy()
        group_col_desc = "batches + labels (acquisition batch x oil vial)"
        target_col_desc = "labels"

    elif slug == "zen_bacteria_nir":
        dfr = pd.read_excel(RAW_DIR / "multi_ref.xlsx")
        dfn = pd.read_csv(raw_path_for("multi_nir.csv"), low_memory=False)
        raw_rows = len(dfn)
        dfr["CLASS NIR"] = dfr["CLASS NIR"].astype(str).str.strip()
        dfn["Label_c"] = dfn["Label"].astype(str).str.strip()
        m = dfn.merge(dfr[["CLASS NIR", "Gram positive/negative"]], left_on="Label_c", right_on="CLASS NIR", how="inner")
        spec_cols = [c for c in dfn.columns[2:] if c != "Label_c"]
        wls = np.array([float(c) for c in spec_cols], dtype=np.float64)
        X = m[spec_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        groups = (m["Label_c"] + "__" + m["Replicates"].astype(str).str.strip()).to_numpy()
        y = m["Gram positive/negative"].astype(str).str.strip().to_numpy()
        group_col_desc = "Label + Replicates (strain x biological culture replicate)"
        target_col_desc = "Gram positive/negative"

    elif slug == "eco_cucurbita":
        df = pd.read_csv(RAW_DIR / "ecosis_cucurbita.csv.gz", low_memory=False)
        raw_rows = len(df)
        df = df[df["Paired_Spectra"].astype(str).str.lower() == "leaf"].copy()
        X, wls, _ = extract_ecosis_numeric_spectra(df)
        groups = df["Plot"].astype(str).to_numpy()
        y = df["Treatment"].to_numpy()
        group_col_desc = "Plot (Paired_Spectra == 'leaf' filter)"
        target_col_desc = "Treatment"

    elif slug == "eco_corn_varieties":
        df = pd.read_csv(RAW_DIR / "ecosis_corn_varieties.csv.gz", low_memory=False)
        raw_rows = len(df)
        X, wls, _ = extract_ecosis_numeric_spectra(df)
        groups = (df["Variety"].astype(str) + "_" + df["rep"].astype(str)).to_numpy()
        y = df["Variety"].astype(str).to_numpy()
        group_col_desc = "Variety + rep"
        target_col_desc = "Variety"

    elif slug == "eco_purdue_plsr":
        df = pd.read_csv(RAW_DIR / "ecosis_purdue_plsr.csv.gz", low_memory=False)
        raw_rows = len(df)
        X, wls, _ = extract_ecosis_numeric_spectra(df)
        groups = (df["Experiment_ID"].astype(str) + "_" + df["Common Name"].astype(str) + "_" + df["Plant_ID"].astype(str)).to_numpy()
        y = df["Common Name"].to_numpy()
        group_col_desc = "Experiment_ID + Common Name + Plant_ID"
        target_col_desc = "Common Name"

    elif slug == "eco_calcareous":
        df = pd.read_csv(RAW_DIR / "ecosis_calcareous.csv.gz", low_memory=False)
        raw_rows = len(df)
        X, wls, _ = extract_ecosis_numeric_spectra(df)
        groups = (df["date"].astype(str) + "_" + df["Latin Species"].astype(str)).to_numpy()
        y = df["Latin Species"].to_numpy()
        group_col_desc = "date + Latin Species"
        target_col_desc = "Latin Species"

    elif slug == "eco_knotweed":
        df = pd.read_csv(RAW_DIR / "ecosis_knotweed.csv.gz", low_memory=False)
        raw_rows = len(df)
        X, wls, _ = extract_ecosis_numeric_spectra(df)
        groups = (df["Location"].astype(str) + "_" + df["Cane"].astype(str)).to_numpy()
        y = df["Species"].to_numpy()
        group_col_desc = "Location + Cane"
        target_col_desc = "Species"

    elif slug == "zen_timber_nir":
        dt = pd.read_csv(raw_path_for("timber_nir.txt"), sep="\t", decimal=",", encoding="latin1", low_memory=False).dropna(subset=["code", "board"])
        raw_rows = len(dt)
        dt["spec_id"] = dt["code"].astype(str).str.strip() + dt["board"].astype(int).astype(str)
        dtr = pd.read_csv(RAW_DIR / "timber_ref.txt", sep="\t", decimal=",", encoding="latin1", low_memory=False)
        dtr["spec_id"] = dtr["spiecimen code"].astype(str).str.strip()
        m = dt.merge(dtr[["spec_id", "density (kg/m³)"]], on="spec_id", how="inner")
        spec_cols = [c for c in dt.columns if str(c).replace(",", ".").replace(".", "", 1).isdigit()]
        wls = np.array([float(str(c).replace(",", ".")) for c in spec_cols], dtype=np.float64)
        X = m[spec_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        groups = m["spec_id"].to_numpy()
        y = m["density (kg/m³)"].to_numpy()
        group_col_desc = "spec_id (code + board)"
        target_col_desc = "density (kg/m³)"

    elif slug == "zen_pea_forage":
        parts = []
        raw_rows = 0
        for fn, sh_s, sh_r in [
            ("pea_2019.xlsx", "2019_GN_Hyperspectral Data", "2019_GroundReferenceData_1"),
            ("pea_2020.xlsx", "2020_PM_Hyperspectral Data", "2020_GroundReferenceData_1"),
        ]:
            ds_raw = pd.read_excel(RAW_DIR / fn, sheet_name=sh_s)
            wl_row = ds_raw.iloc[0, 3:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            ds = ds_raw.iloc[1:].copy()
            raw_rows += len(ds)
            dr = pd.read_excel(RAW_DIR / fn, sheet_name=sh_r, header=1).copy()
            ds["Plot"] = pd.to_numeric(ds["Plot"], errors="coerce").astype(int)
            dr["plot"] = pd.to_numeric(dr["plot"], errors="coerce").astype(int)
            m = ds.merge(dr[["Location", "plot", "CP"]], left_on=["Location", "Plot"], right_on=["Location", "plot"], how="inner")
            spec_vals = m.iloc[:, 3 : 3 + len(wl_row)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            loc_plot = (m["Location"].astype(str).str.strip() + "_" + m["Plot"].astype(str)).to_numpy()
            cp = pd.to_numeric(m["CP"], errors="coerce").to_numpy(dtype=np.float64)
            parts.append((spec_vals, wl_row, loc_plot, cp))
        X = np.vstack([p[0] for p in parts])
        wls = parts[0][1]
        groups = np.concatenate([p[2] for p in parts])
        y = np.concatenate([p[3] for p in parts])
        group_col_desc = "Location + Plot (2019 Genesee + 2020 Pullman)"
        target_col_desc = "CP (crude protein %)"

    elif slug == "eco_paddy_rice":
        df = pd.read_csv(RAW_DIR / "ecosis_paddy_rice.csv.gz", low_memory=False)
        raw_rows = len(df)
        X, wls, _ = extract_ecosis_numeric_spectra(df)
        groups = (
            df["Location"].astype(str)
            + "_"
            + df["Site"].fillna("NA").astype(str)
            + "_"
            + df["Replicate"].astype(str)
            + "_"
            + df["Total N Fertilizer"].astype(str)
        ).to_numpy()
        y = df["Total N Fertilizer"].to_numpy()
        group_col_desc = "Location + Site + Replicate + Total N Fertilizer"
        target_col_desc = "Total N Fertilizer"

    elif slug == "eco_angers":
        df = pd.read_csv(RAW_DIR / "ecosis_angers.csv.gz", low_memory=False)
        raw_rows = len(df)
        df = df[df["Measurement_type"].astype(str).str.lower() == "reflectance"].copy()
        X, wls, _ = extract_ecosis_numeric_spectra(df)
        groups = df["Latin Name"].to_numpy()
        y = df["Chlorophyll_a+b ( g/cm )"].to_numpy()
        group_col_desc = "Latin Name (reflectance-only filter)"
        target_col_desc = "Chlorophyll_a+b ( g/cm )"

    elif slug == "eco_sierra_fresh":
        df = pd.read_csv(RAW_DIR / "ecosis_sierra_fresh.csv.gz", low_memory=False)
        raw_rows = len(df)
        # In the EcoSIS export, un-suffixed 350..2500 columns repeat the first scan per sample_id,
        # whereas .1-suffixed columns (350.1..2500.1) hold the 363 unique individual replicate leaf scans.
        dot1_cols = []
        for col in df.columns:
            sc = str(col).strip()
            if sc.endswith(".1"):
                try:
                    wl = float(sc[:-2])
                    if 300.0 <= wl <= 2600.0:
                        dot1_cols.append((wl, col))
                except ValueError:
                    pass
        dot1_cols.sort(key=lambda t: t[0])
        wls = np.array([t[0] for t in dot1_cols], dtype=np.float64)
        X = df[[t[1] for t in dot1_cols]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        groups = df["sample_id"].to_numpy()
        y = df["LMA_value_g/m2"].to_numpy()
        group_col_desc = "sample_id (363 individual leaf replicate spectra, 350-2500 nm)"
        target_col_desc = "LMA_value_g/m2"

    elif slug == "eco_rosa_rugosa":
        df = pd.read_csv(RAW_DIR / "ecosis_rosa_rugosa.csv.gz", low_memory=False)
        raw_rows = len(df)
        X, wls, _ = extract_ecosis_numeric_spectra(df)
        groups = df["plot code"].to_numpy()
        y = df["Leaf nitrogen content per leaf area (mg/mm2)"].to_numpy()
        group_col_desc = "plot code"
        target_col_desc = "Leaf nitrogen content per leaf area (mg/mm2)"

    elif slug == "eco_talladega":
        df = pd.read_csv(RAW_DIR / "ecosis_talladega.csv.gz", low_memory=False)
        raw_rows = len(df)
        X, wls, _ = extract_ecosis_numeric_spectra(df)
        groups = (
            df["Latin Genus"].astype(str).str.strip()
            + "_"
            + df["Latin Species"].astype(str).str.strip()
            + "_"
            + df["DBH"].astype(str)
        ).to_numpy()
        y = df["Leaf mass per area"].to_numpy()
        group_col_desc = "Latin Genus + Latin Species + DBH (individual tree)"
        target_col_desc = "Leaf mass per area"

    elif slug == "dryad_plant_div":
        df = pd.read_csv(raw_path_for("plant_div_spectra.csv"), encoding="latin1", low_memory=False)
        raw_rows = len(df)
        X, wls, _ = extract_ecosis_numeric_spectra(df)
        groups = df["Site_ID"].to_numpy()
        y = df["Elevation"].to_numpy()
        group_col_desc = "Site_ID"
        target_col_desc = "Elevation"

    else:
        raise ValueError(f"Unknown dataset slug: {slug}")

    X_clean, g_clean, y_clean, col_ok, std_ok = clean_matrix(X, groups, y, task)
    wls_clean = wls[col_ok][std_ok]
    assert X_clean.shape[0] <= CFG["max_rows_cap"], f"{slug} exceeds cap"
    assert np.all(np.isfinite(X_clean)), f"Non-finite values in {slug}"

    if task == "clf":
        classes = sorted(list(set(y_clean)))
        cls_map = {c: i for i, c in enumerate(classes)}
        y_enc = np.array([cls_map[c] for c in y_clean], dtype=np.int32)
        grp_maj = pd.Series(y_enc).groupby(g_clean).transform(lambda s: s.value_counts().index[0]).to_numpy()
        hom = float(np.mean(y_enc == grp_maj))
        n_classes = len(classes)
        class_counts = {c: int(np.sum(y_clean == c)) for c in classes}
    else:
        classes = []
        y_enc = y_clean.astype(np.float64)
        gm = pd.Series(y_enc).groupby(g_clean).transform("mean").to_numpy()
        tot_v = float(np.var(y_enc, ddof=1))
        hom = float(1.0 - np.var(y_enc - gm, ddof=1) / tot_v) if tot_v > 0 else 0.0
        n_classes = 0
        class_counts = {}

    # Deterministic content SHA-256 of harmonized arrays (no disk duplication)
    h = hashlib.sha256()
    h.update(X_clean.astype(np.float32).tobytes())
    h.update(wls_clean.astype(np.float32).tobytes())
    h.update("|".join(g_clean.tolist()).encode("utf-8"))
    h.update(y_enc.tobytes())
    mat_sha = h.hexdigest()

    # Enforce read-only harmonized array SHA-256 verification whenever expected_harmonized_sha256.json exists
    exp_harm_path = PROC_DIR / "expected_harmonized_sha256.json"
    if exp_harm_path.exists():
        exp_harm = json.loads(exp_harm_path.read_text(encoding="utf-8"))
        if slug not in exp_harm:
            raise KeyError(f"Dataset '{slug}' missing from expected_harmonized_sha256.json")
        if mat_sha != exp_harm[slug]:
            raise AssertionError(
                f"Harmonized array SHA-256 mismatch for '{slug}': got {mat_sha} != expected {exp_harm[slug]}"
            )

    grp_cat, is_spec = GROUP_TAXONOMY[slug]
    vc = pd.Series(g_clean).value_counts()
    audit = {
        "slug": slug,
        "split": "pilot" if slug in CFG["pilot_datasets"] else "heldout",
        "display_name": meta["display_name"],
        "short_name": meta["short_name"],
        "modality": meta["modality"],
        "domain": meta["domain"],
        "task": task,
        "group_label": meta.get("group_label", ""),
        "target_label": meta.get("target_label", ""),
        "group_category": grp_cat,
        "is_specimen_replicate": bool(is_spec),
        "repository": meta["repository"],
        "canonical_doi": meta["canonical_doi"],
        "license": meta["license"],
        "raw_rows": int(raw_rows),
        "harmonized_n": int(X_clean.shape[0]),
        "n_wavelengths": int(X_clean.shape[1]),
        "wl_min": float(np.min(wls_clean)),
        "wl_max": float(np.max(wls_clean)),
        "group_col_used": group_col_desc,
        "target_col_used": target_col_desc,
        "n_groups": int(len(vc)),
        "n_groups_ge2": int((vc >= 2).sum()),
        "n_groups_ge3": int((vc >= 3).sum()),
        "mean_r": round(float(vc.mean()), 4),
        "median_r": round(float(vc.median()), 4),
        "min_r": int(vc.min()),
        "max_r": int(vc.max()),
        "n_classes": int(n_classes),
        "class_counts": class_counts,
        "target_group_homogeneity": round(hom, 4),
        "y_mean": round(float(np.mean(y_enc)), 4) if task == "reg" else None,
        "y_sd": round(float(np.std(y_enc, ddof=1)), 4) if task == "reg" else None,
        "harmonized_sha256": mat_sha,
    }
    return {
        "X": X_clean,
        "wavelengths": wls_clean,
        "groups": g_clean,
        "y": y_enc,
        "classes": classes,
        "task": task,
        "audit": audit,
    }


def main():
    # Clean any old redundant .npz files from processed/
    for old_npz in PROC_DIR.glob("*.npz"):
        old_npz.unlink()
    checksums = stage_raw_files()
    n_excl = write_excluded_log()
    all_slugs = CFG["pilot_datasets"] + CFG["heldout_datasets"]
    audits = []
    for slug in all_slugs:
        ds = load_dataset(slug)
        a = ds["audit"]
        audits.append(a)
        print(
            f"  [{a['split']:7s}] {slug:20s} | {a['modality']:12s} | {a['task'].upper()} | "
            f"N={a['harmonized_n']:4d} | p={a['n_wavelengths']:4d} | G={a['n_groups']:3d} "
            f"(ge2={a['n_groups_ge2']:3d}, ge3={a['n_groups_ge3']:3d}) | r={a['mean_r']:5.2f} | hom={a['target_group_homogeneity']:.3f}",
            flush=True,
        )

    summary = {
        "n_total_datasets": len(audits),
        "n_pilot": sum(1 for a in audits if a["split"] == "pilot"),
        "n_heldout": sum(1 for a in audits if a["split"] == "heldout"),
        "n_clf_total": sum(1 for a in audits if a["task"] == "clf"),
        "n_reg_total": sum(1 for a in audits if a["task"] == "reg"),
        "n_clf_heldout": sum(1 for a in audits if a["split"] == "heldout" and a["task"] == "clf"),
        "n_reg_heldout": sum(1 for a in audits if a["split"] == "heldout" and a["task"] == "reg"),
        "total_spectra": sum(a["harmonized_n"] for a in audits),
        "total_groups": sum(a["n_groups"] for a in audits),
        "n_excluded_logged": n_excl,
        "raw_total_bytes": sum(v["size_bytes"] for v in checksums.values()),
        "datasets": audits,
    }
    (PROC_DIR / "harmonization_audit.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    pd.DataFrame([{k: v for k, v in a.items() if k != "class_counts"} for a in audits]).to_csv(
        PROC_DIR / "dataset_catalog.csv", index=False
    )
    exp_harm_path = PROC_DIR / "expected_harmonized_sha256.json"
    harm_map = {a["slug"]: a["harmonized_sha256"] for a in audits}
    if exp_harm_path.exists():
        exp_existing = json.loads(exp_harm_path.read_text(encoding="utf-8"))
        assert harm_map == exp_existing, "Harmonized dataset SHA-256 manifest mismatch against expected_harmonized_sha256.json!"
    else:
        exp_harm_path.write_text(json.dumps(harm_map, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(
        f"\nHarmonization complete: {summary['n_total_datasets']} datasets, "
        f"{summary['total_spectra']} spectra, {summary['total_groups']} groups, "
        f"raw={summary['raw_total_bytes']/1e6:.2f} MB (lossless gzipped text)",
        flush=True,
    )


if __name__ == "__main__":
    main()
