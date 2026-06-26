"""Download public NHANES files from CDC and cache local analysis copies."""
from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

CYCLES = {
    "2011-2012": "G",
    "2013-2014": "H",
    "2015-2016": "I",
    "2017-2018": "J",
}

FILES = {
    "demo": "DEMO_{p}.XPT",
    "body": "BMX_{p}.XPT",
    "diabetes_q": "DIQ_{p}.XPT",
    "glycohemoglobin": "GHB_{p}.XPT",
    "fasting_glucose": "GLU_{p}.XPT",
}

BASE_URL = "https://wwwn.cdc.gov/Nchs/Nhanes/{cycle}/{file}"


def raw_dir(base_dir: str | Path = "outputs") -> Path:
    """Return the raw-data directory, creating it if needed."""
    path = Path(base_dir) / "raw"
    path.mkdir(parents=True, exist_ok=True)
    return path


def component_path(cycle: str, component: str, base_dir: str | Path = "outputs") -> Path:
    """Return the expected local XPT path for a NHANES component."""
    prefix = CYCLES[cycle]
    return raw_dir(base_dir) / FILES[component].format(p=prefix)


def component_url(cycle: str, component: str) -> str:
    """Return the public CDC URL for a NHANES component."""
    prefix = CYCLES[cycle]
    filename = FILES[component].format(p=prefix)
    return BASE_URL.format(cycle=cycle, file=filename)


def download_nhanes(base_dir: str | Path = "outputs", force: bool = False) -> dict[str, Path]:
    """Download all required NHANES XPT files and return a manifest.

    The function stores the original public-use XPT files, plus pickle caches used
    only to accelerate repeated local runs. No local files are assumed to exist.
    """
    manifest: dict[str, Path] = {}
    provenance_rows: list[dict[str, str]] = []
    for cycle in CYCLES:
        for component in FILES:
            path = component_path(cycle, component, base_dir)
            url = component_url(cycle, component)
            manifest[f"{cycle}_{component}"] = path
            if force or not path.exists():
                print(f"Downloading {url}")
                urlretrieve(url, path)
            cache = path.with_suffix(".pkl")
            if force or not cache.exists() or cache.stat().st_mtime < path.stat().st_mtime:
                pd.read_sas(path, format="xport").to_pickle(cache)
            provenance_rows.append({"cycle": cycle, "component": component, "url": url, "local_xpt": str(path), "local_cache": str(cache)})
    pd.DataFrame(provenance_rows).to_csv(Path(base_dir) / "download_manifest.csv", index=False)
    return manifest


def load_component(cycle: str, component: str, base_dir: str | Path = "outputs") -> pd.DataFrame:
    """Load a downloaded NHANES component and add a cycle label."""
    path = component_path(cycle, component, base_dir)
    cache = path.with_suffix(".pkl")
    if not cache.exists():
        download_nhanes(base_dir)
    df = pd.read_pickle(cache)
    df["cycle"] = cycle
    return df


if __name__ == "__main__":
    download_nhanes()
