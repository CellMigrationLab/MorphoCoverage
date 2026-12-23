"""Fetch the study's public tables: 16 wells on 8 plates of cpg0016-jump (CC0), source_4.

Per cell: CellProfiler features (Cells.csv joined to Nuclei.csv, fluorescence channels only) and
two embeddings (EfficientNet per channel, CPCNN). At most ``CELLS`` cells a field are kept, drawn
once with a fixed seed. Every downloaded file enters a SHA-256 checksum per well and kind
(``checksums.csv``); a second run is refused when one differs. Run alone, it needs only pandas,
numpy and pyarrow:

    python -I fetch.py --out /somewhere/outside/the/repository
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import re
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
URL = "https://cellpainting-gallery.s3.amazonaws.com/cpg0016-jump/source_4/"
LAYOUT = "https://raw.githubusercontent.com/jump-cellpainting/datasets/main/metadata/well.csv.gz"
EFFICIENTNET = "efficientnet_v2_imagenet21k_s_feature_vector_2_0260bc96"
CPCNN = "cpcnn_zenodo_7114558"
# One TARGET2 plate a batch: the first eight batches of the source, a week or more apart.
PLATES = {
    "BR00121438": "2021_04_26_Batch1",
    "BR00121437": "2021_05_31_Batch2",
    "BR00121436": "2021_05_10_Batch3",
    "BR00121425": "2021_05_17_Batch4",
    "BR00121430": "2021_06_07_Batch5",
    "BR00121429": "2021_06_14_Batch6",
    "BR00121424": "2021_06_21_Batch7",
    "BR00121428": "2021_07_12_Batch8",
}
# The consortium's positive-control compounds (JCP2022 identifiers).
COMPOUNDS = {
    "JCP2022_085227": "aloxistatin",
    "JCP2022_037716": "AMG900",
    "JCP2022_025848": "dexamethasone",
    "JCP2022_046054": "FK-866",
    "JCP2022_035095": "LY2109761",
    "JCP2022_064022": "NVS-PAK1-1",
    "JCP2022_050797": "quinidine",
    "JCP2022_012818": "TC-S-7004",
}
DMSO = "JCP2022_033924"
SITES = range(1, 10)
CELLS = 40
FAMILIES = ("AreaShape", "Intensity", "Texture", "Granularity", "RadialDistribution")
FAMILIES += ("Correlation", "Neighbors")
CHANNELS = ("AGP", "DNA", "ER", "Mito", "RNA")
# Positions and identities, never measurements.
DROPPED = re.compile(r"Center|BoundingBox|ObjectNumber|AngleBetween|BF|Brightfield|Orientation")


def get(url: str) -> bytes:
    """The bytes at ``url``, tried four times."""
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as answer:
                return answer.read()
        except (OSError, http.client.HTTPException):
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))
    raise AssertionError


def wells() -> pd.DataFrame:
    """The 16 wells: one per compound (its first), 4 DMSO as control, 4 as false conditions."""
    table = pd.read_csv(io.BytesIO(get(LAYOUT)), compression="gzip")
    plate = table[table["Metadata_Plate"] == "BR00121438"]
    held = plate.groupby("Metadata_JCP2022")["Metadata_Well"].apply(sorted)
    rows = [(held[code][0], name) for code, name in COMPOUNDS.items()]
    spread = held[DMSO][::8]
    rows += [(well, "DMSO") for well in spread[::2]]
    rows += [(well, f"false{i + 1}") for i, well in enumerate(spread[1::2])]
    return pd.DataFrame(rows, columns=["well", "condition"])


def drawn(table: pd.DataFrame, key: str) -> pd.DataFrame:
    """At most ``CELLS`` rows, by a seed that depends on the field only."""
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    rows = np.random.default_rng(seed).permutation(len(table))[:CELLS]
    return table.iloc[np.sort(rows)]


def measured(cells: pd.DataFrame, nuclei: pd.DataFrame) -> pd.DataFrame:
    """The measurement columns of both compartments, joined by object."""
    parts = []
    for name, table in (("Cells", cells), ("Nuclei", nuclei)):
        kept = [c for c in table if c.split("_")[0] in FAMILIES and not DROPPED.search(c)]
        part = table.set_index("ObjectNumber")[kept].astype("float32")
        parts.append(part.add_prefix(f"{name}_"))
    return parts[0].join(parts[1], how="inner").reset_index(drop=True)


def one_well(args: tuple[Path, str, str, str]) -> Path:
    """One well of one plate: its checksums and its three tables, kept in a folder of its own so
    that a second run resumes."""
    out, plate, well, condition = args
    folder = out / "wells" / f"{plate}-{well}"
    if (folder / "sums.csv").exists():
        return folder
    batch = PLATES[plate]
    found: dict[str, list[pd.DataFrame]] = {"named": [], "efficientnet": [], "cpcnn": []}
    digests: dict[str, list[str]] = {k: [] for k in found}

    def read(kind: str, path: str) -> io.BytesIO:
        content = get(URL + path)
        digests[kind].append(hashlib.sha256(content).hexdigest())
        return io.BytesIO(content)

    def labelled(table: pd.DataFrame, site: int) -> pd.DataFrame:
        table = drawn(table, f"{plate}-{well}-{site}")
        meta = {"plate": plate, "well": well, "condition": condition, "site": site}
        table = table.drop(columns=list(meta), errors="ignore").reset_index(drop=True)
        return pd.concat([table, pd.DataFrame(meta, index=table.index)], axis=1)

    path = f"workspace_dl/embeddings/{EFFICIENTNET}/{batch}/{plate}/{well}/embedding.parquet"
    vectors = pd.read_parquet(read("efficientnet", path))
    for site in SITES:
        base = f"workspace/analysis/{batch}/{plate}/analysis/{plate}-{well}-{site}/"
        tables = [pd.read_csv(read("named", base + f"{t}.csv")) for t in ("Cells", "Nuclei")]
        found["named"].append(labelled(measured(*tables), site))
        here = vectors[vectors["site"].astype(int) == site]
        found["efficientnet"].append(labelled(here, site))
        path = f"workspace_dl/embeddings/{CPCNN}/{batch}/{plate}/{well}-{site:02d}/"
        cnn = pd.read_parquet(read("cpcnn", path + "embedding.parquet"))
        found["cpcnn"].append(labelled(cnn, site))
    sums = [
        {
            "plate": plate,
            "well": well,
            "kind": kind,
            "files": str(len(parts)),
            "sha256": hashlib.sha256("".join(parts).encode()).hexdigest(),
        }
        for kind, parts in digests.items()
    ]
    folder.mkdir(parents=True, exist_ok=True)
    for kind, parts in found.items():
        pd.concat(parts, ignore_index=True).to_parquet(folder / f"{kind}.parquet")
    pd.DataFrame(sums).to_csv(folder / "sums.csv", index=False)
    return folder


def save(out: Path, kind: str, table: pd.DataFrame) -> None:
    """``<kind>.csv`` (who each cell is) and ``<kind>.npy`` (its numbers), ``.txt`` their names."""
    meta = ["plate", "well", "condition", "site"]
    if kind == "named":
        columns = [c for c in table if c not in meta]
        values = table[columns].to_numpy("float32")
    else:
        meta.append("region_outside_image")
        blocks = [c for c in table if c.endswith("_emb")]
        columns = [f"{b[:-4]}_{i}" for b in blocks for i in range(len(table[b].iloc[0]))]
        values = np.hstack([np.stack(table[b].to_list()).astype("float32") for b in blocks])
    np.save(out / f"{kind}.npy", values)
    (out / f"{kind}.txt").write_text("\n".join(columns) + "\n")
    table[meta].to_csv(out / f"{kind}.csv", index=False)
    print(kind, values.shape, "missing", int(np.isnan(values).sum()), flush=True)


def main() -> None:
    """Fetch every well, check or write the checksums, save the tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    layout = wells()
    jobs = [(args.out, p, w, c) for p in PLATES for w, c in layout.itertuples(index=False)]
    with ProcessPoolExecutor(args.workers) as pool:
        found = []
        for i, one in enumerate(pool.map(one_well, jobs)):
            found.append(one)
            print(f"{i + 1}/{len(jobs)}", flush=True)
    sums = pd.concat([pd.read_csv(f / "sums.csv", dtype=str) for f in found], ignore_index=True)
    kept = HERE / "checksums.csv"
    if kept.exists():
        if not pd.read_csv(kept, dtype=str).equals(sums):
            raise SystemExit("the downloaded files differ from checksums.csv")
    else:
        sums.to_csv(kept, index=False)
    for kind in ("named", "efficientnet", "cpcnn"):
        parts = [pd.read_parquet(f / f"{kind}.parquet") for f in found]
        save(args.out, kind, pd.concat(parts, ignore_index=True))


if __name__ == "__main__":
    main()
