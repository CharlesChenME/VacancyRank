"""Convert the pinned Kumagai et al. release to a small, inspectable benchmark.

This is optional. Runtime and training use the committed data, without network.
Only regular data members are read into memory. No pickle or archive extraction.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from ase.geometry import cellpar_to_cell

REVISION = "e310353ecbf698499c85a5ec5416b76e82dcecfd"
CONTENT_SHA256 = "f5fb377a6e1e4fd1fefe352ba862e34cda9899f6651eb9bc157d9a0399266ea9"
COORD_TOL_A = 0.20


def read_host_cif(text):
    """Narrow parser for these archived P1 cells, preserving the original row indices."""
    attrs = {
        line.split()[0]: float(line.split()[1])
        for line in text.splitlines()
        if line.startswith("_cell_")
    }
    params = [attrs["_cell_length_" + c] for c in "abc"]
    params += [attrs["_cell_angle_" + a] for a in ("alpha", "beta", "gamma")]
    fields = text.split("_atom_site_occupancy\n", 1)[1].strip().splitlines()
    rows = [line.split() for line in fields]
    if not all(len(r) == 7 and r[2] == "1" and r[-1] == "1" for r in rows):
        raise ValueError("Unexpected archived CIF layout")
    return params, [r[0] for r in rows], [[float(c) for c in r[3:6]] for r in rows]


def parse_host(info, cif):
    params, symbols, xyz = read_host_cif(cif)
    sites = {}
    claimed = []
    for block in info.split("Irreducible element: ")[1:]:
        name = block.splitlines()[0].strip()
        if not re.fullmatch(r"O\d+", name):
            continue
        chunks = block.split("Equivalent atoms:")[1].splitlines()[0].split()
        ids = []
        for span in chunks:
            lo, hi = map(int, span.split(".."))
            ids.extend(range(lo, hi + 1))
        coord = np.fromstring(block.split("Fractional coordinates:")[1].splitlines()[0], sep=" ")
        delta = coord - np.asarray(xyz[ids[0]])
        if np.max(abs(delta - np.rint(delta))) > 1e-6 or name in sites:
            raise ValueError(f"Oxygen index mismatch: {name}")
        sites[name] = [ids[0], len(ids)]
        claimed += ids
    if sorted(claimed) != [i for i, s in enumerate(symbols) if s == "O"]:
        raise ValueError("Oxygen mapping is incomplete")
    return {
        "cell": params,
        "symbols": symbols,
        "xyz": xyz,
        "sites": sites,
        "space_group": info.splitlines()[0].split(":")[1].strip(),
    }


def parse_site_info(blob):
    files = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as arch:
        for obj in arch:
            if obj.isfile() and obj.name.endswith(("/cell_info.txt", "/supercell.cif")):
                _, formula, name = obj.name.split("/")
                files.setdefault(formula, {})[name] = arch.extractfile(obj).read().decode()
    return {f: parse_host(x["cell_info.txt"], x["supercell.cif"]) for f, x in files.items()}


def parse_energies(raw):
    """Use the declared charges array. Its order varies between sites."""
    out = {}
    for site, entry in raw["defect_energy_summary"]["defect_energies"].items():
        if entry["atom_io"] != {"O": -1} or not re.fullmatch(r"Va_O\d+", site):
            raise ValueError(f"Unexpected defect {site}")
        for charge, de in zip(entry["charges"], entry["defect_energies"], strict=True):
            tag = f"{site}_{charge}"
            correction = de["energy_corrections"]
            if set(correction) != {"pc term", "alignment term"}:
                raise ValueError("Unexpected correction terms")
            parts = [de["formation_energy"], correction["pc term"], correction["alignment term"]]
            key = (site[3:], charge)
            if key in out or not all(math.isfinite(x) for x in parts):
                raise ValueError("Bad energy record")
            detail = raw["defect_details"].get(tag)
            coord = detail[0].get("defect_coords") if detail and detail[0] else None
            out[key] = (parts, de["is_shallow"], raw["unusual_defects"].get(tag), coord)
    return out


def read_release(path):
    raw, hosts, ml = {}, {}, {}
    fingerprints = hashlib.sha256()
    with tarfile.open(path, mode="r|gz", bufsize=2**20) as tar:
        for obj in tar:
            if not obj.isfile() or not obj.name.endswith((".tar.gz", ".csv")):
                continue
            name = obj.name.split("/", 1)[1]
            if obj.size > 40_000_000:
                raise ValueError("Unexpectedly large member")
            blob = tar.extractfile(obj).read()
            fingerprints.update(name.encode() + b"\0" + hashlib.sha256(blob).digest())
            if name == "site_info.tar.gz":
                hosts = parse_site_info(blob)
            elif name.startswith("oxygen_vacancies_db_data/"):
                formula = name.split("/")[1].removesuffix(".tar.gz")
                with tarfile.open(fileobj=io.BytesIO(blob), mode="r|gz") as inner:
                    for m in inner:
                        if m.isfile() and m.name == f"{formula}/defect_visual_data.json":
                            doc = json.load(inner.extractfile(m))
                            if doc["formula"] != formula:
                                raise ValueError(f"Host mismatch: {formula}")
                            raw[formula] = parse_energies(doc)
                            break
            elif name.endswith(".csv"):
                q = int(name[-5])
                for row in csv.DictReader(io.StringIO(blob.decode())):
                    formula, site = row["full_name"].split("_Va_")
                    if formula != row["formula"] or (formula, site, q) in ml:
                        raise ValueError("Ambiguous site ID")
                    ml[formula, site, q] = float(row["vacancy_formation_energy"])
    if fingerprints.hexdigest() != CONTENT_SHA256 or set(hosts) != set(raw):
        raise ValueError(f"Expected unmodified codeload archive of {REVISION}")
    return raw, hosts, ml


def screen(formula, q, host, records, ml):
    names = host["sites"]
    if len(names) < 2:
        return "only_one_oxygen_orbit"
    if any((n, q) not in records for n in names):
        return "missing_defect_energy"
    if any(records[n, q][1] is not False for n in names):
        return "shallow_or_undetermined"
    if any((formula, n, q) not in ml for n in names):
        return "missing_from_ml_release"
    if any(records[n, q][2] for n in names):
        return "flagged_by_source"
    cell = cellpar_to_cell(host["cell"])
    for n, (index, _) in names.items():
        coord = records[n, q][3]
        if coord is None:
            return "unmatched_centre"
        dr = np.array(coord) - host["xyz"][index]
        if np.linalg.norm((dr - np.rint(dr)) @ cell) > COORD_TOL_A:
            return "unmatched_centre"
    return "kept"


def build(archive, out):
    records, hosts, ml = read_release(archive)
    results, summary, rows, changes, excluded = {}, [], [], [], []
    for q in range(3):
        counts = Counter()
        for f, h in sorted(hosts.items()):
            flag = screen(f, q, h, records[f], ml)
            counts[flag] += 1
            if flag != "kept":
                excluded.append([f, q, flag])
                continue
            entry = results.setdefault(f, dict(h, energies={}))
            es = []
            before = []
            for n in h["sites"]:
                vals = records[f][n, q][0]
                es.append(sum(vals))
                before.append(ml[f, n, q])
                rows.append([f, q, n, *vals, ml[f, n, q]])
            if q == 0 and not np.allclose(es, before, atol=1e-6, rtol=0):
                raise ValueError(f"Neutral alignment mismatch for {f}")
            entry["energies"][str(q)] = [round(v - min(es), 10) for v in es]
            if np.argmin(es) != np.argmin(before):
                changes.append([f, q])
        summary.append(
            {
                "q": q,
                "dispositions": dict(sorted(counts.items())),
                "different_argmin": sum(qq == q for _, qq in changes),
            }
        )
    out.mkdir(exist_ok=True, parents=True)
    bmk = out / "benchmarks"
    data = out / "vacancyrank" / "data"
    bmk.mkdir(exist_ok=True, parents=True)
    data.mkdir(exist_ok=True, parents=True)
    encoded = json.dumps(results, separators=(",", ":"), allow_nan=False).encode()
    with (data / "hosts.json.gz").open("wb") as stream:
        with gzip.GzipFile(filename="", mode="wb", mtime=0, fileobj=stream) as f:
            f.write(encoded)
    for name, header, body in [
        ("labels", "formula,q,site,raw_eV,pc_eV,alignment_eV,ml_table_eV", rows),
        ("exclusions", "formula,q,first_exclusion", excluded),
    ]:
        with (bmk / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header.split(","))
            writer.writerows(body)
    stats = {
        "source": REVISION,
        "source_hosts": len(records),
        "ml_table_rows": len(ml),
        "hosts": len(results),
        "ranked_groups": len(records) * 3 - len(excluded),
        "rows": len(rows),
        "screening": summary,
        "uncompressed_sha256": hashlib.sha256(encoded).hexdigest(),
    }
    (bmk / "audit.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/rebuilt"))
    args = p.parse_args()
    build(args.archive, args.out)
