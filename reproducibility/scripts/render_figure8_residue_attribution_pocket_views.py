#!/usr/bin/env python3
"""Render representative residue-attribution pocket views.

The figure is a structural attribution audit.  It uses crystallographic
complexes and model-derived integrated-gradients scores to show whether
high-scoring contact residues are spatially concentrated around the ligand.
It does not perform docking, MD, or biochemical validation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from skimage.measure import marching_cubes

EXPECTED_CASES = (
    "Pioglitazone__PPARG__5Y2O__8N6A501",
    "Ruxolitinib__JAK2__6VGL__RXTA1201",
    "Ruxolitinib__JAK2__6VNK__RXTA1201",
    "Ruxolitinib__JAK2__6WTN__RXTA1204",
)
PANEL_LABELS = dict(zip(EXPECTED_CASES, ("a", "b", "c", "d"), strict=True))
EXPECTED_PDBS = {"5Y2O", "6VGL", "6VNK", "6WTN"}
STANDARD_RESIDUES = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
}
COVALENT_RADII = {
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "S": 1.05,
    "P": 1.07,
    "F": 0.57,
    "CL": 1.02,
    "BR": 1.20,
    "I": 1.39,
}
# Standard amino-acid internal heavy-atom bonds.  These templates keep the
# residue graph chemically connected even when only a local pocket is shown.
# Peptide bonds to neighbouring residues are deliberately omitted because each
# highlighted residue is rendered as an independent, auditable group.
RESIDUE_BOND_TEMPLATES: dict[str, tuple[tuple[str, str], ...]] = {
    "ALA": (("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB")),
    "ARG": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD"), ("CD", "NE"), ("NE", "CZ"),
        ("CZ", "NH1"), ("CZ", "NH2"),
    ),
    "ASN": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "OD1"), ("CG", "ND2"),
    ),
    "ASP": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "OD1"), ("CG", "OD2"),
    ),
    "CYS": (("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"), ("CB", "SG")),
    "GLN": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "NE2"),
    ),
    "GLU": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "OE2"),
    ),
    "GLY": (("N", "CA"), ("CA", "C"), ("C", "O")),
    "HIS": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "ND1"), ("ND1", "CE1"),
        ("CE1", "NE2"), ("NE2", "CD2"), ("CD2", "CG"),
    ),
    "ILE": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG1"), ("CG1", "CD1"), ("CB", "CG2"),
    ),
    "LEU": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD1"), ("CG", "CD2"),
    ),
    "LYS": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD"), ("CD", "CE"), ("CE", "NZ"),
    ),
    "MET": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "SD"), ("SD", "CE"),
    ),
    "PHE": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD1"), ("CD1", "CE1"),
        ("CE1", "CZ"), ("CZ", "CE2"), ("CE2", "CD2"), ("CD2", "CG"),
    ),
    "PRO": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD"), ("CD", "N"),
    ),
    "SER": (("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"), ("CB", "OG")),
    "THR": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "OG1"), ("CB", "CG2"),
    ),
    "TRP": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD1"), ("CD1", "NE1"), ("NE1", "CE2"),
        ("CE2", "CD2"), ("CD2", "CG"), ("CE2", "CZ2"), ("CZ2", "CH2"),
        ("CH2", "CZ3"), ("CZ3", "CE3"), ("CE3", "CD2"),
    ),
    "TYR": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG"), ("CG", "CD1"), ("CD1", "CE1"),
        ("CE1", "CZ"), ("CZ", "CE2"), ("CE2", "CD2"), ("CD2", "CG"),
        ("CZ", "OH"),
    ),
    "VAL": (
        ("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
        ("CB", "CG1"), ("CB", "CG2"),
    ),
}
ORANGE_RED = LinearSegmentedColormap.from_list(
    "attribution_orange_red", ["#F4A261", "#E76F51", "#9D0208"]
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _element(atom_name: str, raw_element: str) -> str:
    value = raw_element.strip().upper()
    if value:
        return value
    letters = "".join(char for char in atom_name.upper() if char.isalpha())
    if letters.startswith("CL"):
        return "CL"
    if letters.startswith("BR"):
        return "BR"
    return letters[:1] or "C"


def parse_pdb(path: Path) -> tuple[dict[int, dict[str, Any]], set[tuple[int, int]]]:
    atoms: dict[int, dict[str, Any]] = {}
    bonds: set[tuple[int, int]] = set()
    model_seen = False
    model_finished = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        record = line[:6].strip().upper()
        if record == "MODEL":
            if model_seen:
                break
            model_seen = True
            continue
        if record == "ENDMDL":
            model_finished = True
            if model_seen:
                break
            continue
        if model_finished:
            break
        if record not in {"ATOM", "HETATM"}:
            if record == "CONECT":
                fields = line[6:].split()
                if len(fields) >= 2:
                    try:
                        source = int(fields[0])
                        for token in fields[1:]:
                            target = int(token)
                            if source != target:
                                bonds.add(tuple(sorted((source, target))))
                    except ValueError:
                        pass
            continue
        try:
            serial = int(line[6:11])
            xyz = np.asarray(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                dtype=float,
            )
            resseq = int(line[22:26])
        except (ValueError, IndexError):
            continue
        altloc = line[16:17].strip()
        if altloc not in {"", "A", "1"}:
            continue
        atoms[serial] = {
            "serial": serial,
            "record": record,
            "name": line[12:16].strip(),
            "element": _element(line[12:16], line[76:78]),
            "resname": line[17:20].strip().upper(),
            "chain": line[21:22].strip() or " ",
            "resseq": resseq,
            "icode": line[26:27].strip() or " ",
            "coord": xyz,
        }
    return atoms, bonds


def is_heavy(atom: dict[str, Any]) -> bool:
    return atom["element"] not in {"H", "D"} and not str(atom["name"]).upper().startswith("H")


def infer_bonds(atom_items: list[dict[str, Any]]) -> set[tuple[int, int]]:
    inferred: set[tuple[int, int]] = set()
    for index, first in enumerate(atom_items):
        for second in atom_items[index + 1 :]:
            radius_a = COVALENT_RADII.get(first["element"], 0.77)
            radius_b = COVALENT_RADII.get(second["element"], 0.77)
            distance = float(np.linalg.norm(first["coord"] - second["coord"]))
            if 0.72 * (radius_a + radius_b) <= distance <= 1.28 * (radius_a + radius_b):
                inferred.add(tuple(sorted((first["serial"], second["serial"]))))
    return inferred


def bonds_for_group(
    atom_items: list[dict[str, Any]], explicit_bonds: set[tuple[int, int]]
) -> set[tuple[int, int]]:
    serials = {atom["serial"] for atom in atom_items}
    bonds = {bond for bond in explicit_bonds if set(bond).issubset(serials)}
    return bonds or infer_bonds(atom_items)


def group_atoms(
    atoms: dict[int, dict[str, Any]],
    chain: str,
    resseq: int,
    resname: str,
) -> list[dict[str, Any]]:
    return [
        atom
        for atom in atoms.values()
        if atom["chain"] == chain
        and int(atom["resseq"]) == int(resseq)
        and atom["resname"] == resname.upper()
        and is_heavy(atom)
    ]


def residue_atoms(
    atoms: dict[int, dict[str, Any]], chain: str, resseq: int
) -> list[dict[str, Any]]:
    return [
        atom
        for atom in atoms.values()
        if atom["record"] == "ATOM"
        and atom["chain"] == chain
        and int(atom["resseq"]) == int(resseq)
        and is_heavy(atom)
    ]


def ca_trace(
    atoms: dict[int, dict[str, Any]], chain: str, center: np.ndarray, radius: float
) -> np.ndarray:
    selected = [
        atom["coord"]
        for atom in atoms.values()
        if atom["record"] == "ATOM"
        and atom["chain"] == chain
        and atom["name"].upper() == "CA"
        and float(np.linalg.norm(atom["coord"] - center)) <= radius
    ]
    return np.asarray(selected, dtype=float)


def contact_cloud(
    atoms: dict[int, dict[str, Any]],
    chain: str,
    center: np.ndarray,
    radius: float,
) -> np.ndarray:
    coords = [
        atom["coord"]
        for atom in atoms.values()
        if atom["record"] == "ATOM"
        and atom["chain"] == chain
        and is_heavy(atom)
        and float(np.linalg.norm(atom["coord"] - center)) <= radius
    ]
    return np.asarray(coords, dtype=float)


def translate_case_coordinates(
    coords: np.ndarray, center: np.ndarray, basis: np.ndarray
) -> np.ndarray:
    if coords.size == 0:
        return coords
    return (coords - center) @ basis


def make_basis(coords: np.ndarray) -> np.ndarray:
    if len(coords) < 3:
        return np.eye(3)
    centered = coords - coords.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    basis = vh.T
    if np.linalg.det(basis) < 0:
        basis[:, -1] *= -1
    return basis


def plot_atom_surface(
    ax: Any,
    coords: np.ndarray,
    extent: float,
    color: str = "#BDBDBD",
    alpha: float = 0.12,
) -> None:
    """Draw a low-opacity local molecular surface from atom positions."""
    if len(coords) < 4:
        return
    step = 0.65
    grid_size = int(round((2.0 * extent) / step)) + 1
    volume = np.zeros((grid_size, grid_size, grid_size), dtype=np.uint8)
    atom_radius = 1.55
    radius_steps = int(np.ceil(atom_radius / step))
    offsets = [
        (dx, dy, dz)
        for dx in range(-radius_steps, radius_steps + 1)
        for dy in range(-radius_steps, radius_steps + 1)
        for dz in range(-radius_steps, radius_steps + 1)
        if (dx * step) ** 2 + (dy * step) ** 2 + (dz * step) ** 2
        <= atom_radius**2
    ]
    for coord in coords:
        center = np.rint((coord + extent) / step).astype(int)
        for dx, dy, dz in offsets:
            index = center + np.asarray((dx, dy, dz), dtype=int)
            if np.all(index >= 0) and np.all(index < grid_size):
                volume[tuple(index)] = 1
    if not volume.any():
        return
    vertices, faces, _, _ = marching_cubes(volume.astype(float), level=0.5)
    vertices = vertices * step - extent
    ax.plot_trisurf(
        vertices[:, 0],
        vertices[:, 1],
        vertices[:, 2],
        triangles=faces,
        color=color,
        alpha=alpha,
        linewidth=0.0,
        edgecolor="none",
        shade=False,
        zorder=1,
    )


def plot_sticks(
    ax: Any,
    atom_items: list[dict[str, Any]],
    explicit_bonds: set[tuple[int, int]],
    center: np.ndarray,
    basis: np.ndarray,
    color: str | np.ndarray,
    linewidth: float,
    atom_size: float,
) -> None:
    if not atom_items:
        return
    atom_by_serial = {atom["serial"]: atom for atom in atom_items}
    coords = np.asarray([atom["coord"] for atom in atom_items])
    transformed = translate_case_coordinates(coords, center, basis)
    if isinstance(color, str):
        colors = color
    else:
        colors = color
    ax.scatter(
        transformed[:, 0],
        transformed[:, 1],
        transformed[:, 2],
        s=atom_size,
        color=colors,
        depthshade=False,
        edgecolors="none",
        zorder=5,
    )
    for first_serial, second_serial in bonds_for_group(atom_items, explicit_bonds):
        if first_serial not in atom_by_serial or second_serial not in atom_by_serial:
            continue
        first = translate_case_coordinates(
            atom_by_serial[first_serial]["coord"][None, :], center, basis
        )[0]
        second = translate_case_coordinates(
            atom_by_serial[second_serial]["coord"][None, :], center, basis
        )[0]
        ax.plot(
            [first[0], second[0]],
            [first[1], second[1]],
            [first[2], second[2]],
            color=color,
            lw=linewidth,
            alpha=0.95,
            solid_capstyle="round",
            zorder=4,
        )


def _clean_path(root: Path, value: str) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def load_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    attribution_path = Path(args.attribution_csv).resolve()
    metrics_path = Path(args.case_metrics_csv).resolve()
    cases_path = Path(args.cases_csv).resolve()
    attribution = pd.read_csv(attribution_path)
    metrics = pd.read_csv(metrics_path)
    cases = pd.read_csv(cases_path)
    if "method" not in attribution.columns:
        raise ValueError("attribution CSV must include method")
    attribution = attribution.loc[attribution["method"].astype(str) == args.method].copy()
    if attribution.empty:
        raise ValueError(f"no attribution rows found for method={args.method}")
    missing = sorted(set(EXPECTED_CASES) - set(attribution["case_id"].astype(str)))
    if missing:
        raise ValueError(f"missing expected cases in attribution CSV: {missing}")
    metrics = metrics.loc[
        metrics["case_id"].astype(str).isin(EXPECTED_CASES)
        & (metrics["method"].astype(str) == args.method)
    ].copy()
    if len(metrics) != len(EXPECTED_CASES):
        raise ValueError("case metrics do not contain one row for each selected case")
    cases = cases.loc[cases["case_id"].astype(str).isin(EXPECTED_CASES)].copy()
    if len(cases) != len(EXPECTED_CASES):
        raise ValueError("cases CSV does not contain one row for each selected case")
    return attribution, metrics, cases


def render_case(
    ax: Any,
    case: pd.Series,
    attribution: pd.DataFrame,
    metrics: pd.Series,
    project_root: Path,
    top_contact_residues: int,
    contact_cutoff: float,
) -> list[dict[str, Any]]:
    structure_path = _clean_path(project_root, str(case["structure_path"]))
    if not structure_path.exists():
        raise FileNotFoundError(structure_path)
    atoms, explicit_bonds = parse_pdb(structure_path)
    chain = str(case["protein_chain"]).strip() or "A"
    ligand_chain = str(case["ligand_chain"]).strip() or chain
    ligand_resname = str(case["ligand_resname"]).strip().upper()
    ligand_resseq = int(case["ligand_resseq"])
    ligand = group_atoms(atoms, ligand_chain, ligand_resseq, ligand_resname)
    if not ligand:
        raise ValueError(f"ligand atoms not found for {case['case_id']}")
    ligand_coords = np.asarray([atom["coord"] for atom in ligand])
    ligand_center = ligand_coords.mean(axis=0)
    local_context = contact_cloud(atoms, chain, ligand_center, 14.0)
    if len(local_context) < 3:
        local_context = ca_trace(atoms, chain, ligand_center, 14.0)
    basis = make_basis(np.vstack([local_context, ligand_coords]))

    ca_coords = ca_trace(atoms, chain, ligand_center, 14.0)
    if len(ca_coords):
        transformed = translate_case_coordinates(ca_coords, ligand_center, basis)
        ax.plot(
            transformed[:, 0],
            transformed[:, 1],
            transformed[:, 2],
            color="#D9D9D9",
            lw=1.1,
            alpha=0.72,
            zorder=1,
        )
    cloud = contact_cloud(atoms, chain, ligand_center, 10.0)
    if len(cloud):
        transformed = translate_case_coordinates(cloud, ligand_center, basis)
        ax.scatter(
            transformed[:, 0],
            transformed[:, 1],
            transformed[:, 2],
            s=7,
            color="#C9C9C9",
            alpha=0.085,
            depthshade=False,
            zorder=0,
        )
    shell = contact_cloud(atoms, chain, ligand_center, contact_cutoff)
    if len(shell):
        transformed = translate_case_coordinates(shell, ligand_center, basis)
        plot_atom_surface(
            ax,
            transformed,
            extent=10.5,
            color="#BDBDBD",
            alpha=0.12,
        )
        ax.scatter(
            transformed[:, 0],
            transformed[:, 1],
            transformed[:, 2],
            s=13,
            color="#BEBEBE",
            alpha=0.14,
            depthshade=False,
            zorder=2,
        )
    plot_sticks(
        ax,
        ligand,
        explicit_bonds,
        ligand_center,
        basis,
        color="#18A9B5",
        linewidth=2.3,
        atom_size=18,
    )

    selected = attribution.loc[
        (attribution["case_id"].astype(str) == str(case["case_id"]))
        & (pd.to_numeric(attribution["contact_label"], errors="coerce") > 0)
        & (pd.to_numeric(attribution["attribution_score"], errors="coerce") > 0)
    ].copy()
    selected["attribution_score"] = pd.to_numeric(
        selected["attribution_score"], errors="coerce"
    )
    selected = selected.dropna(subset=["attribution_score"]).sort_values(
        "attribution_score", ascending=False
    )
    selected = selected.head(top_contact_residues)
    scores = selected["attribution_score"].to_numpy(dtype=float)
    norm = Normalize(
        vmin=float(scores.min()) if len(scores) else 0.0,
        vmax=float(scores.max()) if len(scores) else 1.0,
    )
    source_rows: list[dict[str, Any]] = []
    for rank, (_, residue_row) in enumerate(selected.iterrows(), start=1):
        resseq = int(residue_row["resseq"])
        residues = residue_atoms(atoms, chain, resseq)
        facing_residues = [
            atom
            for atom in residues
            if float(
                np.min(
                    np.linalg.norm(
                        np.asarray(atom["coord"])[None, :] - ligand_coords,
                        axis=1,
                    )
                )
            )
            <= contact_cutoff + 0.5
        ]
        residues = facing_residues or residues
        color = ORANGE_RED(norm(float(residue_row["attribution_score"])))
        plot_sticks(
            ax,
            residues,
            explicit_bonds,
            ligand_center,
            basis,
            color=color,
            linewidth=1.45,
            atom_size=10,
        )
        if rank <= 3 and residues:
            residue_center = np.mean([atom["coord"] for atom in residues], axis=0)
            label_point = translate_case_coordinates(
                residue_center[None, :], ligand_center, basis
            )[0]
            ax.text(
                label_point[0],
                label_point[1],
                label_point[2],
                f"{residue_row['aa']}{resseq}",
                color="#6D1A15",
                fontsize=5.5,
                zorder=8,
            )
        source_rows.append(
            {
                "panel": PANEL_LABELS[str(case["case_id"])],
                "case_id": str(case["case_id"]),
                "drug_name": str(case["drug_name"]),
                "target_name": str(case["target_name"]),
                "pdb_id": str(case["pdb_id"]).upper(),
                "method": "integrated_gradients",
                "rank": rank,
                "chain_id": chain,
                "resseq": resseq,
                "aa": str(residue_row["aa"]),
                "attribution_score": float(residue_row["attribution_score"]),
                "min_ligand_distance_angstrom": float(residue_row["min_ligand_distance"]),
                "contact_label": int(residue_row["contact_label"]),
            }
        )

    all_coords = np.vstack([local_context, ligand_coords])
    transformed = translate_case_coordinates(all_coords, ligand_center, basis)
    extent = 10.5
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)
    ax.set_zlim(-extent, extent)
    ax.set_box_aspect((1, 1, 1))
    view_angles = {
        "5Y2O": (22, -58),
        "6VGL": (20, -64),
        "6VNK": (24, -48),
        "6WTN": (18, -72),
    }
    elev, azim = view_angles.get(str(case["pdb_id"]).upper(), (22, -60))
    ax.set_proj_type("ortho")
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    panel = PANEL_LABELS[str(case["case_id"])]
    pdb_id = str(case["pdb_id"]).upper()
    ax.text2D(0.02, 0.96, panel, transform=ax.transAxes, fontsize=9, fontweight="bold")
    ax.text2D(
        0.50,
        0.96,
        pdb_id,
        transform=ax.transAxes,
        ha="center",
        fontsize=8,
        fontweight="bold",
    )
    return source_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Render residue attribution pocket views")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--attribution-csv", type=Path, required=True)
    parser.add_argument("--case-metrics-csv", type=Path, required=True)
    parser.add_argument("--cases-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", default="integrated_gradients")
    parser.add_argument("--top-contact-residues", type=int, default=12)
    parser.add_argument("--contact-cutoff", type=float, default=5.0)
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    attribution, metrics, cases = load_inputs(args)
    case_lookup = {str(row["case_id"]): row for _, row in cases.iterrows()}
    metric_lookup = {str(row["case_id"]): row for _, row in metrics.iterrows()}
    setup = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.0,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
    mpl.rcParams.update(setup)
    fig = plt.figure(figsize=(7.25, 6.10), constrained_layout=False)
    grid = fig.add_gridspec(2, 2, wspace=0.01, hspace=0.01)
    axes = [fig.add_subplot(grid[index // 2, index % 2], projection="3d") for index in range(4)]
    source_rows: list[dict[str, Any]] = []
    for ax, case_id in zip(axes, EXPECTED_CASES, strict=True):
        source_rows.extend(
            render_case(
                ax,
                case_lookup[case_id],
                attribution,
                metric_lookup[case_id],
                project_root,
                int(args.top_contact_residues),
                float(args.contact_cutoff),
            )
        )
    handles = [
        Line2D([0], [0], color="#18A9B5", lw=2.5, label="co-crystal ligand"),
        Line2D([0], [0], color="#C64B30", lw=2.5, label="positive contact attribution"),
        Line2D([0], [0], color="#BEBEBE", lw=5.0, alpha=0.45, label="contact shell"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.995),
        ncol=3,
        frameon=False,
        fontsize=6.2,
        handlelength=1.8,
        columnspacing=1.0,
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.01)
    stem = output_dir / "figure8_residue_attribution_pocket_views"
    fig.savefig(str(stem) + ".svg", bbox_inches="tight")
    fig.savefig(str(stem) + ".pdf", bbox_inches="tight")
    fig.savefig(str(stem) + ".png", dpi=600, bbox_inches="tight")
    fig.savefig(str(stem) + ".tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)

    source_path = output_dir / "figure8_residue_attribution_source_data.csv"
    with source_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(source_rows[0]))
        writer.writeheader()
        writer.writerows(source_rows)
    metrics_path = output_dir / "figure8_case_metrics.csv"
    metric_columns = [
        "case_id",
        "method",
        "contact_auroc",
        "contact_auprc",
        "enrichment_at_10",
        "enrichment_at_20",
        "spearman_score_vs_negative_distance",
    ]
    metrics.loc[:, metric_columns].to_csv(metrics_path, index=False)
    caption = (
        "# Figure 8 | Representative residue-attribution pocket views\n\n"
        "Representative views from the structural attribution audit. (a) Pioglitazone-PPARG "
        "(5Y2O), (b) Ruxolitinib-JAK2 (6VGL), (c) Ruxolitinib-JAK2 (6VNK), and (d) "
        "Ruxolitinib-JAK2 (6WTN). Cyan sticks denote the crystallographic ligand; the "
        "translucent gray context denotes the local protein and ligand-contact shell; "
        "orange-to-red sticks denote positive integrated-gradients contact residues, "
        "ranked by attribution score. Contact residues are defined by a heavy-atom "
        "distance cutoff of 5.0 Angstrom. The views are representative visualization "
        "of the eight-complex structural audit and do not establish binding-site "
        "identification, docking correctness, biochemical binding, or efficacy."
    )
    (output_dir / "figure8_residue_attribution_caption.md").write_text(
        caption + "\n", encoding="utf-8"
    )
    input_paths = {
        "attribution": Path(args.attribution_csv).resolve(),
        "case_metrics": Path(args.case_metrics_csv).resolve(),
        "cases": Path(args.cases_csv).resolve(),
    }
    manifest = {
        "schema_version": 1,
        "figure_id": "figure8_residue_attribution_pocket_views",
        "protocol_id": "SCRDTI-RESIDUE-ATTRIBUTION-STRUCTURAL-AUDIT-V1",
        "archetype": "image_plate_plus_quantitative_source_data",
        "backend": "python_matplotlib_3d",
        "method": args.method,
        "contact_cutoff_angstrom": float(args.contact_cutoff),
        "top_contact_residues_per_panel": int(args.top_contact_residues),
        "surface_representation": "atom_density_isosurface_plus_backbone_trace",
        "selected_cases": list(EXPECTED_CASES),
        "selected_pdbs": sorted(EXPECTED_PDBS),
        "figure_size_in": [7.25, 6.10],
        "figure_size_mm": [184.15, 154.94],
        "input_files": {
            key: {"path": str(path), "sha256": sha256(path)}
            for key, path in input_paths.items()
        },
        "source_data": {
            "residue_rows": str(source_path),
            "residue_rows_sha256": sha256(source_path),
            "case_metrics": str(metrics_path),
            "case_metrics_sha256": sha256(metrics_path),
        },
        "outputs": {
            "svg": str(stem) + ".svg",
            "pdf": str(stem) + ".pdf",
            "png": str(stem) + ".png",
            "tiff": str(stem) + ".tiff",
            "caption": str(output_dir / "figure8_residue_attribution_caption.md"),
        },
        "claim_boundary": (
            "Model-derived residue attributions are shown in crystallographic pocket context. "
            "This is a structural attribution audit, not docking, MD, biochemical validation, "
            "or proof of true binding residues."
        ),
        "plot_checks": {
            "editable_svg_text": True,
            "vector_pdf": True,
            "raster_preview_dpi": 600,
            "no_docking": True,
            "no_md": True,
            "no_wet_lab_claim": True,
        },
    }
    write_json(output_dir / "figure8_residue_attribution_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
