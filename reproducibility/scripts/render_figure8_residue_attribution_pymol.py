#!/usr/bin/env python3
"""Render Figure 8 structural panels with headless PyMOL.

The molecular images are produced by PyMOL's ray tracer.  This script keeps
the quantitative residue-attribution selection and a separate coordinate-level
geometry audit in Python.  It never creates bonds from a cropped subset of a
residue: PyMOL receives the complete PDB and renders complete highlighted
residues using its own residue templates and depth buffer.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

EXPECTED_CASES = (
    "Pioglitazone__PPARG__5Y2O__8N6A501",
    "Ruxolitinib__JAK2__6VGL__RXTA1201",
    "Ruxolitinib__JAK2__6VNK__RXTA1201",
    "Ruxolitinib__JAK2__6WTN__RXTA1204",
)
PANEL_LABELS = dict(zip(EXPECTED_CASES, ("a", "b", "c", "d"), strict=True))
EXPECTED_PDBS = {"5Y2O", "6VGL", "6VNK", "6WTN"}
PROTOCOL_ID = (
    "SCRDTI-RESIDUE-ATTRIBUTION-STRUCTURAL-AUDIT-"
    "V30-NEAREST-HEAVY-ATOM-DISTANCES-PYMOL"
)
VDW_RADII = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
}
RAY_WIDTH = 1800
RAY_HEIGHT = 1250
POCKET_SURFACE_CUTOFF = 4.0
ATTRIBUTION_SURFACE_SHELL_CUTOFF = 4.6
ATTRIBUTION_RAMP_RANGE = (1.0, 1.6, 2.4, 3.4)
DEFAULT_PROTEIN_CONTEXT_RADIUS = 11.0
DEFAULT_TOP_CONTACT_RESIDUES = 6
DIRECT_RESIDUE_LABEL_COUNT = 3
PYMOL_IN_SCENE_RESIDUE_LABEL_COUNT = 0
CALLOUT_ANCHOR_COLORS = (
    (1.0, 0.0, 1.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)
PANEL_CALLOUT_LAYOUT = {
    # ((label x, label y), (leader target x, leader target y)) in the
    # 1800 x 1250 PyMOL panel coordinate system.
    "5Y2O": (
        ((1300, 820), (570, 330)),
        ((330, 260), (1190, 475)),
        ((1040, 780), (900, 900)),
    ),
    "6VGL": (
        ((1080, 900), (980, 1080)),
        ((625, 170), (1080, 150)),
        ((585, 720), (700, 690)),
    ),
    "6VNK": (
        ((300, 905), (470, 875)),
        ((850, 300), (1040, 225)),
        ((1150, 430), (1390, 690)),
    ),
    "6WTN": (
        ((360, 1040), (600, 845)),
        ((690, 300), (820, 220)),
        ((1230, 630), (1320, 610)),
    ),
}
AA3_TO_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


def _load_geometry_helpers() -> Any:
    """Load the shared PDB parser and frozen residue templates."""
    path = Path(__file__).with_name("render_figure8_residue_attribution_pocket_views.py")
    spec = importlib.util.spec_from_file_location("figure8_geometry_helpers", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load geometry helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEOMETRY = _load_geometry_helpers()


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


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    )
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default(size=size)


def _residue_label(resname: str, resseq: int, chain: str) -> str:
    normalized = str(resname).strip().upper()
    if len(normalized) != 3:
        normalized = normalized[:3] or "RES"
    return f"{normalized}{int(resseq)}({chain})"


def _compact_residue_label(resname: str, aa: str, resseq: int) -> str:
    normalized = str(resname).strip().upper()
    one_letter = str(aa).strip().upper()
    if len(one_letter) != 1 or not one_letter.isalpha():
        one_letter = AA3_TO_1.get(normalized[:3], normalized[:1] or "X")
    return f"{one_letter}{int(resseq)}"


def _residue_sidechain_anchor(residue: list[dict[str, Any]]) -> np.ndarray:
    """Return a stable label anchor at the side-chain heavy-atom centroid."""
    backbone_names = {"N", "CA", "C", "O", "OXT"}
    sidechain = [
        atom
        for atom in residue
        if str(atom["name"]).upper() not in backbone_names
        and str(atom["element"]).upper() != "H"
    ]
    anchor_atoms = sidechain or [
        atom for atom in residue if str(atom["name"]).upper() == "CA"
    ]
    if not anchor_atoms:
        anchor_atoms = residue
    if not anchor_atoms:
        raise ValueError("cannot anchor a label to an empty residue")
    return np.mean([atom["coord"] for atom in anchor_atoms], axis=0)


def _closest_heavy_atom_pair(
    residue: list[dict[str, Any]],
    ligand: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return the nearest residue-ligand heavy-atom pair from PDB coordinates."""
    residue_heavy = [
        atom for atom in residue if str(atom["element"]).strip().upper() != "H"
    ]
    ligand_heavy = [
        atom for atom in ligand if str(atom["element"]).strip().upper() != "H"
    ]
    if not residue_heavy or not ligand_heavy:
        raise ValueError("nearest heavy-atom distance requires heavy atoms in both groups")
    closest: tuple[float, dict[str, Any], dict[str, Any]] | None = None
    for residue_atom in residue_heavy:
        for ligand_atom in ligand_heavy:
            distance = float(np.linalg.norm(residue_atom["coord"] - ligand_atom["coord"]))
            candidate = (distance, residue_atom, ligand_atom)
            if closest is None or candidate[0] < closest[0]:
                closest = candidate
    assert closest is not None
    distance, residue_atom, ligand_atom = closest
    return {
        "distance_angstrom": distance,
        "residue_atom_name": str(residue_atom["name"]).strip(),
        "residue_atom_serial": int(residue_atom["serial"]),
        "residue_atom_element": str(residue_atom["element"]).strip().upper(),
        "ligand_atom_name": str(ligand_atom["name"]).strip(),
        "ligand_atom_serial": int(ligand_atom["serial"]),
        "ligand_atom_element": str(ligand_atom["element"]).strip().upper(),
    }


def _pml_quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _pml_path(path: Path) -> str:
    return _pml_quote(str(path.resolve()))


def _residue_bonds(atom_items: list[dict[str, Any]], resname: str) -> set[tuple[int, int]]:
    by_name = {str(atom["name"]).upper(): atom for atom in atom_items}
    template = GEOMETRY.RESIDUE_BOND_TEMPLATES.get(str(resname).upper(), ())
    bonds: set[tuple[int, int]] = set()
    for first_name, second_name in template:
        if first_name in by_name and second_name in by_name:
            bonds.add(
                tuple(sorted((by_name[first_name]["serial"], by_name[second_name]["serial"])))
            )
    return bonds


def _graph_components(atom_items: list[dict[str, Any]], bonds: set[tuple[int, int]]) -> list[int]:
    adjacency = {int(atom["serial"]): set() for atom in atom_items}
    for first, second in bonds:
        if first in adjacency and second in adjacency:
            adjacency[first].add(second)
            adjacency[second].add(first)
    components: list[int] = []
    while adjacency:
        seed = next(iter(adjacency))
        stack = [seed]
        seen = {seed}
        while stack:
            current = stack.pop()
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        components.append(len(seen))
        for serial in seen:
            adjacency.pop(serial, None)
    return sorted(components, reverse=True)


def _bond_diagnostics(
    atom_by_serial: dict[int, dict[str, Any]], bonds: set[tuple[int, int]]
) -> tuple[int, float | None, float | None]:
    invalid = 0
    lengths: list[float] = []
    for first_serial, second_serial in bonds:
        first = atom_by_serial.get(first_serial)
        second = atom_by_serial.get(second_serial)
        if first is None or second is None:
            invalid += 1
            continue
        distance = float(np.linalg.norm(first["coord"] - second["coord"]))
        lengths.append(distance)
        radii = GEOMETRY.COVALENT_RADII.get(first["element"], 0.77) + GEOMETRY.COVALENT_RADII.get(
            second["element"], 0.77
        )
        if not (0.70 * radii <= distance <= 1.35 * radii):
            invalid += 1
    return invalid, (min(lengths) if lengths else None), (max(lengths) if lengths else None)


def _select_attribution_rows(attribution: pd.DataFrame, case_id: str, top_k: int) -> pd.DataFrame:
    selected = attribution.loc[
        (attribution["case_id"].astype(str) == case_id)
        & (pd.to_numeric(attribution["contact_label"], errors="coerce") > 0)
        & (pd.to_numeric(attribution["attribution_score"], errors="coerce") > 0)
    ].copy()
    selected["attribution_score"] = pd.to_numeric(selected["attribution_score"], errors="coerce")
    selected = selected.dropna(subset=["attribution_score"])
    return (
        selected.sort_values("attribution_score", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )


def _surface_alignment_row(
    rank: int,
    min_ligand_distance_angstrom: float,
    *,
    residue_present: bool = True,
) -> dict[str, Any]:
    """Describe why a residue is included in the displayed surface domain."""
    in_pocket_core = min_ligand_distance_angstrom <= POCKET_SURFACE_CUTOFF
    in_attribution_shell = (
        rank <= DIRECT_RESIDUE_LABEL_COUNT
        and min_ligand_distance_angstrom <= ATTRIBUTION_SURFACE_SHELL_CUTOFF
    )
    included = residue_present and (in_pocket_core or in_attribution_shell)
    if not residue_present:
        reason = "residue_missing"
    elif in_pocket_core:
        reason = "ligand_centered_pocket_core"
    elif in_attribution_shell:
        reason = "attribution_ligand_facing_shell"
    else:
        reason = "outside_displayed_surface"
    return {
        "surface_alignment_required": rank <= DIRECT_RESIDUE_LABEL_COUNT,
        "included_in_displayed_surface": included,
        "represented_in_displayed_surface": included,
        "surface_inclusion_reason": reason,
    }


def geometry_audit(
    case: pd.Series, selected: pd.DataFrame, project_root: Path, contact_cutoff: float
) -> dict[str, Any]:
    structure_path = (project_root / str(case["structure_path"])).resolve()
    atoms, explicit_bonds = GEOMETRY.parse_pdb(structure_path)
    chain = str(case["protein_chain"]).strip() or "A"
    ligand_chain = str(case["ligand_chain"]).strip() or chain
    ligand = GEOMETRY.group_atoms(
        atoms, ligand_chain, int(case["ligand_resseq"]), str(case["ligand_resname"])
    )
    ligand_serials = {int(atom["serial"]) for atom in ligand}
    ligand_bonds = {bond for bond in explicit_bonds if set(bond).issubset(ligand_serials)}
    atom_by_serial = {int(atom["serial"]): atom for atom in atoms.values()}
    ligand_invalid, ligand_min_bond, ligand_max_bond = _bond_diagnostics(
        atom_by_serial, ligand_bonds
    )
    highlighted_atoms = 0
    highlighted_bonds = 0
    invalid_residue_bonds = 0
    disconnected_residues = 0
    severe_clashes = 0
    minimum_distance = float("inf")
    cross_group_bonds = 0
    residue_rows: list[dict[str, Any]] = []
    for rank, row in enumerate(selected.itertuples(index=False), start=1):
        resseq = int(getattr(row, "resseq"))
        aa = str(getattr(row, "aa"))
        residue = GEOMETRY.residue_atoms(atoms, chain, resseq)
        residue_serials = {int(atom["serial"]) for atom in residue}
        residue_name = str(residue[0]["resname"]) if residue else aa
        bonds = _residue_bonds(residue, residue_name)
        invalid, min_bond, max_bond = _bond_diagnostics(
            {int(atom["serial"]): atom for atom in residue}, bonds
        )
        components = _graph_components(residue, bonds)
        closest_heavy_pair = _closest_heavy_atom_pair(residue, ligand)
        residue_min_distance = float(closest_heavy_pair["distance_angstrom"])
        residue_severe = 0
        for atom in residue:
            element_radius = VDW_RADII.get(str(atom["element"]).upper(), 1.70)
            for ligand_atom in ligand:
                distance = float(np.linalg.norm(atom["coord"] - ligand_atom["coord"]))
                ligand_radius = VDW_RADII.get(str(ligand_atom["element"]).upper(), 1.70)
                if distance < 0.75 * (element_radius + ligand_radius):
                    residue_severe += 1
        highlighted_atoms += len(residue)
        highlighted_bonds += len(bonds)
        invalid_residue_bonds += invalid
        disconnected_residues += int(len(components) != 1)
        severe_clashes += residue_severe
        minimum_distance = min(minimum_distance, residue_min_distance)
        for bond in explicit_bonds:
            if (bond[0] in residue_serials and bond[1] in ligand_serials) or (
                bond[1] in residue_serials and bond[0] in ligand_serials
            ):
                cross_group_bonds += 1
        residue_rows.append(
            {
                "case_id": str(case["case_id"]),
                "pdb_id": str(case["pdb_id"]).upper(),
                "panel": PANEL_LABELS[str(case["case_id"])],
                "rank": rank,
                "aa": aa,
                "resseq": resseq,
                "atom_count": len(residue),
                "bond_count": len(bonds),
                "graph_components": len(components),
                "graph_component_sizes": ";".join(map(str, components)),
                "invalid_bond_count": invalid,
                "min_bond_length_angstrom": min_bond,
                "max_bond_length_angstrom": max_bond,
                "min_ligand_distance_angstrom": residue_min_distance,
                **closest_heavy_pair,
                "severe_clash_count": residue_severe,
                **_surface_alignment_row(
                    rank,
                    residue_min_distance,
                    residue_present=bool(residue),
                ),
            }
        )
    if not np.isfinite(minimum_distance):
        minimum_distance = None
    alignment_required_rows = [
        row for row in residue_rows if bool(row["surface_alignment_required"])
    ]
    alignment_missing_count = sum(
        not bool(row["represented_in_displayed_surface"])
        for row in alignment_required_rows
    )
    return {
        "case_id": str(case["case_id"]),
        "pdb_id": str(case["pdb_id"]).upper(),
        "panel": PANEL_LABELS[str(case["case_id"])],
        "ligand_atom_count": len(ligand),
        "ligand_explicit_bond_count": len(ligand_bonds),
        "ligand_invalid_bond_count": ligand_invalid,
        "ligand_min_bond_length_angstrom": ligand_min_bond,
        "ligand_max_bond_length_angstrom": ligand_max_bond,
        "highlighted_residue_count": len(selected),
        "highlighted_atom_count": highlighted_atoms,
        "highlighted_bond_count": highlighted_bonds,
        "invalid_residue_bond_count": invalid_residue_bonds,
        "disconnected_residue_count": disconnected_residues,
        "cross_group_bond_count": cross_group_bonds,
        "min_highlighted_residue_ligand_distance_angstrom": minimum_distance,
        "severe_clash_count": severe_clashes,
        "residue_graphs_connected": disconnected_residues == 0,
        "surface_alignment_required_residue_count": len(alignment_required_rows),
        "surface_alignment_missing_residue_count": alignment_missing_count,
        "surface_attribution_alignment_pass": alignment_missing_count == 0,
        "ligand_graph_uses_explicit_conect": bool(ligand_bonds),
        "coordinate_geometry_conclusion": (
            "no severe residue-ligand clash and all highlighted residue graphs connected"
            if severe_clashes == 0 and disconnected_residues == 0 and invalid_residue_bonds == 0
            else "review required"
        ),
        "projection_overlap_not_used_for_geometry": True,
        "per_residue": residue_rows,
    }


def _pml_for_case(
    case: pd.Series,
    selected: pd.DataFrame,
    project_root: Path,
    panel_png: Path,
    panel_pse: Path,
    panel_pml: Path,
    rotate: tuple[float, float, float],
    contact_cutoff: float,
    protein_context_radius: float,
    zoom_buffer: float = 1.35,
) -> None:
    structure_path = (project_root / str(case["structure_path"])).resolve()
    chain = str(case["protein_chain"]).strip() or "A"
    ligand_chain = str(case["ligand_chain"]).strip() or chain
    ligand_resname = str(case["ligand_resname"]).strip().upper()
    ligand_resseq = int(case["ligand_resseq"])
    structure_atoms, _ = GEOMETRY.parse_pdb(structure_path)
    ligand_atoms = GEOMETRY.group_atoms(
        structure_atoms,
        ligand_chain,
        ligand_resseq,
        ligand_resname,
    )
    ligand_sel = f"chain {ligand_chain} and resi {ligand_resseq} and resn {ligand_resname}"
    lines = [
        "reinitialize",
        "set retain_order, 1",
        "set defer_builds_mode, 3",
        "set orthoscopic, on",
        "set ray_trace_mode, 0",
        "set ray_shadows, 0",
        "set antialias, 2",
        "set ambient, 0.42",
        "set direct, 0.55",
        "set specular, 0.18",
        "set shininess, 24",
        "set ray_opaque_background, on",
        "bg_color white",
        f"load {_pml_path(structure_path)}, complex",
        f"select ligand, {ligand_sel}",
        "remove solvent",
        "hide everything, complex",
        (
            "select protein_context, "
            f"chain {chain} and polymer.protein and "
            f"byres (ligand around {protein_context_radius:.1f})"
        ),
        "show cartoon, protein_context",
        "color gray72, protein_context",
        "set cartoon_transparency, 0.22, protein_context",
        "set cartoon_fancy_helices, 1",
        "set cartoon_sampling, 14",
        "set cartoon_tube_cap, 1",
        "set two_sided_lighting, on",
        "set depth_cue, 0",
        "set ambient_occlusion_mode, 0",
        f"select pocket_core, protein_context within {POCKET_SURFACE_CUTOFF:.1f} of ligand",
        "set_color ligand_teal, [0.000, 0.790, 0.820]",
        "show sticks, ligand",
        "color ligand_teal, ligand",
        "set stick_radius, 0.180, ligand",
        "set stick_quality, 15",
    ]
    # Include the surface in the camera target so the pocket fills the panel
    # while the full-chain cartoon remains visible around it.
    focus_terms = ["ligand", "pocket_core"]
    palette = [
        (0.58, 0.05, 0.02),
        (0.76, 0.16, 0.05),
        (0.90, 0.31, 0.12),
        (0.95, 0.45, 0.20),
        (0.96, 0.56, 0.30),
        (0.97, 0.65, 0.40),
    ]
    for rank, row in enumerate(selected.itertuples(index=False), start=1):
        resseq = int(getattr(row, "resseq"))
        selection_name = f"attr_{rank}"
        color_name = f"attr_color_{rank}"
        rgb = palette[min(rank - 1, len(palette) - 1)]
        lines.extend(
            [
                f"select {selection_name}, chain {chain} and resi {resseq}",
                f"set_color {color_name}, [{rgb[0]:.3f}, {rgb[1]:.3f}, {rgb[2]:.3f}]",
                f"show sticks, {selection_name}",
                f"color {color_name}, {selection_name}",
                f"set stick_radius, {0.125 if rank <= 4 else 0.095:.3f}, {selection_name}",
                f"set stick_transparency, {0.0 if rank <= 4 else 0.14:.2f}, {selection_name}",
            ]
        )
        if rank <= DIRECT_RESIDUE_LABEL_COUNT:
            residue = GEOMETRY.residue_atoms(structure_atoms, chain, resseq)
            if not residue:
                raise ValueError(f"residue missing for label residue {chain}:{resseq}")
            closest_heavy_pair = _closest_heavy_atom_pair(residue, ligand_atoms)
            anchor_coord = _residue_sidechain_anchor(residue)
            anchor_name = f"label_anchor_{rank}"
            anchor_color = CALLOUT_ANCHOR_COLORS[rank - 1]
            anchor_color_name = f"label_anchor_color_{rank}"
            lines.extend(
                [
                    (
                        f"pseudoatom {anchor_name}, pos=[{anchor_coord[0]:.3f}, "
                        f"{anchor_coord[1]:.3f}, {anchor_coord[2]:.3f}]"
                    ),
                    f"hide everything, {anchor_name}",
                    (
                        f"set_color {anchor_color_name}, [{anchor_color[0]:.3f}, "
                        f"{anchor_color[1]:.3f}, {anchor_color[2]:.3f}]"
                    ),
                    f"label {anchor_name}, {_pml_quote('+')}",
                    f"set label_color, {anchor_color_name}, {anchor_name}",
                    f"set label_size, 12, {anchor_name}",
                    f"set label_outline_width, 0, {anchor_name}",
                    (
                        f"select distance_residue_atom_{rank}, complex and "
                        f"id {closest_heavy_pair['residue_atom_serial']}"
                    ),
                    (
                        f"select distance_ligand_atom_{rank}, ligand and "
                        f"id {closest_heavy_pair['ligand_atom_serial']}"
                    ),
                    (
                        f"distance nearest_heavy_distance_{rank}, "
                        f"distance_residue_atom_{rank}, distance_ligand_atom_{rank}"
                    ),
                    f"hide labels, nearest_heavy_distance_{rank}",
                ]
            )
    attribution_terms = " or ".join(
        f"attr_{rank}"
        for rank in range(1, min(len(selected), DIRECT_RESIDUE_LABEL_COUNT) + 1)
    )
    ramp_range = ", ".join(f"{value:.2f}" for value in ATTRIBUTION_RAMP_RANGE)
    lines.extend(
        [
            f"select attributed_surface_residues, {attribution_terms}",
            (
                "select attributed_surface_shell, "
                f"({attribution_terms}) within {ATTRIBUTION_SURFACE_SHELL_CUTOFF:.1f} of ligand"
            ),
            "select pocket_surface, pocket_core or attributed_surface_shell",
            "create pocket_surface_obj, pocket_surface",
            "hide everything, pocket_surface_obj",
            "show surface, pocket_surface_obj",
            "color gray85, pocket_surface_obj",
            "set transparency, 0.50, pocket_surface_obj",
            "set surface_quality, 1, pocket_surface_obj",
            f"create attribution_sources, {attribution_terms}",
            "hide everything, attribution_sources",
            "set_color attribution_pale, [0.985, 0.820, 0.660]",
            "set_color pocket_neutral, [0.900, 0.910, 0.920]",
            (
                "ramp_new attribution_ramp, attribution_sources, "
                f"[{ramp_range}], [atomic, atomic, attribution_pale, pocket_neutral]"
            ),
            "set surface_color, attribution_ramp, pocket_surface_obj",
            "recolor pocket_surface_obj",
            "rebuild pocket_surface_obj",
            "disable attribution_ramp",
            "set_color distance_gray, [0.230, 0.250, 0.270]",
            "set dash_color, distance_gray",
            "set dash_gap, 0.22",
            "set dash_length, 0.14",
            "set dash_radius, 0.032",
            "set dash_transparency, 0.08",
            "set cartoon_color, gray72, protein_context",
            f"select focus, {' or '.join(focus_terms)}",
            "orient focus",
            f"zoom focus, {zoom_buffer:.2f}",
            f"turn x, {rotate[0]:.2f}",
            f"turn y, {rotate[1]:.2f}",
            f"turn z, {rotate[2]:.2f}",
            "refresh",
            # PyMOL appends .png itself; passing an existing .png path causes
            # the headless renderer to write a quoted .png.png path.
            f"png {str(panel_png.with_suffix('').resolve())}, {RAY_WIDTH}, {RAY_HEIGHT}, 1, ray=1",
            f"save {_pml_path(panel_pse)}, complex",
            "quit",
        ]
    )
    panel_pml.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _top_residue_labels(
    case: pd.Series,
    selected: pd.DataFrame,
    project_root: Path,
    limit: int = DIRECT_RESIDUE_LABEL_COUNT,
    *,
    compact: bool,
) -> list[str]:
    structure_path = (project_root / str(case["structure_path"])).resolve()
    chain = str(case["protein_chain"]).strip() or "A"
    ligand_chain = str(case["ligand_chain"]).strip() or chain
    atoms, _ = GEOMETRY.parse_pdb(structure_path)
    ligand = GEOMETRY.group_atoms(
        atoms,
        ligand_chain,
        int(case["ligand_resseq"]),
        str(case["ligand_resname"]),
    )
    labels: list[str] = []
    for row in selected.head(limit).itertuples(index=False):
        resseq = int(getattr(row, "resseq"))
        aa = str(getattr(row, "aa", ""))
        residue = GEOMETRY.residue_atoms(atoms, chain, resseq)
        if residue:
            resname = str(residue[0]["resname"])
        else:
            resname = str(getattr(row, "aa", "RES"))
        closest_heavy_pair = _closest_heavy_atom_pair(residue, ligand)
        distance_text = f"{closest_heavy_pair['distance_angstrom']:.2f} Å"
        if compact:
            labels.append(f"{_compact_residue_label(resname, aa, resseq)}  {distance_text}")
        else:
            labels.append(f"{_residue_label(resname, resseq, chain)}  {distance_text}")
    return labels


def _draw_residue_callout(
    draw: ImageDraw.ImageDraw,
    label: str,
    layout: tuple[tuple[int, int], tuple[int, int]],
    panel_origin: tuple[int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    label_position, target_position = layout
    left = panel_origin[0] + label_position[0]
    upper = panel_origin[1] + label_position[1]
    target = (panel_origin[0] + target_position[0], panel_origin[1] + target_position[1])
    bbox = draw.textbbox((left, upper), label, font=font, stroke_width=1)
    padding_x, padding_y = 16, 7
    box = (
        bbox[0] - padding_x,
        bbox[1] - padding_y,
        bbox[2] + padding_x,
        bbox[3] + padding_y,
    )
    center = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
    dx, dy = target[0] - center[0], target[1] - center[1]
    scale_x = (box[2] - box[0]) / (2.0 * abs(dx)) if dx else float("inf")
    scale_y = (box[3] - box[1]) / (2.0 * abs(dy)) if dy else float("inf")
    scale = min(scale_x, scale_y)
    start = (center[0] + dx * scale, center[1] + dy * scale)
    draw.line((start, target), fill="#303030", width=4)
    radius = 7
    draw.ellipse(
        (target[0] - radius, target[1] - radius, target[0] + radius, target[1] + radius),
        fill="#303030",
    )
    draw.rounded_rectangle(box, radius=9, fill="#FFFFFF", outline="#303030", width=3)
    draw.text(
        (left, upper),
        label,
        fill="#111111",
        font=font,
        stroke_width=1,
        stroke_fill="white",
    )


def _detect_projected_callout_anchors(image: Image.Image) -> list[tuple[int, int]]:
    """Locate the three color-coded PyMOL labels at projected residue centroids."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
    red = pixels[:, :, 0]
    green = pixels[:, :, 1]
    blue = pixels[:, :, 2]
    magenta_mask = (
        (red > 150)
        & (blue > 150)
        & (np.abs(red - blue) < 45)
        & (red - green > 25)
        & (blue - green > 25)
    )
    masks = (
        magenta_mask,
        (green > 140) & (green - red > 25) & (green - blue > 25),
        (blue > 130) & (blue - green > 40) & ~magenta_mask,
    )
    anchors: list[tuple[int, int]] = []
    for rank, mask in enumerate(masks, start=1):
        y_coords, x_coords = np.nonzero(mask)
        if len(x_coords) < 3:
            raise ValueError(f"projected callout anchor {rank} was not detected")
        anchors.append((int(np.median(x_coords)), int(np.median(y_coords))))
    return anchors


def _compose_panels(
    panel_paths: list[Path],
    output_path: Path,
    cases: pd.DataFrame,
    residue_label_map: dict[str, list[str]],
) -> list[dict[str, Any]]:
    panel_images = [Image.open(path).convert("RGB") for path in panel_paths]
    width = max(image.width for image in panel_images)
    height = max(image.height for image in panel_images)
    margin = 16
    gap = 32
    header_height = 110
    tile_height = height + header_height
    canvas = Image.new(
        "RGB", (2 * width + 2 * margin + gap, 2 * tile_height + 2 * margin + gap), "white"
    )
    draw = ImageDraw.Draw(canvas)
    panel_font = _font(56, bold=True)
    title_font = _font(52, bold=False)
    residue_font = _font(44, bold=True)
    anchor_audit: list[dict[str, Any]] = []
    for index, (image, (_, case)) in enumerate(zip(panel_images, cases.iterrows(), strict=True)):
        row, col = divmod(index, 2)
        left = margin + col * (width + gap)
        upper = margin + row * (tile_height + gap)
        canvas.paste(image, (left, upper + header_height))
        pdb_id = str(case["pdb_id"]).upper()
        panel_title = f"{case['target_name']} | {pdb_id} | {case['drug_name']}"
        draw.text(
            (left + 8, upper + 10),
            PANEL_LABELS[str(case["case_id"])],
            fill="#111111",
            font=panel_font,
        )
        bbox = draw.textbbox((0, 0), panel_title, font=title_font)
        draw.text(
            (left + width / 2 - (bbox[2] - bbox[0]) / 2, upper + 11),
            panel_title,
            fill="#111111",
            font=title_font,
        )
        layout = PANEL_CALLOUT_LAYOUT.get(pdb_id)
        labels = residue_label_map[str(case["case_id"])]
        if layout is None or len(layout) < len(labels):
            raise ValueError(f"missing residue label layout for {pdb_id}")
        projected_anchors = _detect_projected_callout_anchors(image)
        panel_origin = (left, upper + header_height)
        for rank, (label, callout_layout, target) in enumerate(
            zip(labels, layout, projected_anchors, strict=True), start=1
        ):
            _draw_residue_callout(
                draw,
                label,
                (callout_layout[0], target),
                panel_origin,
                residue_font,
            )
            anchor_audit.append(
                {
                    "panel": PANEL_LABELS[str(case["case_id"])],
                    "case_id": str(case["case_id"]),
                    "pdb_id": pdb_id,
                    "rank": rank,
                    "label": label,
                    "projected_anchor_x_px": target[0],
                    "projected_anchor_y_px": target[1],
                    "anchor_source": "pymol_sidechain_heavy_atom_centroid_projection",
                }
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, dpi=(600, 600))
    canvas.save(output_path.with_suffix(".tiff"), compression="tiff_lzw", dpi=(600, 600))
    return anchor_audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Figure 8 with headless PyMOL")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--attribution-csv", type=Path, required=True)
    parser.add_argument("--cases-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pymol-bin", type=Path, default=None)
    parser.add_argument("--method", default="integrated_gradients")
    parser.add_argument("--top-contact-residues", type=int, default=DEFAULT_TOP_CONTACT_RESIDUES)
    parser.add_argument("--contact-cutoff", type=float, default=5.0)
    parser.add_argument(
        "--protein-context-radius",
        type=float,
        default=DEFAULT_PROTEIN_CONTEXT_RADIUS,
        help="Render only protein residues within this radius of the ligand.",
    )
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    panel_dir = output_dir / "pymol_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    pymol_bin = args.pymol_bin or Path(shutil.which("pymol") or "pymol")
    if not pymol_bin.exists() and shutil.which(str(pymol_bin)) is None:
        raise FileNotFoundError("PyMOL executable not found; pass --pymol-bin /path/to/pymol")
    attribution = pd.read_csv(args.attribution_csv)
    attribution = attribution.loc[attribution["method"].astype(str) == args.method].copy()
    cases = pd.read_csv(args.cases_csv)
    cases = cases.loc[cases["case_id"].astype(str).isin(EXPECTED_CASES)].copy()
    cases["_order"] = cases["case_id"].map(
        {case_id: index for index, case_id in enumerate(EXPECTED_CASES)}
    )
    cases = cases.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
    if list(cases["case_id"].astype(str)) != list(EXPECTED_CASES):
        raise ValueError("cases CSV must contain the four fixed Figure 8 cases")
    if set(EXPECTED_CASES) - set(attribution["case_id"].astype(str)):
        raise ValueError("attribution CSV is missing one or more Figure 8 cases")

    # Explicit, deterministic camera offsets.  PyMOL's orient() establishes the
    # ligand-centered frame; these small rotations expose the pocket without
    # relying on a 2-D line projection or hand-drawn bond geometry.
    rotations = {
        "5Y2O": (18.0, -28.0, 10.0),
        "6VGL": (34.0, 22.0, -16.0),
        "6VNK": (28.0, 16.0, 12.0),
        "6WTN": (24.0, -18.0, -10.0),
    }
    panel_paths: list[Path] = []
    audit_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    residue_label_map: dict[str, list[str]] = {}
    full_residue_label_map: dict[str, list[str]] = {}
    for _, case in cases.iterrows():
        case_id = str(case["case_id"])
        selected = _select_attribution_rows(attribution, case_id, int(args.top_contact_residues))
        if selected.empty:
            raise ValueError(f"no positive contact attribution rows for {case_id}")
        residue_label_map[case_id] = _top_residue_labels(
            case, selected, project_root, compact=False
        )
        full_residue_label_map[case_id] = _top_residue_labels(
            case, selected, project_root, compact=False
        )
        panel = PANEL_LABELS[case_id]
        pdb_id = str(case["pdb_id"]).upper()
        panel_png = panel_dir / f"panel_{panel}_{pdb_id}.png"
        panel_pse = panel_dir / f"panel_{panel}_{pdb_id}.pse"
        panel_pml = panel_dir / f"panel_{panel}_{pdb_id}.pml"
        _pml_for_case(
            case,
            selected,
            project_root,
            panel_png,
            panel_pse,
            panel_pml,
            rotations.get(pdb_id, (20.0, 0.0, 0.0)),
            float(args.contact_cutoff),
            float(args.protein_context_radius),
        )
        subprocess.run(
            [str(pymol_bin), "-cq", str(panel_pml)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if not panel_png.exists():
            raise RuntimeError(f"PyMOL did not create {panel_png}")
        panel_paths.append(panel_png)
        audit = geometry_audit(case, selected, project_root, float(args.contact_cutoff))
        audit_rows.append({key: value for key, value in audit.items() if key != "per_residue"})
        for rank, row in enumerate(selected.itertuples(index=False), start=1):
            source_rows.append(
                {
                    "panel": panel,
                    "case_id": case_id,
                    "drug_name": str(case["drug_name"]),
                    "target_name": str(case["target_name"]),
                    "pdb_id": pdb_id,
                    "method": args.method,
                    "rank": rank,
                    "chain_id": str(case["protein_chain"]),
                    "resseq": int(getattr(row, "resseq")),
                    "aa": str(getattr(row, "aa")),
                    "attribution_score": float(getattr(row, "attribution_score")),
                    "min_ligand_distance_angstrom": float(getattr(row, "min_ligand_distance")),
                    "contact_label": int(getattr(row, "contact_label")),
                }
            )
        write_json(panel_dir / f"panel_{panel}_{pdb_id}_geometry_audit.json", audit)

    composite = output_dir / "figure8_residue_attribution_pymol.png"
    callout_anchor_audit = _compose_panels(
        panel_paths,
        composite,
        cases,
        residue_label_map,
    )
    callout_anchor_audit_path = output_dir / "figure8_callout_anchor_audit.csv"
    pd.DataFrame(callout_anchor_audit).to_csv(callout_anchor_audit_path, index=False)
    audit_path = output_dir / "figure8_geometry_audit.csv"
    pd.DataFrame(audit_rows).to_csv(audit_path, index=False)
    residue_audit_path = output_dir / "figure8_geometry_audit_per_residue.csv"
    residue_audit_rows = []
    for _, case in cases.iterrows():
        selected = _select_attribution_rows(
            attribution, str(case["case_id"]), int(args.top_contact_residues)
        )
        residue_audit_rows.extend(
            geometry_audit(case, selected, project_root, float(args.contact_cutoff))["per_residue"]
        )
    pd.DataFrame(residue_audit_rows).to_csv(residue_audit_path, index=False)
    distance_audit_path = output_dir / "figure8_nearest_heavy_atom_distance_audit.csv"
    distance_audit = pd.DataFrame(residue_audit_rows)
    distance_audit = distance_audit.loc[
        distance_audit["rank"] <= DIRECT_RESIDUE_LABEL_COUNT,
        [
            "panel",
            "case_id",
            "pdb_id",
            "rank",
            "aa",
            "resseq",
            "residue_atom_name",
            "residue_atom_serial",
            "residue_atom_element",
            "ligand_atom_name",
            "ligand_atom_serial",
            "ligand_atom_element",
            "distance_angstrom",
        ],
    ]
    distance_audit["measurement_definition"] = "nearest_residue_ligand_heavy_atom_pair"
    distance_audit["interaction_type_inferred"] = False
    distance_audit.to_csv(distance_audit_path, index=False)
    surface_alignment_path = output_dir / "figure8_surface_residue_alignment_audit.csv"
    surface_alignment = pd.DataFrame(residue_audit_rows)
    surface_alignment = surface_alignment.loc[
        surface_alignment["surface_alignment_required"].astype(bool),
        [
            "panel",
            "case_id",
            "pdb_id",
            "rank",
            "aa",
            "resseq",
            "min_ligand_distance_angstrom",
            "included_in_displayed_surface",
            "represented_in_displayed_surface",
            "surface_inclusion_reason",
        ],
    ]
    surface_alignment.to_csv(surface_alignment_path, index=False)
    source_path = output_dir / "figure8_residue_attribution_source_data.csv"
    pd.DataFrame(source_rows).to_csv(source_path, index=False)
    pymol_version = subprocess.run(
        [str(pymol_bin), "--version"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ).stdout.strip()
    caption = (
        "# Figure 8 | Residue-attribution structural audit (PyMOL)\n\n"
        "Representative crystallographic pocket views rendered with headless PyMOL. "
        "Teal sticks denote the co-crystal ligand; orange-to-red sticks denote the "
        "top positive integrated-gradients contact-attribution residues. The single continuous "
        "pocket surface is the union of a compact ligand-centered core and the ligand-facing "
        "surface atoms of the three labeled attribution residues. It is colored by a proximity "
        "ramp from those "
        "highlighted residues: the "
        "nearest surface regions inherit the residue attribution colors and fade through pale "
        "orange to neutral gray with increasing distance. The three highest-scoring contact "
        "residues are annotated with callouts whose endpoints are projected directly from each "
        "residue's side-chain heavy-atom centroid, using three-letter residue names and chain "
        "identifiers and nearest heavy-atom distances in Å. Thin dark-gray dashed lines connect "
        "the exact residue and ligand atom pair used for each measurement. Distances are purely "
        "geometric and are not automatically interpreted as hydrogen bonds or other interaction "
        "types. "
        "The pale gray cartoon shows local protein context around the ligand and the translucent "
        "surface marks local spatial context rather than a physical energy field. "
        "Complete residue atom sets and PyMOL's native depth buffer are used; no bonds are "
        "inferred from cropped ligand-facing atoms. "
        "The coordinate audit reports residue connectivity, explicit ligand CONECT bonds, "
        "bond-length checks and severe residue-ligand clashes. These panels show spatial "
        "proximity in crystallographic complexes and do not report docking scores or establish "
        "binding-site identification, docking correctness, biochemical binding or efficacy."
    )
    (output_dir / "figure8_residue_attribution_pymol_caption.md").write_text(
        caption + "\n", encoding="utf-8"
    )
    manifest = {
        "schema_version": 14,
        "figure_id": "figure8_residue_attribution_pymol",
        "protocol_id": PROTOCOL_ID,
        "backend": "PyMOL-ray-tracer",
        "method": args.method,
        "contact_cutoff_angstrom": float(args.contact_cutoff),
        "pocket_surface_cutoff_angstrom": POCKET_SURFACE_CUTOFF,
        "attribution_surface_shell_cutoff_angstrom": ATTRIBUTION_SURFACE_SHELL_CUTOFF,
        "attribution_ramp_range_angstrom": list(ATTRIBUTION_RAMP_RANGE),
        "protein_context_radius_angstrom": float(args.protein_context_radius),
        "top_contact_residues_per_panel": int(args.top_contact_residues),
        "direct_residue_label_count": DIRECT_RESIDUE_LABEL_COUNT,
        "pymol_in_scene_residue_label_count": PYMOL_IN_SCENE_RESIDUE_LABEL_COUNT,
        "in_panel_callout_labels": residue_label_map,
        "full_residue_labels": full_residue_label_map,
        "selected_cases": list(EXPECTED_CASES),
        "selected_pdbs": sorted(EXPECTED_PDBS),
        "pymol_binary": str(pymol_bin.resolve()),
        "pymol_binary_sha256": sha256(pymol_bin.resolve()),
        "pymol_version": pymol_version,
        "ray_size_px": [RAY_WIDTH, RAY_HEIGHT],
        "panel_images": [str(path) for path in panel_paths],
        "composite_png": str(composite),
        "composite_tiff": str(composite.with_suffix(".tiff")),
        "input_files": {
            "attribution": {
                "path": str(Path(args.attribution_csv).resolve()),
                "sha256": sha256(Path(args.attribution_csv).resolve()),
            },
            "cases": {
                "path": str(Path(args.cases_csv).resolve()),
                "sha256": sha256(Path(args.cases_csv).resolve()),
            },
        },
        "audit_files": {
            "case_level": str(audit_path),
            "per_residue": str(residue_audit_path),
            "surface_residue_alignment": str(surface_alignment_path),
            "callout_anchor_projection": str(callout_anchor_audit_path),
            "nearest_heavy_atom_distances": str(distance_audit_path),
        },
        "rendering_contract": {
            "complete_residue_atoms": True,
            "ligand_bonds_from_pdb_conect_only": True,
            "protein_context_representation": (
                f"local_translucent_cartoon_within_{float(args.protein_context_radius):.1f}_"
                "angstrom_of_ligand"
            ),
            "pocket_surface_representation": (
                "union_of_compact_ligand_centered_atom_surface_and_three_labeled_"
                "attribution_residue_ligand_facing_atom_shells"
            ),
            "depth_buffer_ray_tracing": True,
            "cropped_residue_bond_inference": False,
            "projection_overlap_as_geometry_test": False,
            "residue_label_format": "THREE_LETTER_RESNAME_RESSEQ_CHAIN_IN_PANEL",
            "full_residue_label_format": "THREE_LETTER_RESNAME_RESSEQ_CHAIN_IN_MANIFEST",
            "residue_labels_in_header": False,
            "in_panel_residue_callouts": True,
            "continuous_attribution_proximity_ramp": True,
            "attribution_surface_selection_domain_aligned": True,
            "independent_attribution_surface_objects": False,
            "pymol_3d_residue_labels": False,
            "projected_3d_callout_anchors": True,
            "residue_callout_anchor": "sidechain_heavy_atom_centroid",
            "distance_measurement": "nearest_residue_ligand_heavy_atom_pair",
            "distance_unit": "angstrom",
            "distance_interaction_type_inferred": False,
            "distance_line_count": len(EXPECTED_CASES) * DIRECT_RESIDUE_LABEL_COUNT,
            "panel_title_format": "target_name | pdb_id | drug_name",
            "no_docking": True,
            "no_md": True,
        },
        "claim_boundary": (
            "Attribution residues are shown in crystallographic pocket context; "
            "this is not a binding or pose validation."
        ),
    }
    write_json(output_dir / "figure8_residue_attribution_pymol_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
