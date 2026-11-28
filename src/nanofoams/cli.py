"""Command-line interface: ``nanofoams <command> ...`` (or ``python -m nanofoams``)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .backends import BACKENDS, DEFAULT_BACKEND
from .config import (
    FoamConfig,
    config_to_toml,
    convert_legacy,
    load_config,
    params_to_dict,
)
from .diagnostics import check
from .directions import miller_indices, n_directions, valid_h2
from .foam import generate
from .lattice import atoms_per_cell
from .morphology import predict
from .params import ligament_diameter

# ---------------------------------------------------------------------------
# Output helpers


def _print_summary(cfg: FoamConfig, out=None) -> None:
    out = out or sys.stdout
    p = cfg.params
    m = predict(p)
    n_atoms = atoms_per_cell(p.lattice) * p.cells**3
    rows = [
        ("lattice", f"{p.lattice}, a0 = {p.lattice_parameter:g}"),
        ("box", f"{p.cells}^3 cells, L_box = {p.box_length:g} ({n_atoms:,} sites)"),
        ("period", f"{p.period_cells} cells (a = {p.period:g})"),
        ("solid fraction", f"{p.solid_fraction:g} (xi = {p.xi:.4f})"),
        ("H^2", f"{p.h2} ({p.n_directions} directions)"),
        ("waves", f"{p.effective_n_waves} ({p.waves_per_direction} per direction)"),
        ("seed", f"{p.seed}"),
        ("ligament diameter", f"{m.ligament_diameter:.4g}"),
        ("ligament spacing", f"{m.ligament_spacing:.4g}"),
        ("surface density S", f"{m.surface_density:.4g}"),
        ("genus density G_V", f"{m.genus_density:.4g}"),
    ]
    if cfg.target_ligament_diameter is not None:
        rows.insert(7, ("requested diameter", f"{cfg.target_ligament_diameter:g}"))
    width = max(len(k) for k, _ in rows)
    for key, value in rows:
        print(f"  {key:<{width}}  {value}", file=out)
    _print_diagnostics(cfg, out)


def _print_diagnostics(cfg: FoamConfig, out) -> list[str]:
    diags = [
        str(d)
        for d in check(
            cfg.params, target_ligament_diameter=cfg.target_ligament_diameter
        )
    ]
    for d in diags:
        print(f"  warning: {d}", file=out)
    return diags


# ---------------------------------------------------------------------------
# Commands


def cmd_generate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg = dataclasses.replace(
            cfg, params=dataclasses.replace(cfg.params, seed=args.seed)
        )
    p = cfg.params
    out_base = Path(args.output) if args.output else Path(args.config).with_suffix("")
    if out_base.suffix in (".data", ".dump", ".json"):
        out_base = out_base.with_suffix("")

    if not args.quiet:
        print(f"nanofoams {__version__} - generating {args.config}")
        _print_summary(cfg)

    t0 = time.perf_counter()
    foam = generate(p, backend=args.backend)
    t_field = time.perf_counter() - t0

    outputs = []
    solid_only = not args.all_atoms
    if args.format in ("data", "both"):
        path = out_base.with_suffix(".data")
        foam.write_lammps_data(path, solid_only=solid_only, masses=args.masses)
        outputs.append(str(path))
    if args.format in ("dump", "both"):
        path = out_base.with_suffix(".dump")
        foam.write_lammps_dump(path)  # every site, with its type and f
        outputs.append(str(path))
    t_total = time.perf_counter() - t0

    log = {
        "nanofoams_version": __version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": args.backend,
        "parameters": params_to_dict(p),
        "target_ligament_diameter": cfg.target_ligament_diameter,
        "derived": {
            "box_length": p.box_length,
            "period": p.period,
            "n_directions": p.n_directions,
            "effective_n_waves": p.effective_n_waves,
        },
        "morphology": foam.morphology.as_dict(),
        "result": {
            "n_sites": foam.n_atoms,
            "n_solid": int(foam.solid_mask.sum()),
            "measured_solid_fraction": foam.measured_solid_fraction,
            "seconds_field": round(t_field, 3),
            "seconds_total": round(t_total, 3),
        },
        "diagnostics": [
            str(d)
            for d in check(p, target_ligament_diameter=cfg.target_ligament_diameter)
        ],
        "outputs": outputs,
    }
    log_path = out_base.with_suffix(".json")
    log_path.write_text(json.dumps(log, indent=2) + "\n")

    if not args.quiet:
        print(
            f"  measured solid fraction  {foam.measured_solid_fraction:.4f} "
            f"({int(foam.solid_mask.sum()):,} solid atoms)"
        )
        print(f"  done in {t_total:.2f} s (field {t_field:.2f} s)")
        for path in [*outputs, str(log_path)]:
            print(f"  wrote {path}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    _print_summary(cfg)
    if args.json:
        print(json.dumps(predict(cfg.params).as_dict(), indent=2))
    return 0


def cmd_directions(args: argparse.Namespace) -> int:
    d = miller_indices(args.h2)
    print(f"H^2 = {args.h2}: {len(d)} directions (one per +/- pair)")
    if args.list:
        for row in d:
            print(" ".join(f"{int(c):3d}" for c in row))
    return 0


def cmd_suggest_h2(args: argparse.Namespace) -> int:
    period = args.period
    candidates = valid_h2(args.h2_max, args.min_directions)
    diam = np.array(
        [ligament_diameter(period, int(h), args.solid_fraction) for h in candidates]
    )
    order = np.argsort(np.abs(diam - args.ligament_diameter))[: args.n]
    print(f"{'H^2':>6} {'dirs':>5} {'diameter':>10} {'error':>8}")
    for i in order:
        h, L = int(candidates[i]), diam[i]
        err = L / args.ligament_diameter - 1
        print(f"{h:>6} {n_directions(h):>5} {L:>10.4g} {err:>+8.1%}")
    return 0


def cmd_convert_legacy(args: argparse.Namespace) -> int:
    data, notes = convert_legacy(args.input)
    header = (
        f"Converted from legacy input {Path(args.input).name} by nanofoams "
        f"{__version__}.\n" + "\n".join(f"Note: {n}" for n in notes)
    )
    text = config_to_toml(data, header=header)
    out = Path(args.output) if args.output else Path(args.input).with_suffix(".toml")
    out.write_text(text)
    print(f"wrote {out}")
    for n in notes:
        print(f"  note: {n}")
    # Report the resulting choice of H^2 right away.
    cfg = load_config(out)
    _print_summary(cfg)
    return 0


# ---------------------------------------------------------------------------
# Parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nanofoams",
        description="Periodic stochastic bicontinuous structures (Soyarslan et al.).",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser(
        "generate", help="generate a foam from a TOML config or JSON log"
    )
    g.add_argument("config")
    g.add_argument("-o", "--output", help="output base name (default: config name)")
    g.add_argument("--format", choices=["data", "dump", "both"], default="data")
    g.add_argument(
        "--all-atoms",
        action="store_true",
        help="data file with every site (type 1 solid, 2 pore) instead of solid only",
    )
    g.add_argument("--masses", type=float, nargs="+", help="mass per atom type")
    g.add_argument("--backend", choices=sorted(BACKENDS), default=DEFAULT_BACKEND)
    g.add_argument("--seed", type=int, help="override the seed of the config")
    g.add_argument("-q", "--quiet", action="store_true")
    g.set_defaults(func=cmd_generate)

    i = sub.add_parser("info", help="predicted morphology and warnings, no generation")
    i.add_argument("config")
    i.add_argument("--json", action="store_true", help="also print all predictions")
    i.set_defaults(func=cmd_info)

    d = sub.add_parser("directions", help="wave directions for a given H^2")
    d.add_argument("h2", type=int)
    d.add_argument("--list", action="store_true", help="print the Miller indices")
    d.set_defaults(func=cmd_directions)

    s = sub.add_parser("suggest-h2", help="H^2 values for a target ligament diameter")
    s.add_argument("--ligament-diameter", type=float, required=True)
    s.add_argument("--period", type=float, required=True, help="field period a")
    s.add_argument("--solid-fraction", type=float, required=True)
    s.add_argument("--min-directions", type=int, default=48)
    s.add_argument("--h2-max", type=int, default=1000)
    s.add_argument("-n", type=int, default=5, help="number of candidates")
    s.set_defaults(func=cmd_suggest_h2)

    c = sub.add_parser("convert-legacy", help="legacy positional .txt -> TOML config")
    c.add_argument("input")
    c.add_argument("-o", "--output")
    c.set_defaults(func=cmd_convert_legacy)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, TypeError, FileNotFoundError) as exc:
        print(f"nanofoams: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
