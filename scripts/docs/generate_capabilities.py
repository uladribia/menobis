"""Generate public capability and route tables from the MENoBiS capability registry.

The capability registry supplies candidate routes and argument names.
The public tables also account for the full-fit router's restrictions and
describe the sampling algorithm separately from runtime metadata.

Usage (from the repository root)::

    uv run python scripts/docs/generate_capabilities.py            # write tables
    uv run python scripts/docs/generate_capabilities.py --check    # verify no drift

``--check`` regenerates the tables in memory and fails with exit code 1 if the
committed files differ (the timestamp and git SHA lines are ignored when
comparing).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT / "docs"
GENERATED_DIR = DOCS_DIR / "_generated"
CAPABILITIES_FILE = GENERATED_DIR / "capabilities.md"
ROUTES_FILE = GENERATED_DIR / "microcanonical-routes.md"

# Make the package importable regardless of the invocation directory.
sys.path.insert(0, str(ROOT / "src"))

from menobis.capabilities import REGISTRY, ModelCapability  # noqa: E402
from menobis.models.spec import (  # noqa: E402
    Constraint,
    Ensemble,
    ModelFamily,
    Verb,
)

GENERATED_MARKER = "<!-- GENERATED FILE. DO NOT EDIT BY HAND. -->"

VERB_ORDER = [Verb.FIT, Verb.SAMPLE, Verb.FILTER]
ENSEMBLE_ORDER = [
    Ensemble.GRAND_CANONICAL,
    Ensemble.CANONICAL,
    Ensemble.MICROCANONICAL,
]
FAMILY_ORDER = [ModelFamily.ME, ModelFamily.B, ModelFamily.W]
CONSTRAINT_ORDER = [
    Constraint.STRENGTH,
    Constraint.STRENGTH_COST,
    Constraint.STRENGTH_EDGES,
    Constraint.STRENGTH_DEGREE,
    Constraint.DEGREE_EVENTS,
    Constraint.EDGES_EVENTS,
]

# Describe the implemented sampler. The Python metadata for fixed (E,T)
# still says exact_direct even when Rust runs the pair-Gibbs chain.
SAMPLE_SEMANTICS: dict[tuple[Ensemble, Constraint], str] = {
    (Ensemble.GRAND_CANONICAL, Constraint.STRENGTH): (
        "independent pairs, constraints in expectation"
    ),
    (Ensemble.GRAND_CANONICAL, Constraint.STRENGTH_COST): (
        "independent pairs, constraints in expectation"
    ),
    (Ensemble.GRAND_CANONICAL, Constraint.STRENGTH_EDGES): (
        "independent pairs, constraints in expectation"
    ),
    (Ensemble.GRAND_CANONICAL, Constraint.STRENGTH_DEGREE): (
        "independent pairs, constraints in expectation"
    ),
    (Ensemble.GRAND_CANONICAL, Constraint.DEGREE_EVENTS): (
        "independent pairs, constraints in expectation"
    ),
    (Ensemble.GRAND_CANONICAL, Constraint.EDGES_EVENTS): (
        "independent pairs, constraints in expectation"
    ),
    (Ensemble.CANONICAL, Constraint.STRENGTH): ("direct multinomial, T fixed"),
    (Ensemble.MICROCANONICAL, Constraint.STRENGTH): (
        "4-cycle MCMC, variable sweep length"
    ),
    (Ensemble.MICROCANONICAL, Constraint.STRENGTH_COST): (
        "cost-biased MCMC, variable sweep length"
    ),
    (Ensemble.MICROCANONICAL, Constraint.STRENGTH_EDGES): (
        "local moves and capped bridges"
    ),
    (Ensemble.MICROCANONICAL, Constraint.STRENGTH_DEGREE): (
        "capped first-return trace"
    ),
    (Ensemble.MICROCANONICAL, Constraint.DEGREE_EVENTS): (
        "directed switches and pair Gibbs"
    ),
    (Ensemble.MICROCANONICAL, Constraint.EDGES_EVENTS): (
        "uniform support and pair Gibbs"
    ),
}

# Exact/controlled quantities for the microcanonical route table (guide page).
MC_CONTROLLED: dict[Constraint, str] = {
    Constraint.STRENGTH: "strengths exact",
    Constraint.STRENGTH_COST: "strengths exact, cost in expectation",
    Constraint.STRENGTH_EDGES: "strengths, E exact",
    Constraint.STRENGTH_DEGREE: "strengths, degree sequences exact",
    Constraint.DEGREE_EVENTS: "degree sequences, T exact",
    Constraint.EDGES_EVENTS: "E, T exact",
}

# Registry argument names -> public API keyword names.
PUBLIC_ARG_ALIASES: dict[str, str] = {
    "observed_total_cost": "target_cost",
}


def public_arg_names(cap: ModelCapability) -> tuple[str, ...]:
    """Return required arguments using the public Python API keyword names."""
    return tuple(
        sorted(PUBLIC_ARG_ALIASES.get(arg, arg) for arg in cap.required_arguments)
    )


def git_short_sha() -> str:
    """Return the current short git SHA, or ``unknown`` when unavailable."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            cwd=ROOT,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def _check(
    verb: Verb, ensemble: Ensemble, family: ModelFamily, constraint: Constraint
) -> str:
    """Report whether the public router accepts this operation."""
    # _fit_model restricts both event-count fits to the grand canonical
    # ensemble, although the registry currently includes all six ME fits.
    if (
        verb is Verb.FIT
        and ensemble is Ensemble.CANONICAL
        and constraint in (Constraint.DEGREE_EVENTS, Constraint.EDGES_EVENTS)
    ):
        return "—"
    cap = REGISTRY.get((verb, ensemble, family, constraint))
    return "yes" if cap is not None and cap.supported else "\u2014"


def _sample_semantics(
    ensemble: Ensemble, family: ModelFamily, constraint: Constraint
) -> str:
    """Return the implemented sampling algorithm for a route, or ``n/a``."""
    cap = REGISTRY.get((Verb.SAMPLE, ensemble, family, constraint))
    if cap is None or not cap.supported:
        return "n/a"
    return SAMPLE_SEMANTICS[(ensemble, constraint)]


def _family_requires_layers(family: ModelFamily) -> bool:
    """B and W routes use a layer parameter M; ME does not."""
    return family in (ModelFamily.B, ModelFamily.W)


def _row_key(
    ensemble: Ensemble, family: ModelFamily, constraint: Constraint
) -> tuple[int, ...]:
    """Deterministic sort key: ensemble, family, constraint."""
    return (
        ENSEMBLE_ORDER.index(ensemble),
        FAMILY_ORDER.index(family),
        CONSTRAINT_ORDER.index(constraint),
    )


def generate_capabilities() -> str:
    """Render the full capability matrix Markdown table."""
    lines: list[str] = [
        GENERATED_MARKER,
        "",
        "## Supported model matrix",
        "",
        f"_Registry source SHA: `{git_short_sha()}` · generated:"
        f" {datetime.now(UTC).isoformat(timespec='seconds')}_",
        "",
        "| Ensemble | Family | Constraint | Fit | Sample | Filter | Sampling algorithm |",  # noqa: E501
        "|---|---|---|---|---|---|---|",
    ]

    cells: set[tuple[Ensemble, ModelFamily, Constraint]] = set()
    for verb, ensemble, family, constraint in REGISTRY:
        if verb is not Verb.FIT and verb is not Verb.SAMPLE and verb is not Verb.FILTER:
            continue
        if REGISTRY[(verb, ensemble, family, constraint)].supported:
            cells.add((ensemble, family, constraint))
    ordered = sorted(cells, key=lambda t: _row_key(*t))

    for ensemble, family, constraint in ordered:
        row = [
            ensemble.value,
            family.value.upper(),
            constraint.value,
            _check(Verb.FIT, ensemble, family, constraint),
            _check(Verb.SAMPLE, ensemble, family, constraint),
            _check(Verb.FILTER, ensemble, family, constraint),
            _sample_semantics(ensemble, family, constraint),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def generate_microcanonical_routes() -> str:
    """Render the microcanonical route summary table for the user guide."""
    lines: list[str] = [
        GENERATED_MARKER,
        "",
        "## Microcanonical sampling routes",
        "",
        f"_Registry source SHA: `{git_short_sha()}` · generated:"
        f" {datetime.now(UTC).isoformat(timespec='seconds')}_",
        "",
        "| Constraint | Family | Controlled quantities | Backend | Arguments | Sampling algorithm |",  # noqa: E501
        "|---|---|---|---|---|---|",
    ]

    rows: list[
        tuple[
            tuple[int, ...], tuple[Ensemble, ModelFamily, Constraint, ModelCapability]
        ]
    ] = []
    for (verb, ensemble, family, constraint), cap in REGISTRY.items():
        if verb is not Verb.SAMPLE or ensemble is not Ensemble.MICROCANONICAL:
            continue
        if not cap.supported:
            continue
        key = _row_key(ensemble, family, constraint)
        rows.append((key, (ensemble, family, constraint, cap)))
    rows.sort(key=lambda item: item[0])

    for _, (_, family, constraint, cap) in rows:
        args = ", ".join(public_arg_names(cap)) or "\u2014"
        row = [
            constraint.value,
            family.value.upper(),
            MC_CONTROLLED[constraint],
            f"`{cap.backend}`",
            args,
            SAMPLE_SEMANTICS[(Ensemble.MICROCANONICAL, constraint)],
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def write_tables() -> None:
    """Write both generated Markdown files under ``docs/_generated/``."""
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    CAPABILITIES_FILE.write_text(generate_capabilities(), encoding="utf-8")
    ROUTES_FILE.write_text(generate_microcanonical_routes(), encoding="utf-8")


def _strip_metadata(text: str) -> str:
    """Remove timestamp/SHA metadata lines so --check ignores volatile text."""
    return "\n".join(
        line
        for line in text.splitlines()
        if not line.startswith("_Registry source SHA:")
    )


def check_tables() -> bool:
    """Return True when committed tables match freshly generated ones."""
    expected = {
        CAPABILITIES_FILE.name: _strip_metadata(generate_capabilities()),
        ROUTES_FILE.name: _strip_metadata(generate_microcanonical_routes()),
    }
    ok = True
    for name, rendered in expected.items():
        path = GENERATED_DIR / name
        if not path.exists():
            print(f"missing generated file: {path}")
            ok = False
            continue
        committed = _strip_metadata(path.read_text(encoding="utf-8"))
        if committed != rendered:
            print(f"drift detected in: {path}")
            print("run `uv run python scripts/docs/generate_capabilities.py` to update")
            ok = False
    return ok


def main() -> None:
    """CLI entry point: write tables by default, verify drift with --check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify committed generated tables match the registry; exit 1 on drift",
    )
    args = parser.parse_args()
    if args.check:
        if not check_tables():
            raise SystemExit(1)
        print("capability tables are up to date")
        return
    write_tables()
    print(f"wrote {CAPABILITIES_FILE}")
    print(f"wrote {ROUTES_FILE}")


if __name__ == "__main__":
    main()
