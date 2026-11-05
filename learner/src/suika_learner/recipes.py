"""The named models of the comparison: what each recipe changes and what its runs are called.

A run is `<recipe>-s<seed>`. Recipes that share the imitation and warm-up settings share those
stages, built once per seed as `up-s<seed>`; an ablation that changes them builds its own.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

SEEDS = (0, 1, 2)
REFERENCE = "avg-r200-g4"


def _distill(rounds: int, games: int, final_fraction: str, average_decay: str) -> dict[str, str]:
    return {
        "--rounds": str(rounds),
        "--games": str(games),
        "--lr-final-fraction": final_fraction,
        "--average-decay": average_decay,
    }


def _averaged(rounds: int, games: int) -> dict[str, str]:
    return _distill(rounds, games, "0.03", "0.9")


@dataclass(frozen=True)
class Recipe:
    """The changes one named model makes to the pipeline's stages."""

    name: str
    distill: Mapping[str, str]
    # Set for a recipe whose imitation or warm-up differ, naming its own shared stages.
    upstream_variant: str = ""
    imitation: Mapping[str, str] = field(default_factory=dict)
    dropped_imitation_switches: tuple[str, ...] = ()
    added_imitation_switches: tuple[str, ...] = ()
    warm: Mapping[str, str] = field(default_factory=dict)

    def run_name(self, seed: int) -> str:
        return f"{self.name}-s{seed}"

    def upstream_name(self, seed: int) -> str:
        variant = f"-{self.upstream_variant}" if self.upstream_variant else ""
        return f"up{variant}-s{seed}"


def _ablation(variant: str, **changes) -> Recipe:
    return Recipe(f"{REFERENCE}-{variant}", _averaged(200, 4), upstream_variant=variant, **changes)


MAIN_RECIPES = (
    Recipe("base-r200-g4", _distill(200, 4, "1.0", "0.0")),
    Recipe("avg-r400-g4", _averaged(400, 4)),
    Recipe("avg-r200-g8", _averaged(200, 8)),
    Recipe("avg-r400-g8", _averaged(400, 8)),
)
ABLATIONS = (
    _ablation("no-pairwise", dropped_imitation_switches=("--pairwise", "--edge-values")),
    _ablation(
        "no-column-attn",
        dropped_imitation_switches=("--column-attn",),
        added_imitation_switches=("--rich-columns",),
    ),
    _ablation("no-raycast", added_imitation_switches=("--no-raycast",)),
    # Two changes: the warm-up starts from an untrained network, and with no imitation policy
    # worth holding on to, its pull back toward that network is switched off.
    _ablation("no-imitation", imitation={"--epochs": "0"}, warm={"--kl-weight": "0"}),
)
REFERENCE_RECIPE = Recipe(REFERENCE, _averaged(200, 4))
# Sixteen games per round, run after the five main recipes to ask whether more self-play data
# still helps past eight games; kept out of the winner choice, so the main comparison stays fixed.
EXTENSION_RECIPES = (
    Recipe("avg-r200-g16", _averaged(200, 16)),
    Recipe("avg-r400-g16", _averaged(400, 16)),
)
COMPARISON_RECIPES = (REFERENCE_RECIPE, *MAIN_RECIPES, *ABLATIONS)
RECIPES = {recipe.name: recipe for recipe in (*COMPARISON_RECIPES, *EXTENSION_RECIPES)}

# Play-time search with one ingredient removed, as extra flags of the evaluation.
SEARCH_VARIANTS = {
    "no-search": ("--top-k", "0"),
    "one-drop": ("--ply2-k", "0"),
    "at-rest": ("--no-exact-planning",),
    "no-risk": ("--risk-aversion", "0"),
    "no-prior": ("--prior-weight", "0"),
}

# Tiny settings that only prove every stage of a recipe runs; their results mean nothing.
SMOKE_PREFIX = "smoke-"
_SMOKE_TRAINING = {
    "--games": "1",
    "--steps": "8",
    "--updates-per-round": "2",
    "--eval-every": "1",
    "--eval-seeds": "2",
    "--max-drops": "20",
    "--workers": "2",
}
SMOKE_SETTINGS = {
    "imitation": {"--epochs": "1"},
    "warm": {**_SMOKE_TRAINING, "--rounds": "1"},
    "distill": {**_SMOKE_TRAINING, "--rounds": "2", "--save-every": "1"},
    "eval": {"--games": "4", "--workers": "2", "--max-drops": "30"},
}
