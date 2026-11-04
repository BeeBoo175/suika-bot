"""The two checks the report's results rest on: no leakage into the test games, a faithful engine.

Leakage: no test seed deals the fruit sequence a recorded expert game was played with. Engine:
every recorded board replays to its last drop and ends soon after it.
Writes `.cache/replay/checks.json`. Usage: cd learner; uv run suika-checks
"""

from __future__ import annotations

import argparse
import gzip
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

from suika_learner.env_pool import REPO_ROOT, VITE_NODE, EnvPool
from suika_learner.evaluate import write_atomically
from suika_learner.expert_data import BUNDLED_REPLAYS, DEFAULT_COLUMNS, replay_files
from suika_learner.log import Log
from suika_learner.seed_ranges import DEV_FIRST_SEED, FINAL_FIRST_SEED

SOURCE = "checks"
CHECKS_FILE = REPO_ROOT / ".cache" / "replay" / "checks.json"
REPLAY_CHECK_SCRIPT = Path("packages/sim/scripts/replay-check.ts")
TEST_SEEDS = 512
# Fruit are dealt from shuffled bags of ten, so thirty equal fruit in a row are no coincidence.
COMPARED_DROPS = 30
DROP_BYTES = 9
DEATH_WITHIN_SECONDS = 3.0


def recorded_sequences(data: bytes) -> list[list[int]]:
    """The fruit types dropped on each board of one replay file, in order."""
    raw = gzip.decompress(data)
    (boards,) = struct.unpack_from("<I", raw)
    at, sequences = 4, []
    for _ in range(boards):
        (id_length,) = struct.unpack_from("<I", raw, at)
        at += 4 + id_length
        (drops,) = struct.unpack_from("<I", raw, at)
        at += 4
        sequences.append([raw[at + DROP_BYTES * drop + 4] for drop in range(drops)])
        at += DROP_BYTES * drops
    return sequences


def longest_shared_start(seeded: np.ndarray, recorded: list[list[int]]) -> int:
    """The most leading fruit any test seed [seeds, drops] shares with any recorded board."""
    longest = 0
    for sequence in recorded:
        length = min(len(sequence), seeded.shape[1])
        equal = seeded[:, :length] == np.asarray(sequence[:length])
        shared = np.where(equal.all(axis=1), length, np.argmin(equal, axis=1))
        longest = max(longest, int(shared.max(initial=0)))
    return longest


def seeded_sequences(seeds: list[int], drops: int) -> np.ndarray:
    """The first `drops` fruit each seed deals: [seeds, drops].

    The queue does not depend on where fruit land, so the games drop across the columns in turn to
    stay alive long enough.
    """
    with EnvPool(1, len(seeds), DEFAULT_COLUMNS, Log(echo=False)) as pool:
        observations = pool.reset(list(range(len(seeds))), seeds)
        held_at = pool.layout.max_fruits * pool.layout.fruit_fields
        dealt = []
        for drop in range(drops):
            dealt.append(observations[:, held_at].astype(np.int64))
            column = (drop * 11) % pool.layout.columns
            batch = pool.step(np.full(len(seeds), column, dtype=np.int64))
            if batch.died.any():
                raise RuntimeError(
                    f"a game ended after {drop + 1} drops, before its queue was read"
                )
            observations = batch.observations
    return np.stack(dealt, axis=1)


def leakage_check() -> dict:
    recorded = [
        sequence
        for path in replay_files(BUNDLED_REPLAYS)
        for sequence in recorded_sequences(path.read_bytes())
    ]
    seeds = [
        *range(DEV_FIRST_SEED, DEV_FIRST_SEED + TEST_SEEDS),
        *range(FINAL_FIRST_SEED, FINAL_FIRST_SEED + TEST_SEEDS),
    ]
    longest = longest_shared_start(seeded_sequences(seeds, COMPARED_DROPS), recorded)
    return {
        "test seeds": len(seeds),
        "recorded boards": len(recorded),
        "drops compared": COMPARED_DROPS,
        "longest shared start": longest,
        "passed": longest < COMPARED_DROPS,
    }


def replay_summary(ends: list[dict]) -> dict:
    """How many recorded boards played every drop and ended soon after the last."""
    complete = [end for end in ends if end["dropsPlayed"] == end["drops"]]
    ended = [
        end
        for end in complete
        if end["secondsToDeath"] is not None and end["secondsToDeath"] <= DEATH_WITHIN_SECONDS
    ]
    scores = np.array([end["score"] for end in ends], dtype=np.float64)
    return {
        "recorded boards": len(ends),
        "played every drop": len(complete),
        "median recorded score": float(np.median(scores)) if len(ends) else None,
        "highest recorded score": float(scores.max()) if len(ends) else None,
        "ended within seconds of the last drop": len(ended),
        "seconds allowed": DEATH_WITHIN_SECONDS,
        "passed": len(ends) > 0 and len(ended) == len(ends),
        "recorded scores": scores.astype(int).tolist(),
    }


def replay_check() -> dict:
    command = ["node", str(VITE_NODE), str(REPLAY_CHECK_SCRIPT), str(BUNDLED_REPLAYS)]
    result = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"replaying the recorded games failed: {result.stderr[-2000:]}")
    return replay_summary(json.loads(result.stdout))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=CHECKS_FILE)
    args = parser.parse_args()
    checks = {"leakage": leakage_check(), "engine": replay_check()}
    write_atomically(json.dumps(checks, indent=2) + "\n", args.output)
    log = Log()
    for name, check in checks.items():
        log.info(SOURCE, f"{name}: {'passed' if check['passed'] else 'FAILED'}")


if __name__ == "__main__":
    main()
