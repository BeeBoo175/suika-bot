"""Zero-overhead live dashboard for practice runs: streams 8 parallel training slots side-by-side.

At the end of each round, `LiveView` slices the first eight parallel training game slots out of the
collected `Rollout` tensor and writes `live_dashboard.html` and `live_state.js` inside the run's
git-ignored `.cache/runs/<run>/` directory (and `.cache/spectator/` when present). All 8 boards
play simultaneously side-by-side in lockstep in the browser without any dropdown switching.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from suika_learner.env_pool import REPO_ROOT
from suika_learner.model import SPRITE_SCALE, PolicyValueNet
from suika_learner.rollout import RewardConfig, Rollout

WATCHED_SLOTS = 8
MAX_ROUND_HISTORY = 300

RAW_FRUITS: tuple[tuple[str, int, float, int, str], ...] = (
    ("Cherry", 98, 0.5007070063694267, 1, "#e63946"),
    ("Strawberry", 132, 0.5, 3, "#ff6b6b"),
    ("Grape", 200, 0.5, 6, "#9d4edd"),
    ("Orange", 208, 0.5, 10, "#fca311"),
    ("Persimmon", 265, 0.5, 15, "#fb8500"),
    ("Apple", 341, 0.5, 21, "#d90429"),
    ("Yuzu", 394, 0.5, 28, "#ffd166"),
    ("Peach", 484, 0.4839186335599873, 36, "#ffadad"),
    ("Pineapple", 536, 0.5, 45, "#f4a261"),
    ("Honeydew", 660, 0.5, 55, "#a7c957"),
    ("Watermelon", 778, 0.49924357034795763, 66, "#2a9d8f"),
)

FRUIT_INFO = {
    idx: {
        "type": idx,
        "name": name,
        "radius": hitbox * width * SPRITE_SCALE,
        "score": score,
        "color": color,
    }
    for idx, (name, width, hitbox, score, color) in enumerate(RAW_FRUITS, start=1)
}

CONSTANTS = {
    "leftX": 0.0179,
    "rightX": 0.2779,
    "floorY": 0.4032,
    "spawnY": 0.0632,
    "dangerY": 0.08098,
    "dropMargin": 10.0 / 4500.0,
    "columns": 32,
}

ROUND_RE = re.compile(
    r"round (\d+): progress ([\d.]+)/([\d.]+) min \(([\d.]+)%\); "
    r"time ETA ([^;]+); drop-limit ETA ([^;]+); run ETA ([^;]+); "
    r"current ([\d,]+) drops/h; projected ([\d,]+) drops; "
    r"(\d+) games ended, median ([\d.]+) drops; critic explains ([-\d.]+); "
    r"entropy ([\d.]+); expert pull ([\d.]+) \(gap ([\d.]+)\); "
    r"clipped ([\d.]+); value loss ([\d.]+)"
)
EVAL_RE = re.compile(
    r"evaluation at round (\d+): drops survived mean ([\d.]+) "
    r"\(empty ([\d.]+), late ([\d.]+)\), 10th percentile ([\d.]+), score ([\d.]+); (.*)"
)
PATIENCE_RE = re.compile(r"'patience':\s*(\d+)")
EVAL_EVERY_RE = re.compile(r"'eval_every':\s*(\d+)")


def _decode_row(obs: np.ndarray) -> tuple[list[list[float]], int, int]:
    max_fruits = (len(obs) - 7) // 3
    fruits: list[list[float]] = []
    for slot in range(max_fruits):
        kind = int(obs[slot * 3])
        if kind > 0:
            fruits.append(
                [
                    kind,
                    round(float(obs[slot * 3 + 1]), 4),
                    round(float(obs[slot * 3 + 2]), 4),
                ]
            )
    tail = max_fruits * 3
    held = int(obs[tail])
    nxt = int(obs[tail + 1])
    return fruits, held, nxt


class LiveView:
    """Streams 8 parallel training games side-by-side to `.cache/runs/<run>/live_dashboard.html`."""

    def __init__(
        self,
        run_dir: Path,
        run_name: str,
        mirror_spectator: bool = True,
        patience: int = 30,
        eval_every: int = 20,
    ):
        self.run_dir = run_dir
        self.run_name = run_name
        self.patience = patience
        self.eval_every = eval_every
        self.targets = [run_dir]
        if mirror_spectator:
            spectator_dir = REPO_ROOT / ".cache" / "spectator"
            spectator_dir.mkdir(parents=True, exist_ok=True)
            self.targets.append(spectator_dir)
        self.rounds: list[dict] = []
        self.evals: list[dict] = []
        self.slot_drops: dict[int, int] = {slot: 0 for slot in range(WATCHED_SLOTS)}
        self.slot_scores: dict[int, float] = {slot: 0.0 for slot in range(WATCHED_SLOTS)}
        self.slot_episodes: dict[int, int] = {slot: 1 for slot in range(WATCHED_SLOTS)}
        self.latest_slots: list[dict] = []
        self.round_steps = 0
        self._load_existing_log()
        self._write_html()

    def _load_existing_log(self) -> None:
        log_path = self.run_dir / "log.txt"
        if not log_path.exists():
            return
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return
        by_round: dict[int, dict] = {}
        by_eval: dict[int, dict] = {}
        for line in lines:
            if "settings {" in line:
                m_p = PATIENCE_RE.search(line)
                if m_p:
                    self.patience = int(m_p.group(1))
                m_ev = EVAL_EVERY_RE.search(line)
                if m_ev:
                    self.eval_every = int(m_ev.group(1))
            m_r = ROUND_RE.search(line)
            if m_r:
                rnd = int(m_r.group(1))
                by_round[rnd] = {
                    "round": rnd,
                    "elapsedMin": float(m_r.group(2)),
                    "targetMin": float(m_r.group(3)),
                    "percent": float(m_r.group(4)),
                    "runEta": m_r.group(7),
                    "rate": int(m_r.group(8).replace(",", "")),
                    "medianDrops": float(m_r.group(11)),
                    "critic": float(m_r.group(12)),
                    "entropy": float(m_r.group(13)),
                    "anchor": float(m_r.group(14)),
                    "gap": float(m_r.group(15)),
                    "valueLoss": float(m_r.group(17)),
                }
                continue
            m_e = EVAL_RE.search(line)
            if m_e:
                rnd = int(m_e.group(1))
                by_eval[rnd] = {
                    "round": rnd,
                    "mean": float(m_e.group(2)),
                    "empty": float(m_e.group(3)),
                    "late": float(m_e.group(4)),
                    "p10": float(m_e.group(5)),
                    "score": float(m_e.group(6)),
                    "note": m_e.group(7),
                }
        self.rounds = [by_round[k] for k in sorted(by_round)][-MAX_ROUND_HISTORY:]
        self.evals = [by_eval[k] for k in sorted(by_eval)]

    def record_round(
        self,
        round_number: int,
        elapsed_seconds: float,
        target_minutes: float,
        rate: float,
        median_drops: float,
        stats: dict,
        rollout: Rollout,
        network: PolicyValueNet,
        reward_config: RewardConfig,
    ) -> None:
        self._extract_parallel_slots(rollout, network, reward_config)
        elapsed_min = elapsed_seconds / 60.0
        percent = min(elapsed_min / max(target_minutes, 1e-5) * 100.0, 100.0)
        self.rounds.append(
            {
                "round": round_number,
                "elapsedMin": round(elapsed_min, 2),
                "targetMin": target_minutes,
                "percent": round(percent, 1),
                "runEta": f"R{round_number}",
                "rate": round(rate),
                "medianDrops": round(float(median_drops), 1),
                "critic": round(float(stats["explainedVariance"]), 3),
                "entropy": round(float(stats["entropy"]), 3),
                "anchor": round(float(stats["anchorWeight"]), 3),
                "gap": round(float(stats["anchor"]), 4),
                "valueLoss": round(float(stats["value"]), 5),
            }
        )
        if len(self.rounds) > MAX_ROUND_HISTORY:
            self.rounds = self.rounds[-MAX_ROUND_HISTORY:]
        self._flush("Running Live PPO Training", f"Round {round_number} (8 Parallel Workers)")

    def record_evaluation(
        self, round_number: int, result: dict, improved: bool, evals_since_best: int
    ) -> None:
        note = "new best, saved" if improved else f"no gain for {evals_since_best}"
        self.evals.append(
            {
                "round": round_number,
                "mean": round(float(result["mean"]), 1),
                "empty": round(float(result["emptyMean"]), 1),
                "late": round(float(result["lateMean"]), 1),
                "p10": round(float(result["p10"]), 1),
                "score": round(float(result["score"]), 0),
                "note": note,
            }
        )
        for slot in range(WATCHED_SLOTS):
            self.slot_drops[slot] = 0
            self.slot_scores[slot] = 0.0
        self._flush("Running Live PPO Training", f"Evaluated R{round_number} ({note})")

    def record_stop(self, stop_reason: str, round_number: int) -> None:
        status = f"Stopped ({stop_reason}) at Round {round_number}"
        self._flush(status, f"Final Round {round_number}")

    @torch.no_grad()
    def record_search_chunk(
        self,
        chunk_id: int,
        iteration: int,
        elapsed_seconds: float,
        rate: float,
        median_drops: float,
        obs_chunk: np.ndarray,
        act_chunk: np.ndarray,
        prob_chunk: np.ndarray,
        gain_chunk: np.ndarray,
        done_chunk: np.ndarray,
        network: PolicyValueNet,
        device: torch.device,
        label: str,
        critic_r2: float = 0.95,
        value_mse: float = 0.01,
    ) -> None:
        """Streams a 2-ply AlphaZero self-play chunk [T, W, ...] into the live dashboard."""
        steps, total_games, obs_size = obs_chunk.shape
        watched = min(WATCHED_SLOTS, total_games)
        obs_slice = obs_chunk[:, :watched]
        network.eval()
        rows = torch.from_numpy(obs_slice.reshape(-1, obs_size)).to(device)
        val_np = network(rows)[1].float().reshape(steps, watched).cpu().numpy()

        slots_out: list[dict] = []
        for slot in range(watched):
            drops = self.slot_drops.get(slot, 0)
            score = self.slot_scores.get(slot, 0.0)
            ep_num = self.slot_episodes.get(slot, 1)
            frames: list[dict] = []
            for step_idx in range(steps):
                fruits, held, nxt = _decode_row(obs_slice[step_idx, slot])
                died = bool(done_chunk[step_idx, slot])
                gain = int(round(float(gain_chunk[step_idx, slot]))) if not died else 0
                drops += 1
                score += gain
                step_probs = [round(float(p), 3) for p in prob_chunk[step_idx, slot]]
                if len(step_probs) < 32:
                    step_probs = step_probs + [0.0] * (32 - len(step_probs))
                frames.append(
                    {
                        "step": drops,
                        "ep": ep_num,
                        "fruits": fruits,
                        "held": held,
                        "next": nxt,
                        "action": int(act_chunk[step_idx, slot]),
                        "probs": step_probs[:32],
                        "value": round(float(val_np[step_idx, slot]), 2),
                        "gain": gain,
                        "score": int(score),
                        "died": died,
                    }
                )
                if died:
                    drops = 0
                    score = 0.0
                    ep_num += 1
            self.slot_drops[slot] = drops
            self.slot_scores[slot] = score
            self.slot_episodes[slot] = ep_num
            slots_out.append(
                {
                    "slot": slot,
                    "title": f"AZ Worker #{slot + 1}",
                    "frames": frames,
                }
            )

        self.latest_slots = slots_out
        self.round_steps = steps
        self.rounds.append(
            {
                "round": chunk_id,
                "elapsedMin": round(elapsed_seconds / 60.0, 2),
                "targetMin": 60.0,
                "percent": 0.0,
                "runEta": f"Iter {iteration}",
                "rate": round(rate),
                "medianDrops": round(float(median_drops), 1),
                "critic": round(float(critic_r2), 3),
                "entropy": 0.0,
                "anchor": 0.0,
                "gap": 0.0,
                "valueLoss": round(float(value_mse), 5),
            }
        )
        if len(self.rounds) > MAX_ROUND_HISTORY:
            self.rounds = self.rounds[-MAX_ROUND_HISTORY:]
        self._flush("Running AlphaZero Search", label)

    @torch.no_grad()
    def _extract_parallel_slots(
        self,
        rollout: Rollout,
        network: PolicyValueNet,
        reward_config: RewardConfig,
    ) -> None:
        steps, total_games, obs_size = rollout.observations.shape
        watched = min(WATCHED_SLOTS, total_games)
        obs_slice = rollout.observations[:, :watched]
        network.eval()
        logits, _ = network(obs_slice.reshape(-1, obs_size))
        columns = logits.shape[-1]
        probs = torch.softmax(logits, dim=-1).reshape(steps, watched, columns).cpu().numpy()

        obs_np = obs_slice.cpu().numpy()
        act_np = rollout.actions[:, :watched].cpu().numpy()
        val_np = rollout.values[:, :watched].cpu().numpy()
        rew_np = rollout.rewards[:, :watched].cpu().numpy()
        done_np = rollout.dones[:, :watched].cpu().numpy()

        scale = max(reward_config.reward_scale, 1e-8)
        s_weight = max(reward_config.score_weight, 1e-8)

        slots_out: list[dict] = []
        for slot in range(watched):
            drops = self.slot_drops.get(slot, 0)
            score = self.slot_scores.get(slot, 0.0)
            ep_num = self.slot_episodes.get(slot, 1)
            frames: list[dict] = []
            for step_idx in range(steps):
                fruits, held, nxt = _decode_row(obs_np[step_idx, slot])
                raw_rew = float(rew_np[step_idx, slot])
                died = bool(done_np[step_idx, slot])
                gain = max(0, round((raw_rew / scale - 1.0) / s_weight)) if not died else 0
                drops += 1
                score += gain
                step_probs = [round(float(p), 3) for p in probs[step_idx, slot]]
                if len(step_probs) < 32:
                    step_probs = step_probs + [0.0] * (32 - len(step_probs))
                frames.append(
                    {
                        "step": drops,
                        "ep": ep_num,
                        "fruits": fruits,
                        "held": held,
                        "next": nxt,
                        "action": int(act_np[step_idx, slot]),
                        "probs": step_probs[:32],
                        "value": round(float(val_np[step_idx, slot]), 2),
                        "gain": gain,
                        "score": int(score),
                        "died": died,
                    }
                )
                if died:
                    drops = 0
                    score = 0.0
                    ep_num += 1
            self.slot_drops[slot] = drops
            self.slot_scores[slot] = score
            self.slot_episodes[slot] = ep_num
            slots_out.append(
                {
                    "slot": slot,
                    "title": f"LIVE Worker #{slot + 1}",
                    "frames": frames,
                }
            )
        self.latest_slots = slots_out
        self.round_steps = steps

    def _flush(self, status: str, model_tag: str) -> None:
        round_num = self.rounds[-1]["round"] if self.rounds else 0
        payload = {
            "round": round_num,
            "roundSteps": self.round_steps,
            "patience": self.patience,
            "evalEvery": self.eval_every,
            "updatedAt": time.strftime("%H:%M:%S"),
            "status": status,
            "modelTag": model_tag,
            "fruits": FRUIT_INFO,
            "constants": CONSTANTS,
            "rounds": self.rounds,
            "evals": self.evals,
            "slots": self.latest_slots,
        }
        js = f"window.LIVE_STATE = {json.dumps(payload)};\n"
        for folder in self.targets:
            if not folder.exists():
                continue
            state_path = folder / "live_state.js"
            tmp_path = folder / "live_state.tmp.js"
            try:
                tmp_path.write_text(js, encoding="utf-8")
                tmp_path.replace(state_path)
            except OSError:
                # On Windows, a browser read handle on live_state.js can briefly block replace.
                continue

    def _write_html(self) -> None:
        template_html = Path(__file__).with_name("live_dashboard.html")
        if not template_html.exists():
            return
        try:
            content = template_html.read_text(encoding="utf-8")
        except OSError:
            return
        for folder in self.targets:
            if folder.exists():
                try:
                    (folder / "live_dashboard.html").write_text(content, encoding="utf-8")
                except OSError:
                    continue
