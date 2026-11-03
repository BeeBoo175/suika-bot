"""Copies the top players: trains the policy head to pick the column the expert picked.

Whole games are held out (consecutive drops of one game are near copies of each other, so a split
by drop would flatter the score), the training games are doubled with their mirror images, and
each epoch logs held-out accuracy against the one-in-`columns` guess. The value head is left
untrained here; the practice loop teaches it.
Usage: cd learner; uv run suika-imitate
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn

from suika_learner.env_pool import REPO_ROOT
from suika_learner.expert_data import (
    DEFAULT_COLUMNS,
    ExpertData,
    ObservationLayout,
    default_dataset,
    load,
    mirrored,
)
from suika_learner.expert_games import MODES, games_for_mode, select_games, solo_game_ids
from suika_learner.expert_labels import approach_window_rows, next_columns, soon_targets
from suika_learner.log import Log
from suika_learner.model import NetworkConfig, PolicyValueNet, pick_device, save_network
from suika_learner.relabel_expert import load_search_targets
from suika_learner.run_state import (
    PAUSED_EXIT_CODE,
    RunPausedError,
    check_settings,
    read_checkpoint,
    training_settings,
    write_checkpoint,
)
from suika_learner.synthetic_games import add_synthetic_games, load_shards

SOURCE = "imitate"
HELD_OUT_SHARE = 0.2
# A column one either side of the expert's is a near miss: columns are 1/31 of the range apart.
NEAR_COLUMNS = 1
BLUNDER_COLUMNS = 5
VALUE_DROP_SCALE = 200.0


def remaining_drop_targets(data: ExpertData) -> np.ndarray:
    """Normalized remaining drops until game end for each drop in the expert dataset."""
    max_drop_by_game = np.zeros(int(data.games.max()) + 1, dtype=np.int64)
    np.maximum.at(max_drop_by_game, data.games, data.drops)
    remaining = max_drop_by_game[data.games] - data.drops
    return remaining.astype(np.float32) / VALUE_DROP_SCALE


def game_quality_weights(data: ExpertData, rows: np.ndarray) -> np.ndarray:
    """Upweights longer grandmaster games smoothly in [0.5, 2.0] based on total game length."""
    max_drop_by_game = np.zeros(int(data.games.max()) + 1, dtype=np.int64)
    np.maximum.at(max_drop_by_game, data.games, data.drops)
    lengths = (max_drop_by_game[data.games[rows]] + 1).astype(np.float32)
    return np.clip(lengths / 500.0, 0.5, 2.0)


def column_policy_loss(
    logits: torch.Tensor, targets: torch.Tensor, label_sigma: float
) -> torch.Tensor:
    """Per-example policy loss: hard CE when label_sigma <= 0, else Gaussian soft targets."""
    if label_sigma <= 0.0:
        return nn.functional.cross_entropy(logits, targets, reduction="none")
    columns = torch.arange(logits.size(-1), device=logits.device, dtype=logits.dtype)
    dist2 = (columns.unsqueeze(0) - targets.unsqueeze(1).to(logits.dtype)).square()
    soft = torch.softmax(-0.5 * dist2 / (label_sigma * label_sigma), dim=-1)
    log_probs = nn.functional.log_softmax(logits, dim=-1)
    return -(soft * log_probs).sum(dim=-1)


def blended_targets(
    expert_columns: torch.Tensor, search_targets: torch.Tensor, blend: float
) -> torch.Tensor:
    """The expert's move mixed with the search's scores for the same board.

    Rows with no search scores (all zeros) keep the expert's move alone.
    """
    expert = nn.functional.one_hot(expert_columns, search_targets.size(-1)).to(search_targets.dtype)
    has_search = (search_targets.sum(dim=-1, keepdim=True) > 0).to(search_targets.dtype)
    return (1.0 - blend * has_search) * expert + blend * has_search * search_targets


def soft_policy_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return -(targets * nn.functional.log_softmax(logits, dim=-1)).sum(dim=-1)


def default_model() -> Path:
    return REPO_ROOT / ".cache" / "models" / "imitation.pt"


def split_games(
    data: ExpertData,
    seed: int,
    held_out_share: float = HELD_OUT_SHARE,
    held_pool: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Row indices of training and held-out examples, whole games on one side only."""
    if held_out_share <= 0.0:
        return np.arange(len(data.games), dtype=np.int64), np.empty(0, dtype=np.int64)
    games = np.unique(data.games) if held_pool is None else np.intersect1d(held_pool, data.games)
    held = np.random.default_rng(seed).permutation(games)[: int(len(games) * held_out_share)]
    is_held = np.isin(data.games, held)
    return np.flatnonzero(~is_held), np.flatnonzero(is_held)


@torch.no_grad()
def evaluate(
    network: PolicyValueNet,
    observations: torch.Tensor,
    columns: torch.Tensor,
    batch: int,
    value_targets: torch.Tensor | None = None,
) -> dict:
    network.eval()
    hits = near = blunders = err_sum = loss_sum = 0.0
    preds_all: list[torch.Tensor] = []
    for start in range(0, len(columns), batch):
        rows = observations[start : start + batch]
        target = columns[start : start + batch]
        logits, values = network(rows)
        loss_sum += nn.functional.cross_entropy(logits, target, reduction="sum").item()
        picked = logits.argmax(-1)
        diff = (picked - target).abs()
        hits += (diff == 0).sum().item()
        near += (diff <= NEAR_COLUMNS).sum().item()
        blunders += (diff >= BLUNDER_COLUMNS).sum().item()
        err_sum += diff.float().sum().item()
        if value_targets is not None:
            preds_all.append(values)
    count = len(columns)
    report = {
        "loss": loss_sum / count,
        "accuracy": hits / count,
        "near": near / count,
        "blunder": blunders / count,
        "meanErr": err_sum / count,
    }
    if value_targets is not None and preds_all:
        preds = torch.cat(preds_all)
        ss_res = (preds - value_targets).square().sum().item()
        ss_tot = (value_targets - value_targets.mean()).square().sum().clamp(min=1e-6).item()
        report["valueR2"] = 1.0 - ss_res / ss_tot
    return report


PIXELS_PER_WORLD_UNIT = 4500.0
SOON_HORIZON = 60
APPROACH_WINDOW = 100


def jitter_fruit_positions(
    rows: torch.Tensor, layout: ObservationLayout, sigma: float, generator: torch.Generator
) -> torch.Tensor:
    """A copy of the boards with every fruit moved by Gaussian noise of `sigma` pixels in x and y.

    Observations hold world units, which are 1 / PIXELS_PER_WORLD_UNIT of a pixel.

    Recorded boards are one sample of physically similar boards; a small shift teaches the network
    that a fruit a pixel away is the same situation.
    """
    jittered = rows.clone()
    slots = jittered[:, : layout.max_fruits * layout.fruit_fields].view(
        len(rows), layout.max_fruits, layout.fruit_fields
    )
    occupied = slots[:, :, 0] > 0
    noise = torch.randn(slots[:, :, 1:3].shape, device=rows.device, generator=generator)
    slots[:, :, 1:3] += (sigma / PIXELS_PER_WORLD_UNIT) * noise * occupied.unsqueeze(-1)
    return jittered


def planning_loss(
    aux: torch.Tensor,
    chunk_labels: torch.Tensor | None,
    soon_labels: torch.Tensor | None,
    columns: int,
) -> torch.Tensor:
    """Cross entropy on the columns of the next drops plus logistic loss on the soon-events.

    The first outputs score the next drops' columns, the last two the soon-events; labels of -1
    are unknown and left out.
    """
    total = aux.new_zeros(())
    offset = 0
    if chunk_labels is not None:
        steps = chunk_labels.shape[1]
        chunk = aux[:, : steps * columns].reshape(len(aux), steps, columns)
        total = total + nn.functional.cross_entropy(
            chunk.reshape(-1, columns), chunk_labels.reshape(-1), ignore_index=-1
        )
        offset = steps * columns
    if soon_labels is not None:
        known = soon_labels >= 0
        if known.any():
            total = total + nn.functional.binary_cross_entropy_with_logits(
                aux[:, offset : offset + 2][known], soon_labels[known]
            )
    return total


def train(
    data: ExpertData,
    epochs: int,
    batch: int,
    learning_rate: float,
    seed: int,
    log: Log,
    config: NetworkConfig | None = None,
    train_value: bool = False,
    value_coef: float = 0.5,
    label_sigma: float = 0.0,
    jitter: float = 0.0,
    search_targets: np.ndarray | None = None,
    search_blend: float = 0.5,
    aux_chunk: int = 0,
    aux_soon: bool = False,
    aux_weight: float = 0.3,
    barrier_weight: float = 1.0,
    quality_weight: bool = False,
    weight_decay: float = 1e-4,
    ema_decay: float = 0.0,
    warmup_epochs: int = 0,
    held_out_share: float = HELD_OUT_SHARE,
    held_pool: np.ndarray | None = None,
    checkpoint_path: Path | None = None,
    settings: dict[str, str] | None = None,
    pause_requested: Callable[[], bool] | None = None,
) -> tuple[PolicyValueNet, dict]:
    """Trains the network. With a `checkpoint_path` it saves after every epoch and resumes from
    that file; `pause_requested` is polled after each saved epoch and stops the run when true."""
    config = config or NetworkConfig()
    torch.manual_seed(seed)
    device = pick_device()
    train_rows, held_rows = split_games(data, seed, held_out_share, held_pool)
    train_observations, train_columns = data.observations[train_rows], data.columns[train_rows]
    train_drops = data.drops[train_rows]
    flipped, flipped_columns = mirrored(
        train_observations, train_columns, data.layout, data.mirror_axis_x
    )
    train_x = torch.from_numpy(np.concatenate([train_observations, flipped])).to(device)
    train_y = torch.from_numpy(np.concatenate([train_columns, flipped_columns])).to(device)
    drop_weights = np.where(train_drops >= 100, 1.5, 1.0).astype(np.float32)
    if barrier_weight != 1.0:
        approaching = approach_window_rows(data, APPROACH_WINDOW)[train_rows]
        drop_weights = np.where(approaching, drop_weights * barrier_weight, drop_weights)
    if quality_weight:
        drop_weights = drop_weights * game_quality_weights(data, train_rows)
    raw_weights = np.concatenate([drop_weights, drop_weights])
    train_w = torch.from_numpy(raw_weights).to(device)
    blend_targets: torch.Tensor | None = None
    if search_targets is not None:
        own = search_targets[train_rows]
        flipped_search = own[:, ::-1]
        blend_targets = torch.from_numpy(
            np.ascontiguousarray(np.concatenate([own, flipped_search]))
        ).to(device)
    chunk_labels = soon_labels = None
    if aux_chunk > 0:
        future = next_columns(data, aux_chunk)[train_rows]
        flipped_future = np.where(future >= 0, data.layout.columns - 1 - future, future)
        chunk_labels = torch.from_numpy(np.concatenate([future, flipped_future])).to(device)
    if aux_soon:
        soon = soon_targets(data, SOON_HORIZON)[train_rows]
        soon_labels = torch.from_numpy(np.concatenate([soon, soon])).to(device)
    held_x = torch.from_numpy(data.observations[held_rows]).to(device)
    held_y = torch.from_numpy(data.columns[held_rows]).to(device)

    train_v: torch.Tensor | None = None
    held_v: torch.Tensor | None = None
    if train_value:
        all_targets = remaining_drop_targets(data)
        train_v_np = all_targets[train_rows]
        train_v = torch.from_numpy(np.concatenate([train_v_np, train_v_np])).to(device)
        held_v = torch.from_numpy(all_targets[held_rows]).to(device)

    log.info(
        SOURCE,
        f"{len(train_rows)} training examples (doubled by mirroring), {len(held_rows)} held out "
        f"from {len(np.unique(data.games[held_rows]))} whole games; device {device}; "
        f"config {config}",
    )
    network = PolicyValueNet(data.layout, config).to(device)
    ema_network = copy.deepcopy(network).eval() if ema_decay > 0.0 else None
    optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=weight_decay)
    cosine_epochs = max(epochs - warmup_epochs, 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cosine_epochs, eta_min=learning_rate * 0.02
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    report: dict = {}
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_report: dict = {}
    steps_per_epoch = max((len(train_y) + batch - 1) // batch, 1)
    warmup_steps = warmup_epochs * steps_per_epoch
    global_step = 0
    start_epoch = 1
    saved = read_checkpoint(checkpoint_path) if checkpoint_path is not None else None
    if saved is not None:
        check_settings(saved["settings"], settings or {}, checkpoint_path)
        network.load_state_dict(saved["network"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        if ema_network is not None:
            ema_network.load_state_dict(saved["ema"])
        generator.set_state(saved["generator"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"])
        global_step = saved["global_step"]
        best_loss, best_state, best_report = saved["best"]
        report = saved["report"]
        start_epoch = saved["epoch"] + 1
        log.info(SOURCE, f"resumed after epoch {saved['epoch']}/{epochs}")
    for epoch in range(start_epoch, epochs + 1):
        network.train()
        order = torch.randperm(len(train_y), device=device, generator=generator)
        loss_sum = 0.0
        for start in range(0, len(order), batch):
            global_step += 1
            if warmup_steps > 0 and global_step <= warmup_steps:
                scale = global_step / warmup_steps
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate * scale
            index = order[start : start + batch]
            batch_x = train_x[index]
            if jitter > 0.0:
                batch_x = jitter_fruit_positions(batch_x, data.layout, jitter, generator)
            if chunk_labels is not None or soon_labels is not None:
                logits, values, aux = network.forward_with_aux(batch_x)
            else:
                logits, values = network(batch_x)
            if blend_targets is not None:
                mixed = blended_targets(train_y[index], blend_targets[index], search_blend)
                per_example = soft_policy_loss(logits, mixed)
            else:
                per_example = column_policy_loss(logits, train_y[index], label_sigma)
            weights = train_w[index]
            policy_loss = (per_example * weights).sum() / weights.sum().clamp(min=1e-5)
            loss = policy_loss
            if chunk_labels is not None or soon_labels is not None:
                loss = loss + aux_weight * planning_loss(
                    aux,
                    None if chunk_labels is None else chunk_labels[index],
                    None if soon_labels is None else soon_labels[index],
                    data.layout.columns,
                )
            if train_v is not None:
                value_loss = nn.functional.smooth_l1_loss(values, train_v[index])
                loss = policy_loss + value_coef * value_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 2.0)
            optimizer.step()
            if ema_network is not None:
                with torch.no_grad():
                    pairs = zip(ema_network.parameters(), network.parameters(), strict=True)
                    for ema_p, param in pairs:
                        ema_p.mul_(ema_decay).add_(param, alpha=1.0 - ema_decay)
            loss_sum += loss.item() * len(index)
        if epoch > warmup_epochs:
            scheduler.step()
        eval_model = ema_network if ema_network is not None else network
        if len(held_rows) > 0:
            report = evaluate(eval_model, held_x, held_y, batch, value_targets=held_v)
            report["trainLoss"] = loss_sum / len(order)
            if report["loss"] < best_loss:
                best_loss = report["loss"]
                best_state = {
                    key: val.detach().cpu().clone() for key, val in eval_model.state_dict().items()
                }
                best_report = dict(report)
            val_note = f", value R2 {report['valueR2']:.3f}" if "valueR2" in report else ""
            log.info(
                SOURCE,
                f"epoch {epoch}/{epochs}: train loss {report['trainLoss']:.3f}, held-out loss "
                f"{report['loss']:.3f}, exact {report['accuracy']:.1%}, near {report['near']:.1%}, "
                f"blunder>=5 {report['blunder']:.1%}, meanErr {report['meanErr']:.2f}{val_note}",
            )
        else:
            report = {"trainLoss": loss_sum / len(order)}
            log.info(SOURCE, f"epoch {epoch}/{epochs}: train loss {report['trainLoss']:.3f}")
        if checkpoint_path is not None:
            write_checkpoint(
                checkpoint_path,
                {
                    "epoch": epoch,
                    "settings": settings or {},
                    "network": network.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "ema": ema_network.state_dict() if ema_network is not None else None,
                    "generator": generator.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                    "global_step": global_step,
                    "best": (best_loss, best_state, best_report),
                    "report": report,
                },
            )
            if epoch < epochs and pause_requested is not None and pause_requested():
                raise RunPausedError(f"paused after epoch {epoch}/{epochs}")
    if best_state is not None:
        network.load_state_dict(best_state)
        report = best_report
    elif ema_network is not None:
        network.load_state_dict(ema_network.state_dict())
    return network, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--columns", type=int, default=DEFAULT_COLUMNS)
    parser.add_argument(
        "--dataset", type=Path, help="defaults to .cache/datasets/expert-c<columns>"
    )
    parser.add_argument("--output", type=Path, help="defaults to .cache/models/imitation.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pairwise", action="store_true")
    parser.add_argument("--edge-values", action="store_true")
    parser.add_argument("--column-attn", action="store_true")
    parser.add_argument(
        "--rich-columns",
        action=argparse.BooleanOptionalAction,
        help="the wider per-column inputs; follows --column-attn when not given",
    )
    parser.add_argument(
        "--raycast",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="give the column head what the drop raycast finds",
    )
    parser.add_argument("--queue-in-encoder", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--label-sigma", type=float, default=0.0)
    parser.add_argument(
        "--aux-chunk",
        type=int,
        default=0,
        help="also predict the columns of this many following drops (a planning signal)",
    )
    parser.add_argument(
        "--aux-soon",
        action="store_true",
        help="also predict whether a watermelon forms or a watermelon pair merges soon",
    )
    parser.add_argument("--aux-weight", type=float, default=0.3)
    parser.add_argument(
        "--synthetic",
        type=Path,
        help="directory of won self-play games (synthetic_games.py) added to the expert games",
    )
    parser.add_argument(
        "--search-targets",
        type=Path,
        help="directory of search scores for every recorded board (relabel_expert.py)",
    )
    parser.add_argument(
        "--search-blend",
        type=float,
        default=0.5,
        help="share of the policy target taken from the search scores instead of the expert's move",
    )
    parser.add_argument(
        "--barrier-weight",
        type=float,
        default=1.0,
        help="weight of the drops in the stretch before a watermelon pair merges",
    )
    parser.add_argument(
        "--expert-games",
        choices=MODES,
        default="all",
        help="which recorded games to learn from: all, solo only, or solo plus strong "
        "cooperative boards",
    )
    parser.add_argument(
        "--held-out-solo",
        action="store_true",
        help="hold out games from the solo games only, so runs on different game sets are scored "
        "on the same games",
    )
    parser.add_argument(
        "--jitter",
        type=float,
        default=0.0,
        help="move every fruit of each training board by Gaussian noise of this many pixels",
    )
    parser.add_argument("--quality-weight", action="store_true")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--held-out-share", type=float, default=HELD_OUT_SHARE)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--train-value", action="store_true")
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--log", type=Path, help="also append the log to this file")
    parser.add_argument(
        "--pause-file",
        type=Path,
        help="when this file exists the run saves its state after the epoch and stops",
    )
    args = parser.parse_args()
    log = Log(args.log)
    data = load(args.dataset or default_dataset(args.columns))
    search_targets = (
        None
        if args.search_targets is None
        else load_search_targets(args.search_targets, len(data.observations), data.layout.columns)
    )
    held_pool = solo_game_ids(data) if args.held_out_solo or args.expert_games == "solo" else None
    data = select_games(data, games_for_mode(data, args.expert_games))
    if args.synthetic is not None:
        data, search_targets = add_synthetic_games(
            data, search_targets, load_shards(args.synthetic)
        )
    config = NetworkConfig(
        width=args.width,
        layers=args.layers,
        heads=args.heads,
        hidden=args.hidden,
        pairwise=args.pairwise,
        edge_values=args.edge_values,
        dropout=args.dropout,
        column_attn=args.column_attn,
        rich_columns=args.rich_columns,
        raycast=args.raycast,
        queue_in_encoder=args.queue_in_encoder,
        aux_dim=args.aux_chunk * data.layout.columns + (2 if args.aux_soon else 0),
    )
    output = args.output or default_model()
    checkpoint_path = output.with_name(output.name + ".resume.pt")
    pause_file = args.pause_file
    try:
        network, report = train(
            data,
            args.epochs,
            args.batch,
            args.learning_rate,
            args.seed,
            log,
            config=config,
            train_value=args.train_value,
            value_coef=args.value_coef,
            label_sigma=args.label_sigma,
            jitter=args.jitter,
            search_targets=search_targets,
            search_blend=args.search_blend,
            aux_chunk=args.aux_chunk,
            aux_soon=args.aux_soon,
            aux_weight=args.aux_weight,
            barrier_weight=args.barrier_weight,
            quality_weight=args.quality_weight,
            weight_decay=args.weight_decay,
            ema_decay=args.ema_decay,
            warmup_epochs=args.warmup_epochs,
            held_out_share=args.held_out_share,
            held_pool=held_pool,
            checkpoint_path=checkpoint_path,
            settings=training_settings(vars(args)),
            pause_requested=lambda: pause_file is not None and pause_file.exists(),
        )
    except RunPausedError as paused:
        log.info(SOURCE, f"{paused}; run the same command to resume")
        raise SystemExit(PAUSED_EXIT_CODE) from paused
    save_network(network, output, {"heldOut": report, "seed": args.seed})
    checkpoint_path.unlink(missing_ok=True)
    log.info(SOURCE, f"saved {output}")


if __name__ == "__main__":
    main()
