"""Train the student by behaviour cloning (also used for the DAgger rounds)."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from network import StudentPolicy
from sensors import FEATURE_NAMES


CLOCK_NAMES = ("clock_sin", "clock_cos", "warmup_fraction")
MODEL_FEATURES = [*FEATURE_NAMES, *CLOCK_NAMES]
LAST_SERVO = FEATURE_NAMES.index("last_servo_target")


class Episodes:
    """Store every frame once and build history windows on demand (padded with the first frame)."""

    def __init__(self, paths, history_length):
        self.paths = paths
        self.lags = torch.arange(history_length - 1, -1, -1)
        all_frames, targets = [], []
        for path in paths:
            with np.load(path, allow_pickle=False) as archive:
                sensors, clock, angles = (np.asarray(archive[k], dtype=np.float32)
                                          for k in ("sensors", "clock", "target_rad"))
            n = len(sensors)
            all_frames.append(np.concatenate((sensors, np.broadcast_to(clock[:, None, :], (n, 26, 3))), axis=-1))
            targets.append(angles)
        self.frames = torch.from_numpy(np.concatenate(all_frames))
        self.targets = torch.from_numpy(np.concatenate(targets))
        self.lengths = torch.tensor([len(a) for a in targets])
        self.starts = torch.cumsum(self.lengths, dim=0) - self.lengths
        self.first_per_frame = torch.repeat_interleave(self.starts, self.lengths)

    def window(self, indices):
        history_indices = torch.maximum(indices[:, None] - self.lags, self.first_per_frame[indices, None])
        return self.frames[history_indices]

    def sample(self, count, generator):
        episode_ids = torch.randint(len(self.lengths), (count,), generator=generator)
        lengths = self.lengths[episode_ids]
        # sample more from the first 2 s so the warmup is well covered
        near_reset = torch.rand(count, generator=generator) < 0.10
        horizon = torch.where(near_reset, lengths.clamp_max(40), lengths)
        offsets = (torch.rand(count, generator=generator) * horizon).long()
        return self.starts[episode_ids] + offsets


@torch.inference_mode()
def validate(model, data, batch_size):
    model.eval()
    episodes = []
    total_abs = total_sq = 0.
    for path, begin, length in zip(data.paths, data.starts.tolist(), data.lengths.tolist()):
        abs_sum = sq_sum = 0.
        for start in range(begin, begin + length, batch_size):
            indices = torch.arange(start, min(start + batch_size, begin + length))
            difference = model(data.window(indices)) - data.targets[indices]
            abs_sum += difference.abs().sum(dtype=torch.float64).item()
            sq_sum += difference.square().sum(dtype=torch.float64).item()
        baseline = data.frames[begin:begin + length, :25, LAST_SERVO] - data.targets[begin:begin + length]
        episodes.append({
            "episode": path.name, "frames": length,
            "mae_rad": abs_sum / (25 * length), "rmse_rad": math.sqrt(sq_sum / (25 * length)),
            "previous_target_mae_rad": baseline.abs().mean().item(),
            "previous_target_rmse_rad": baseline.square().mean().sqrt().item(),
        })
        total_abs += abs_sum
        total_sq += sq_sum
    frame_count = len(data.frames)
    return {
        "episode_mean_mae_rad": sum(row["mae_rad"] for row in episodes) / len(episodes),
        "mae_rad": total_abs / (25 * frame_count),
        "rmse_rad": math.sqrt(total_sq / (25 * frame_count)),
        "previous_target_mae_rad": sum(row["previous_target_mae_rad"] * row["frames"]
                                       for row in episodes) / frame_count,
        "previous_target_rmse_rad": math.sqrt(sum(row["previous_target_rmse_rad"] ** 2 * row["frames"]
                                                  for row in episodes) / frame_count),
        "episodes": episodes,
    }


def write_checkpoint(path, model, epoch):
    torch.save({"state_dict": model.state_dict(), "sensor_channels": model.sensor_channels,
                "history_length": model.history_length, "selected_epoch": epoch,
                "phase_readout": model.phase_readout,
                "feature_names": MODEL_FEATURES,
                "angle_limit_rad": model.joint_limit_rad}, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing train/ and val/ episode files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra", type=Path, nargs="+",
                        help="Mix in newly labeled on-policy episodes from these directories")
    parser.add_argument("--initialize", type=Path, help="Warm start from a student with the same channel schema")
    parser.add_argument("--phase-readout", action="store_true",
                        help="Fit a trainable absolute-angle readout of the onboard clock plus bounded sensory terms")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--samples-per-epoch", type=int, default=16384)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--history-length", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.initialize and args.output.resolve() == args.initialize.resolve():
        parser.error("Warm start requires distinct input and output checkpoint paths")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    config = torch.load(args.initialize, map_location="cpu", weights_only=True) if args.initialize else None
    history_length = config["history_length"] if config else args.history_length
    train = Episodes(sorted((args.data / "train").glob("*.npz")), history_length)
    val = Episodes(sorted((args.data / "val").glob("*.npz")), history_length)
    extra = None
    if args.extra:
        extra_paths = []
        for directory in args.extra:
            paths = sorted(directory.glob("*.npz"))
            if not paths:
                parser.error(f"No labeled episodes in {directory}")
            extra_paths.extend(paths)
        if len({p.resolve() for p in extra_paths}) != len(extra_paths):
            parser.error("Repeated on-policy episode path")
        extra = Episodes(extra_paths, history_length)
    inherited_phase = bool(config and config.get("phase_readout", False))
    phase_readout = args.phase_readout or inherited_phase
    model = StudentPolicy(train.frames.shape[-1], history_length, phase_readout=phase_readout)
    if config:
        if phase_readout and not inherited_phase:
            model.load_state_dict(config["state_dict"], strict=False)
        else:
            model.load_state_dict(config["state_dict"])
    else:
        model.fit_normalization(train.frames)
    if phase_readout and not inherited_phase:
        model.fit_phase_readout(train.frames, train.targets)
    lr = args.learning_rate if args.learning_rate is not None else (3e-4 if config else 1e-3)
    groups = list(model.parameters())
    if phase_readout:
        groups = [{"params": [p for name, p in model.named_parameters() if not name.startswith("phase_head.")]},
                  {"params": model.phase_head.parameters(), "lr": lr * .1, "weight_decay": 0.}]
    optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=lr * 0.05)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best = math.inf
    best_epoch, best_validation = None, None
    history = []
    started = perf_counter()
    initial_validation = validate(model, val, args.batch_size) if config or phase_readout else None
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_abs = 0.
        for offset in range(0, args.samples_per_epoch, args.batch_size):
            count = min(args.batch_size, args.samples_per_epoch - offset)
            n_extra = count // 2 if extra is not None else 0
            indices = train.sample(count - n_extra, generator)
            windows, targets = train.window(indices), train.targets[indices]
            if n_extra:
                indices = extra.sample(n_extra, generator)
                windows = torch.cat((windows, extra.window(indices)))
                targets = torch.cat((targets, extra.targets[indices]))
            prediction = model(windows)
            loss = F.smooth_l1_loss(prediction, targets, beta=0.05)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1., error_if_nonfinite=True)
            optimizer.step()
            train_abs += (prediction.detach() - targets).abs().sum().item()
        scores = validate(model, val, args.batch_size)
        selection = scores["episode_mean_mae_rad"]
        history.append({"epoch": epoch, "sampled_train_mae_rad": train_abs / (25 * args.samples_per_epoch),
                        "validation_mae_rad": scores["mae_rad"], "validation_rmse_rad": scores["rmse_rad"],
                        "validation_episode_mean_mae_rad": selection, "learning_rate": schedule.get_last_lr()[0]})
        if selection < best:
            best, best_epoch, best_validation = selection, epoch, scores
            write_checkpoint(args.output, model, epoch)
        schedule.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch}/{args.epochs}, validation MAE {scores['mae_rad']:.5f} rad, "
                  f"episode mean {selection:.5f}, best epoch {best_epoch}", flush=True)
    report = {
        "selected_epoch": best_epoch, "best_validation": best_validation, "history": history,
        "selection": "Lowest unweighted mean of episode MAE on data/val among fitted epochs",
        "initial_validation": initial_validation,
        "training_episodes": [p.name for p in train.paths], "training_frames": len(train.frames),
        "extra_episodes": [str(p) for p in extra.paths] if extra else [],
        "extra_frames": len(extra.frames) if extra else 0, "validation_frames": len(val.frames),
        "normalization": "Frozen inherited statistics" if config else "Fitted on data/train frames",
        "sampling": "Uniform episode, uniform step; 10% of draws in first 40 steps. Extra data uses half each batch.",
        "config": vars(args),
        "history_length": history_length, "phase_readout": phase_readout,
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": perf_counter() - started,
    }
    report_path = args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False, default=str) + "\n")


if __name__ == "__main__":
    main()
