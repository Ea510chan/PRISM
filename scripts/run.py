"""Train PRISM, register benchmark pairs, and score saved transformations."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prism.models.benchmarks import BENCHMARK_FAMILY
from prism.models.data import RegistrationPairs, make_loader
from prism.utils.data import gpu_batch


def positive(value):
    """Parse a positive integer command-line argument, rejecting values below one."""
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def parse_args():
    """Parse and validate the training, inference or scoring command and its benchmark
    options.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "test", "eval"])
    parser.add_argument("--benchmark", required=True, choices=BENCHMARK_FAMILY)
    parser.add_argument("--seed", type=int, default=7351)
    parser.add_argument(
        "--limit", type=positive, help="use the first N pairs of each selected split"
    )
    parser.add_argument(
        "--workers", type=int, help="override the configured data loader worker count"
    )
    parser.add_argument(
        "--epochs", type=positive, help="run this many additional epochs"
    )
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument(
        "--weights", type=Path, help="checkpoint for inference or initialization"
    )
    initialization.add_argument(
        "--snapshot", type=Path, help="resume training from a full model/Adam/StepLR snapshot"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="run directory; defaults to outputs/<training|evaluation>/<benchmark>-<date>-<time>, "
        "and eval reads the test run here",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "data",
        help="dataset root containing kitti/ and nuscenes/ for all splits",
    )
    args = parser.parse_args()
    if args.workers is not None and args.workers < 0:
        parser.error("--workers must be nonnegative")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if args.snapshot and args.action != "train":
        parser.error("--snapshot is a training option")
    if args.epochs and args.action != "train":
        parser.error("--epochs is a training option")
    if args.action == "train" and args.benchmark.startswith("LaRot"):
        parser.error("choose KITTI or nuScenes for training")
    if args.action == "eval" and args.weights:
        parser.error("eval reads the checkpoint identity from the completed run")
    if args.action == "eval" and not args.output_dir:
        parser.error("eval needs --output-dir, the test run to score")
    return args


def digest(path):
    """Return the SHA-256 hex digest of the file at path."""
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def source_fingerprint():
    """Hash relative paths and contents, independently of the checkout location."""
    files = [ROOT / "setup.py", ROOT / "scripts" / "run.py"]
    suffixes = {".py", ".json", ".h", ".hpp", ".c", ".cpp", ".cu", ".cuh"}
    for folder in ["configs", "prism"]:
        files.extend(
            path
            for path in (ROOT / folder).rglob("*")
            if path.suffix in suffixes and path.is_file()
        )
    checksum = hashlib.sha256()
    for path in sorted(files):
        checksum.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        checksum.update(bytes.fromhex(digest(path)))
    return checksum.hexdigest()


def write_json(path, data):
    """Serialize finite JSON data to a sibling temporary file and replace the
    destination after writing.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def score(run_dir, pairs, benchmark):
    """Verify saved predictions against the requested split, compute pose errors and
    write metrics.json.

    Check the benchmark, metadata digest and ordered scan IDs before scoring. Missing
    estimates count as failures in registration recall.
    """
    from prism.utils.registration import compute_registration_error

    run = json.loads((run_dir / "run.json").read_text())
    if run["benchmark"] != benchmark or run["metadata_sha256"] != digest(pairs.path):
        raise ValueError("The requested benchmark or metadata differs from this run")
    with np.load(run_dir / "predictions.npz", allow_pickle=False) as saved:
        estimates, ref, src = saved["estimates"], saved["ref_paths"], saved["src_paths"]
    if len(estimates) != len(pairs) or len(ref) != len(pairs) or len(src) != len(pairs):
        raise ValueError(
            f"Expected {len(pairs)} predictions for the requested split/limit"
        )
    # Check scan IDs in metadata order so every estimated pose is scored
    # against its own reference transform.
    errors = []
    for row, matrix, ref_path, src_path in zip(pairs.rows, estimates, ref, src):
        if ref_path != row["pcd0"] or src_path != row["pcd1"]:
            raise ValueError("Prediction pair identity differs from the metadata")
        if np.isfinite(matrix).all():
            errors.append(
                compute_registration_error(row["transform"].astype(np.float32), matrix)
            )
        else:
            errors.append((np.nan, np.nan))

    errors = np.asarray(errors)
    valid = np.isfinite(errors).all(axis=1)

    def means(selection):
        """Return mean rotation error in degrees and translation error in metres
        for the selected pairs, or null metrics for an empty selection.
        """
        if not np.any(selection):
            return {"rre_deg": None, "rte_m": None}
        rre, rte = errors[selection].mean(axis=0)
        return {"rre_deg": float(rre), "rte_m": float(rte)}

    metrics = {
        "benchmark": benchmark,
        "pairs": len(pairs),
        "split_pairs": pairs.total,
        "estimated_pairs": int(valid.sum()),
        "full_split": len(pairs) == pairs.total,
        "all_pairs": means(valid) if valid.all() else {"rre_deg": None, "rte_m": None},
    }
    for key, degrees, metres in [("conventional", 5, 2), ("strict", 1, 0.1)]:
        success = valid & (errors[:, 0] < degrees) & (errors[:, 1] < metres)
        metrics[key] = dict(
            means(success),
            successes=int(success.sum()),
            rr_percent=100 * float(success.mean()),
        )
    write_json(run_dir / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


def test(model, cfg, pairs, workers, run_dir):
    """Run inference without ground-truth poses and save one matrix per pair in metadata
    order.

    Missing estimates are stored as NaNs.
    """
    import torch
    from tqdm import tqdm

    model.eval()
    estimates = []
    with torch.no_grad():
        for batch in tqdm(
            make_loader(pairs, cfg, workers), desc="Registering", unit="pair"
        ):
            # Registration only receives the scans. score() reads GT separately.
            del batch["transform"]
            output = model(gpu_batch(batch, cfg))
            if output is None:
                estimates.append(np.full((4, 4), np.nan, dtype=np.float32))
            else:
                estimates.append(output["estimated_transform"].detach().cpu().numpy())
    tmp = run_dir / "predictions.tmp.npz"
    np.savez_compressed(
        tmp,
        estimates=np.stack(estimates),
        ref_paths=[r["pcd0"] for r in pairs.rows],
        src_paths=[r["pcd1"] for r in pairs.rows],
    )
    tmp.replace(run_dir / "predictions.npz")


def train(model, cfg, train_pairs, val_pairs, args, run_dir, resume_state):
    """Train through the configured target epoch, or for --epochs more epochs."""
    from prism.engine.epoch_based_trainer import EpochBasedTrainer

    trainer = EpochBasedTrainer(model, cfg, train_pairs, val_pairs, args.workers, gpu_batch)
    if resume_state is not None:
        trainer.restore(resume_state)
    last = trainer.epoch + args.epochs if args.epochs else cfg.training_run.target_epoch
    if last <= trainer.epoch:
        raise ValueError(f"Snapshot is already at epoch {trainer.epoch}; specify --epochs to continue")
    trainer.run_until(last, run_dir)


def main():
    """Dispatch the requested benchmark action, recording provenance for new training
    and inference runs.
    """
    from easydict import EasyDict

    args = parse_args()
    family = BENCHMARK_FAMILY[args.benchmark]
    is_train = args.action == "train"
    config_dir = ROOT / "configs" / "train" if is_train else ROOT / "configs"
    cfg = EasyDict(json.loads((config_dir / (family + ".json")).read_text()))
    data_dir = args.data_root / (cfg.training_run.dataset if is_train else family)
    pairs = RegistrationPairs(
        data_dir, "train" if is_train else args.benchmark, cfg, args.limit
    )
    run_dir = args.output_dir or (
        ROOT
        / "outputs"
        / ("training" if is_train else "evaluation")
        / f"{args.benchmark}-{datetime.now():%Y%m%d-%H%M%S}"
    )
    if args.action == "eval":
        score(run_dir, pairs, args.benchmark)
        return

    import torch
    from prism.models.registration import PRISM
    from prism.utils.torch import initialize

    if not torch.cuda.is_available():
        raise RuntimeError("PRISM's registration kernels require a CUDA GPU")
    run_dir.mkdir(parents=True, exist_ok=True)
    initialize(seed=args.seed)
    model = PRISM(cfg).cuda()
    snapshot = args.snapshot
    weights = args.weights or snapshot
    if not is_train and weights is None:
        weights = ROOT / "weights" / (family + ".pth.tar")
    checkpoint = {}
    if weights:
        checkpoint = torch.load(weights, map_location="cpu")
        if snapshot and not {"epoch", "iteration", "model", "optimizer", "scheduler"} <= checkpoint.keys():
            raise ValueError("--snapshot requires a full PRISM training snapshot with Adam and StepLR state")
        if not snapshot:
            model.load_state_dict(checkpoint["model"], strict=True)
    manifest = {
        "source_sha256": source_fingerprint(),
        "action": args.action,
        "benchmark": args.benchmark,
        "seed": args.seed,
        "limit": args.limit,
        "argv": sys.argv[1:],
        "config": cfg,
        "metadata": str(pairs.path),
        "metadata_sha256": digest(pairs.path),
        "split_pairs": pairs.total,
        "weights": str(weights) if weights else None,
        "weights_sha256": digest(weights) if weights else None,
        "weights_epoch": checkpoint.get("epoch"),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
    }
    if is_train:
        manifest["initialization"] = "resume" if snapshot else ("weights" if weights else "random")
        val = RegistrationPairs(data_dir, "val", cfg, args.limit)
        manifest["validation_metadata_sha256"] = digest(val.path)
    # Exclusive creation keeps partial and completed runs distinct, including concurrent writers.
    with (run_dir / "run.json").open("x") as stream:
        json.dump(manifest, stream, indent=2)
    print(f"Run: {run_dir}", flush=True)
    if is_train:
        train(model, cfg, pairs, val, args, run_dir, checkpoint if snapshot else None)
    else:
        workers = cfg.test.num_workers if args.workers is None else args.workers
        test(model, cfg, pairs, workers, run_dir)
        score(run_dir, pairs, args.benchmark)


if __name__ == "__main__":
    main()
