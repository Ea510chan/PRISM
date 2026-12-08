"""Train PRISM epoch by epoch, saving checkpoints before each validation pass."""

import json
import math
import time
from collections import defaultdict, deque

import numpy as np
import torch
from tqdm import tqdm

from prism.engine.metrics import registration_metrics
from prism.models.data import make_loader
from prism.models.loss import RegistrationLoss


def save_checkpoint(path, state):
    """Publish a completed checkpoint without exposing a partial serialization."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def summary(values):
    """Average each observed scalar, representing undefined metrics as JSON null."""
    result = {}
    for key, series in values.items():
        mean = float(np.mean(series))
        result[key] = mean if math.isfinite(mean) else None
    return result


class EpochBasedTrainer:
    """Train one scan pair at a time and resume model, Adam and StepLR state together."""

    def __init__(self, model, cfg, train_pairs, val_pairs, workers, prepare_batch):
        """Build the single-GPU loaders, objective, optimizer and scheduler."""
        self.model = model
        self.cfg = cfg
        self.prepare_batch = prepare_batch
        self.train_loader = make_loader(train_pairs, cfg, cfg.train.num_workers if workers is None else workers)
        self.val_loader = make_loader(val_pairs, cfg, cfg.test.num_workers if workers is None else workers, validation=True)
        self.optimizer = torch.optim.Adam(
            (p for p in model.parameters() if p.requires_grad),
            lr=cfg.optim.lr,
            weight_decay=cfg.optim.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, cfg.optim.lr_decay_steps, gamma=cfg.optim.lr_decay
        )
        self.objective = RegistrationLoss(cfg).cuda()
        self.epoch = 0
        self.iteration = 0
        self.recent_train = defaultdict(lambda: deque(maxlen=30))

    def restore(self, state):
        """Load the complete PRISM continuation state before the next epoch."""
        self.model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.epoch = state["epoch"]
        self.iteration = state["iteration"]

    def run_phase(self, training):
        """Update once per usable training pair, or evaluate with gradients disabled."""
        self.model.train(training)
        # PRISM switches only the network to eval. The patch loss still uses
        # its training-mode prompt dropout during validation.
        loader = self.train_loader if training else self.val_loader
        values = defaultdict(list)
        started = time.monotonic()
        if training:
            self.optimizer.zero_grad()
        for index, batch in enumerate(tqdm(loader, desc=f"{'train' if training else 'val'} epoch {self.epoch}"), 1):
            if training:
                self.iteration += 1
            batch = self.prepare_batch(batch, self.cfg)
            with torch.set_grad_enabled(training):
                output = self.model(batch)
                if output is None:
                    continue
                loss, terms = self.objective(output, batch)
                metrics = registration_metrics(output, batch["transform"], self.cfg)
                if training:
                    if loss != 0:
                        loss.backward()
                    if index % self.cfg.optim.grad_acc_steps == 0:
                        self.optimizer.step()
                        self.optimizer.zero_grad()
            for key, value in {"loss": loss, **terms, **metrics}.items():
                scalar = float(value)
                values[key].append(scalar)
                if training:
                    self.recent_train[key].append(scalar)
            if training and index % 30 == 0:
                print(json.dumps({"epoch": self.epoch, "batch": index, **summary(self.recent_train)}), flush=True)
            torch.cuda.empty_cache()
        if not values:
            raise RuntimeError(f"No usable pairs in epoch {self.epoch}")
        return dict(summary(values), used_pairs=len(values["loss"]),
                    split_pairs=len(loader), seconds=time.monotonic() - started)

    def run_until(self, last_epoch, run_dir):
        """Write the model checkpoint and the resume snapshot after training, then validate."""
        while self.epoch < last_epoch:
            self.epoch += 1
            record = {"epoch": self.epoch, "learning_rate": self.optimizer.param_groups[0]["lr"]}
            record["train"] = self.run_phase(training=True)
            self.scheduler.step()
            state = {"epoch": self.epoch, "iteration": self.iteration, "model": self.model.state_dict()}
            weights = run_dir / f"epoch-{self.epoch}.pth.tar"
            save_checkpoint(weights, state)
            save_checkpoint(run_dir / "snapshot.pth.tar", dict(
                state, optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict()
            ))
            record["val"] = self.run_phase(training=False)
            record.update(checkpoint=weights.name, iteration=self.iteration)
            with (run_dir / "training.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            print(json.dumps(record, allow_nan=False), flush=True)
