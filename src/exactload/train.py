"""Training step (DESIGN section 4): micro-batch 2 samples x 4 accumulation steps,
AdamW, gradient clipping, Tversky + focal loss, BF16 autocast or deterministic FP32.
"""
from __future__ import annotations

import hashlib
import json
import os

import torch
import torch.nn.functional as F

from .config import effective_micro_batch
from .model import build_model
from .timing import StepTimer


def set_precision_mode(cfg: dict, precision: str) -> None:
    """Configure global torch flags. Call before any CUDA work in the process."""
    if precision == "fp32det":
        pc = cfg["precision"]["fp32det"]
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", pc["cublas_workspace_config"])
        torch.backends.cuda.matmul.allow_tf32 = bool(pc["tf32"])
        torch.backends.cudnn.allow_tf32 = bool(pc["tf32"])
        torch.backends.cudnn.deterministic = bool(pc["cudnn_deterministic"])
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(bool(pc["deterministic_algorithms"]))
    elif precision == "bf16":
        torch.backends.cudnn.benchmark = False
    else:
        raise ValueError(precision)


def tversky_focal_loss(logits: torch.Tensor, target: torch.Tensor, lc: dict) -> torch.Tensor:
    """Tversky (alpha weights FP, beta weights FN; per item, mean over items) + focal (mean).

    logits: [B,1,S,H,W]; target: [B,S,H,W] uint8.
    """
    x = logits.float().squeeze(1)
    t = target.float()
    p = torch.sigmoid(x)
    dims = tuple(range(1, x.dim()))
    tp = (p * t).sum(dims)
    fp = (p * (1.0 - t)).sum(dims)
    fn = ((1.0 - p) * t).sum(dims)
    sm = lc["tversky_smooth"]
    tv = 1.0 - ((tp + sm) / (tp + lc["tversky_alpha"] * fp + lc["tversky_beta"] * fn + sm)).mean()
    bce = F.binary_cross_entropy_with_logits(x, t, reduction="none")
    pt = torch.exp(-bce)
    focal = ((1.0 - pt) ** lc["focal_gamma"] * bce).mean()
    return tv + focal


def tensors_digest(named_tensors) -> str:
    """SHA-256 over (name, dtype, shape, raw CPU bytes) of tensors given as (name, tensor) pairs,
    in the order given (callers sort).  bf16 and other dtypes are hashed as raw bytes."""
    h = hashlib.sha256()
    for name, t in named_tensors:
        t = t.detach().cpu().contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode("utf-8"))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def optimizer_state_digest(opt) -> str:
    """SHA-256 of an optimiser's per-parameter state tensors (sorted by parameter index, then key)
    and of its canonical-JSON param-group hyper-parameters."""
    sd = opt.state_dict()
    named = []
    for pid in sorted(sd["state"]):
        for k in sorted(sd["state"][pid]):
            v = sd["state"][pid][k]
            if torch.is_tensor(v):
                named.append((f"state.{pid}.{k}", v))
            else:
                named.append((f"state.{pid}.{k}", torch.tensor([float(v)], dtype=torch.float64)))
    h = hashlib.sha256(tensors_digest(named).encode("ascii"))
    h.update(json.dumps(sd["param_groups"], sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()


class Trainer:
    def __init__(self, cfg: dict, precision: str, device, seed: int, timer: StepTimer | None = None):
        self.cfg = cfg
        self.device = device
        self.precision = precision
        self.timer = timer or StepTimer(False)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.model = build_model(cfg).to(device)
        oc = cfg["optim"]
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=oc["lr"], weight_decay=oc["weight_decay"])
        self.clip = oc["grad_clip"]
        self.mb = effective_micro_batch(cfg)         # bench --micro-batch overrides the config (default 2)
        self.autocast = (precision == "bf16") and cfg["precision"]["bf16"]["autocast"]
        self.last_loss = None

    def state_digests(self) -> dict:
        """End-of-run digests for the end-to-end bit-for-bit check: SHA-256 over the model
        `state_dict` tensors (sorted keys, CPU contiguous bytes) and over the optimiser state."""
        torch.cuda.synchronize()
        model = tensors_digest(sorted(self.model.state_dict().items()))
        opt = optimizer_state_digest(self.opt)
        return {"model": model, "optimizer": opt,
                "combined": hashlib.sha256((model + opt).encode("ascii")).hexdigest()}

    def update(self, batch) -> torch.Tensor:
        """One optimiser update on an UpdateBatch. No host synchronisation here."""
        timer = self.timer
        x_all, t_all = batch.inputs, batch.targets      # [8,4,4,S,H,W], [8,4,S,H,W]
        n = x_all.shape[0]
        n_acc = n // self.mb
        total = 0.0
        self.opt.zero_grad(set_to_none=True)
        with timer.step("fwd_bwd"):
            for k in range(n_acc):
                sl = slice(k * self.mb, (k + 1) * self.mb)
                x = x_all[sl].reshape(-1, *x_all.shape[2:])      # views are independent inputs
                t = t_all[sl].reshape(-1, *t_all.shape[2:])
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.autocast):
                    logits = self.model(x)
                loss = tversky_focal_loss(logits, t, self.cfg["loss"]) / n_acc
                loss.backward()
                total = total + loss.detach()
        with timer.step("optim"):
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
            self.opt.step()
        self.last_loss = total
        return total
