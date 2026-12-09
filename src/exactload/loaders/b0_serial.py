"""B0: serial reference loader.

One sample at a time, in the training thread: read the window file, build the
grid on the CPU, resample/augment/window on the GPU, then hash the sample
immediately (this forces a device-to-host copy; it is intended, DESIGN 5).
"""
from __future__ import annotations

import torch

from .. import recipe
from ..config import effective_samples_per_window
from ..provenance import digest_logical, digest_tensor
from ..windows import load_window_file
from .base import Loader, SampleRecord, UpdateBatch


class B0Serial(Loader):
    name = "b0"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        spu = self.schedule.spu
        gc = self.cfg["grid"]
        self.n_samples = effective_samples_per_window(self.cfg)
        self._shape_in = (spu, len(gc["angles_deg"]) * len(self.cfg["augment"]["strengths"]),
                          len(self.cfg["windowing"]["channels"]), self.n_samples,
                          gc["size"], gc["size"])

    def get_update(self, u: int) -> UpdateBatch:
        timer = self.timer
        cold = self.cache_mode == "cold"
        specs = self.schedule.update(u)
        ins, tgs, recs = [], [], []
        for spec in specs:
            with timer.step("file_read"):
                window = load_window_file(self.index.path(spec.window_index), cold=cold,
                                          n_samples=self.n_samples)
            plan = recipe.plan_sample(spec, self.cfg)
            x, t = recipe.build_sample(window, plan, self.cfg, self.device, timer)
            with timer.step("hash"):
                dig = {
                    "logical": digest_logical(plan),
                    "input": digest_tensor(x),
                    "target": digest_tensor(t),
                }
            rec = SampleRecord(u, spec.slot, spec.window_id, plan, dig)
            recs.append(rec)
            ins.append(x)
            tgs.append(t)
        inputs = torch.stack(ins, dim=0)
        targets = torch.stack(tgs, dim=0)
        self._records.extend(recs)
        return UpdateBatch(u, inputs, targets, recs)
