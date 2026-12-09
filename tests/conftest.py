import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from exactload.config import load_config  # noqa: E402

# Optional real data, located through environment variables (tests that need it skip when it is unset or missing):
#   EXACTLOAD_IMAGECAS_ROOT  the ImageCAS-X root (raw volumes, centerlines_reference/)
#   EXACTLOAD_WINDOWS        the prepared windows dir (output of exactload.prepare, holds windows.jsonl)
_UNSET = "/nonexistent/exactload-data"
REAL_ROOT = Path(os.environ.get("EXACTLOAD_IMAGECAS_ROOT") or _UNSET)
WINDOWS_ROOT = Path(os.environ.get("EXACTLOAD_WINDOWS") or _UNSET)


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory, cfg):
    from exactload.synth import make_synthetic_windows
    d = tmp_path_factory.mktemp("synth_windows")
    make_synthetic_windows(d, cfg=cfg)
    return d


@pytest.fixture(scope="session")
def cuda_device():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda")
