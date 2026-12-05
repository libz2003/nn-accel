"""nnx_tfm: general small transformers (context tokens + optional candidate tokens) and MLPs.

Training / export in PyTorch (model.py), file format and validation without torch (spec.py, io.py), Wizard net converter
(wizard.py). See ../../DESIGN.md and ../../README.md. Importing the package does not import torch; TfmModel, MlpModel, export,
load, param_groups are loaded (with torch) on first use.
"""

from . import io, spec  # noqa: F401
from .spec import NnxError, validate  # noqa: F401
from .io import load_config, read_model, write_model  # noqa: F401

from .spec import DEFAULT_FFN_KIND, FFN_KINDS  # noqa: F401  (read from spec/schema.json; "qswiglu" since 1.2.0)

__version__ = spec.VERSION  # "1.3.0" (DESIGN.md §2.7: rswiglu is the float32 gate since 1.1.0; qswiglu, the default FFN, since 1.2.0)
_MODEL_NAMES = ("TfmModel", "MlpModel", "export", "load", "param_groups", "model_from_config", "rsilu_module", "qsilu_module", "Out")


def __getattr__(name):
    if name in _MODEL_NAMES:
        from . import model
        return getattr(model, name)
    raise AttributeError(f"module 'nnx_tfm' has no attribute {name!r}")
