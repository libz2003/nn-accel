"""nnx_tfm: general small transformers (context tokens + optional candidate tokens) and MLPs.

Training / export in PyTorch (model.py), file format and validation without torch (spec.py, io.py), Wizard net converter
(wizard.py). See ../../../common/DESIGN.md, ../../README.md and ../../../common/README.md. Importing the package does not import torch; TfmModel, MlpModel, export,
load, param_groups are loaded (with torch) on first use.
"""

from . import io, spec  # noqa: F401
from .spec import NnxError, validate  # noqa: F401
from .io import load_config, read_model, write_model  # noqa: F401

from .spec import DEFAULT_FFN_KIND, FFN_KINDS  # noqa: F401  (read from common/spec/schema.json; "qswiglu" since 1.2.0)
from .spec import DEFAULT_MLP_ACT, MLP_ACTS  # noqa: F401  (read from common/spec/schema.json; MLP act qsilu since 1.4.0, tanh
#                                                         since 1.6.0, default relu)
from .spec import DEFAULT_NORM_KIND, NORM_BIAS_DEFAULT, NORM_KINDS  # noqa: F401  (1.5.0: norm.kind rmsnorm, norm.bias)

__version__ = spec.VERSION  # "1.7.0" (DESIGN.md §2.7: rswiglu is the float32 gate since 1.1.0; qswiglu, the default FFN, since 1.2.0;
#                             the MLP's qsilu activation since 1.4.0; norm.kind rmsnorm and the Metal block by default on MPS
#                             since 1.5.0; a whole model unpickled in a new process loads its gate library since 1.5.1; the MLP's
#                             tanh activation since 1.6.0; the fixes of the 2026-12-03 audit in 1.7.0: a .js Wizard net is run
#                             only with trust_js=True, the Node addon copies the MLP rows, resume checks the architecture)
_MODEL_NAMES = ("TfmModel", "MlpModel", "export", "load", "param_groups", "model_from_config", "rsilu_module", "qsilu_module", "Out",
                "DEFAULT_BLOCK_BACKEND", "rtanh_module")


def __getattr__(name):
    if name in _MODEL_NAMES:
        from . import model
        return getattr(model, name)
    raise AttributeError(f"module 'nnx_tfm' has no attribute {name!r}")
