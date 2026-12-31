"""VoteMorph: deformable medical image registration by bipartite graph matching.

    import votemorph
    result = votemorph.register("fixed.nii.gz", "moving.nii.gz", model="brain-oasis")
    result.save("out/")
"""
from .api import VoteMorph, RegistrationResult, load_model, register, warp
from .train import finetune, train
from .zoo import MODELS, available_models, fetch_weights

__version__ = "0.1.0"
__all__ = ["VoteMorph", "RegistrationResult", "load_model", "register", "warp", "train", "finetune",
           "MODELS", "available_models", "fetch_weights", "__version__"]
