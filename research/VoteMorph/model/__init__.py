from .votemorph_coarsetofinest_disp import VoteMorph_CoarseToFinest_Disp
from .votemorph_coarsetofinest_svf import VoteMorph_CoarseToFinest_SVF
from .votemorph_coarsetofine_disp import VoteMorph_CoarseToFine_Disp
from .votemorph_coarsetofine_svf import VoteMorph_CoarseToFine_SVF
from .votemorph_disp import VoteMorph_Disp
from .votemorph_svf import VoteMorph_SVF


MODELS = {
    'votemorph_coarsetofinest_disp': VoteMorph_CoarseToFinest_Disp,
    'votemorph_coarsetofinest_svf': VoteMorph_CoarseToFinest_SVF,
    'votemorph_disp': VoteMorph_Disp,
    'votemorph_svf': VoteMorph_SVF,
    'votemorph_coarsetofine_disp': VoteMorph_CoarseToFine_Disp,
    'votemorph_coarsetofine_svf': VoteMorph_CoarseToFine_SVF,
}


def make_model(config):
    name = config.model if hasattr(config, 'model') else config['model']
    return MODELS[name](config)
