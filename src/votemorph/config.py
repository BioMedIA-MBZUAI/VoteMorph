import math
from dataclasses import asdict, dataclass


MODEL_NAMES = (
    'votemorph_disp', 'votemorph_svf',
    'votemorph_coarsetofine_disp', 'votemorph_coarsetofine_svf',
    'votemorph_coarsetofinest_disp', 'votemorph_coarsetofinest_svf',
)
MODEL_REVISION = 3
GNN_NAMES = ('none', 'sage', 'gated', 'gatv2', 'edgeconv')
STAGE_NAMES = ('coarse', 'fine', 'finer', 'finest', 'refine')


def base_stage(name):
    """Stage a per-stage setting belongs to: later refinement passes (refine2, ...) share the settings of refine."""
    return name.rstrip('0123456789')
# Fields added after the first released checkpoints (format 3). A saved configuration without them was trained with
# these values, not with today's defaults; read_checkpoint fills them in.
LEGACY_MODEL_FIELDS = dict(head_offsets='mean', head_hidden=64, match_rounds=1, finer_interpolator='bspline',
                           finest_stage=False, finest_k=8, finest_intra_k=0, refine_head='none', refine_ch=16)
# Options added after the v2 campaign started. At these values the model is unchanged, so they are left out of the run-name
# hash (run_experiments.py): existing run folders keep their names and can still be resumed.
NAME_NEUTRAL_DEFAULTS = dict(head_inputs='all', head_scale_output=False, coarse_scores='qk', coarse_dropout=0.0,
                             head_mode='mlp', stage_fusion='none', fusion_ch=32,
                             coarsest_stage=False, coarsest_stride=16, coarsest_k=32, coarsest_intra_k=0,
                             refine_rounds=1, refine_share=True, lncc_windows='', lam_sym=0.0)
# Settings that change memory and speed only, never the result: excluded from run names and free to change on resume.
COMPUTE_ONLY_FIELDS = ('query_chunk', 'feature_checkpoint', 'attention_checkpoint', 'geometry_checkpoint',
                       'attention_edge_budget', 'dice_chunk', 'checkpoint')


def finite_fields(config):
    for name, value in asdict(config).items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'{name} must be finite')


@dataclass
class ModelConfig:
    model: str = 'votemorph_svf'
    feat_ch: int = 32
    base_ch: int = 24
    depth: int = 4
    heads: int = 4
    norm: str = 'instance'
    use_fpn: bool = True
    feature_mode: str = 'dense'
    feature_scale: int = 1
    fine_stride: int = 4
    coarse_stride: int = 8
    finer_stride: int = 2
    fine_k: int = 64
    coarse_k: int = 32
    finer_k: int = 32
    cross_connectivity: str = 'knn'
    dense_key_stride: int = 32
    dense_levels: str = 'first'
    dense_max_keys: int = 4096
    attention_edge_budget: int = 2097152   # edges per attention chunk with dense candidates (compute-only)
    edge_mode: str = 'knn'
    edge_radius: float = 16.0
    use_mm: bool = False
    query_chunk: int = 32768   # fixed nodes per attention chunk (compute-only: same result, ~3x faster than 2048 at the same peak memory)
    feature_checkpoint: bool = True
    attention_checkpoint: bool = True
    geometry_checkpoint: bool = True
    position_bias: str = 'mlp'
    position_hidden: int = 16
    normalize_position: bool = False
    mask_attention: bool = False
    match_uncertainty: bool = False
    head_offsets: str = 'per_head'   # per_head: every attention head's expected offset and confidence reach the displacement head; mean: one head-averaged offset
    head_hidden: int = 64
    match_rounds: int = 1            # 2 = one extra matching round per stage: cross-attention, update the fixed features with the message, cross-attention again
    separate_heads: bool = False
    head_inputs: str = 'all'         # all: the displacement head sees [fixed feature, attention message, offsets]; offsets: only the matched offsets and confidences, so the flow cannot be regressed from appearance
    head_scale_output: bool = False  # True: the head predicts in units of the stage stride and its output is multiplied by the stride, so one shared head does not have to learn three output scales
    coarse_scores: str = 'qk'        # qk: learned query/key projections score the candidates; cosine: at the coarse stage only, cosine similarity of the raw features per head with one learned temperature per head
    coarse_dropout: float = 0.0      # training only: dropout on the features and the attention weights of the coarse stage
    head_mode: str = 'mlp'           # mlp: the head regresses the node vector; direct: the node vector is a learned convex combination of the attention heads' matched offsets (the head predicts only the weights); needs head_offsets per_head
    stage_fusion: str = 'none'       # none | coarse | all: a small 3D CNN on the node lattice corrects each node vector from its neighbours' vectors and features (first stage only, or every graph stage)
    fusion_ch: int = 32
    coarsest_stage: bool = False     # an extra graph stage before the coarse one (coarsetofinest models only), e.g. strides 16/8/4/2
    coarsest_stride: int = 16
    coarsest_k: int = 32
    coarsest_intra_k: int = 0
    separate_attention: bool = False
    intra_gnn: str = 'none'
    gnn_branches: str = 'both'
    share_gnn: bool = False
    gnn_per_level: bool = True
    gnn_depth: int = 2
    gnn_norm: bool = False
    gnn_residual_scale: float = 1.0
    gnn_learnable_scale: bool = False
    gnn_geometry: bool = True
    intra_k: int = 32
    coarse_intra_k: int = 0
    fine_intra_k: int = 0
    finer_intra_k: int = 0
    finest_intra_k: int = 0
    interpolator: str = 'bspline'
    finer_interpolator: str = 'bspline'   # linear: trilinear interpolation of the finer-stage nodes (exact at the nodes, support 2 cells instead of 4)
    finest_stage: bool = False            # a fourth graph stage at stride 1 (one node per voxel, no interpolation); coarsetofinest models only
    finest_k: int = 8
    refine_head: str = 'none'             # cnn: a small dense U-Net on [fixed, warped moving, current field] adds a residual field after the last graph stage
    refine_ch: int = 16
    refine_rounds: int = 1                # passes of the refinement head; each pass sees the moving image warped by the field so far
    refine_share: bool = True             # one head for every pass (no extra parameters); False gives each pass its own head
    rbf_k: int = 16
    rbf_sigma: float = 6.0
    svf_steps: int = 7
    max_node_magnitude: float = 0.0

    def __post_init__(self):
        finite_fields(self)
        self.model = self.model.replace('votemorph_', 'votemorph_')
        if self.cross_connectivity not in ('knn', 'dense') or self.dense_levels not in ('first', 'all'):
            raise ValueError('Invalid cross-connectivity or dense-levels')
        if self.dense_key_stride < 0 or self.dense_max_keys < 1 or self.attention_edge_budget < 1:
            raise ValueError('Invalid dense candidate limits')
        if self.cross_connectivity == 'dense' and self.dense_key_stride:
            levels = self.levels[:1] if self.dense_levels == 'first' else self.levels
            if any(self.dense_key_stride % stride for _, stride, _ in levels):
                raise ValueError('dense-key-stride must be divisible by every active dense stage stride')
        if self.model not in MODEL_NAMES:
            raise ValueError(f'Unknown model: {self.model}')
        for name in ('feat_ch', 'base_ch', 'heads', 'fine_stride', 'coarse_stride', 'finer_stride',
                     'fine_k', 'coarse_k', 'finer_k', 'finest_k', 'coarsest_k', 'coarsest_stride', 'fusion_ch', 'query_chunk', 'intra_k', 'rbf_k', 'gnn_depth',
                     'position_hidden', 'head_hidden', 'match_rounds', 'refine_ch', 'refine_rounds'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive')
        if self.feat_ch % self.heads:
            raise ValueError('feat_ch must be divisible by heads')
        if self.coarsest_stage and 'coarsetofinest' not in self.model:
            raise ValueError('coarsest_stage adds a stage to the coarsetofinest models only')
        if self.head_mode == 'direct' and self.head_offsets != 'per_head':
            raise ValueError('head_mode direct needs head_offsets per_head')
        if self.finest_stage and 'coarsetofinest' not in self.model:
            raise ValueError('finest_stage adds a fourth stage to the coarsetofinest models only')
        if not 0.0 <= self.coarse_dropout < 1.0:
            raise ValueError('coarse_dropout must be in [0, 1)')
        if self.refine_rounds > 1 and self.refine_head == 'none':
            raise ValueError('refine_rounds needs a refinement head (refine_head cnn)')
        if self.refine_rounds > 4:
            raise ValueError('refine_rounds must be 1 to 4')
        if self.match_rounds > 3:
            raise ValueError('match_rounds must be 1, 2 or 3')
        if any(getattr(self, name + '_intra_k') < 0 for name in ('coarsest', 'coarse', 'fine', 'finer', 'finest')):
            raise ValueError('Stage intra_k overrides must be nonnegative; zero uses intra_k')
        if self.depth < 2 or self.feature_scale not in (1, 2, 4):
            raise ValueError('depth must be >=2; feature_scale must be 1, 2 or 4')
        strides = [stride for _, stride, _ in self.levels]
        if any(first <= second for first, second in zip(strides, strides[1:])):
            raise ValueError('Active strides must strictly decrease: coarse > fine > finer')
        choices = {'edge_mode': ('knn', 'radius'), 'norm': ('instance', 'group'),
                   'feature_mode': ('dense', 'pyramid'), 'position_bias': ('none', 'linear', 'mlp'),
                   'intra_gnn': GNN_NAMES, 'gnn_branches': ('both', 'fixed', 'moving'),
                   'interpolator': ('bspline', 'rbf'), 'finer_interpolator': ('bspline', 'linear'),
                   'head_offsets': ('mean', 'per_head'), 'head_inputs': ('all', 'offsets'), 'coarse_scores': ('qk', 'cosine'), 'head_mode': ('mlp', 'direct'), 'stage_fusion': ('none', 'coarse', 'all'), 'refine_head': ('none', 'cnn')}
        for name, options in choices.items():
            if getattr(self, name) not in options:
                raise ValueError(f'{name} must be one of {options}')
        if self.edge_radius <= 0 or self.rbf_sigma <= 0:
            raise ValueError('Distance scales must be positive')
        if not 0 <= self.svf_steps <= 12 or self.max_node_magnitude < 0 or self.gnn_residual_scale < 0:
            raise ValueError('Invalid integration steps, magnitude bound or residual scale')

    @property
    def levels(self):
        fine = ('fine', self.fine_stride, self.fine_k)
        if 'coarsetofinest' in self.model:
            stages = [('coarse', self.coarse_stride, self.coarse_k), fine, ('finer', self.finer_stride, self.finer_k)]
            if self.coarsest_stage:
                stages = [('coarsest', self.coarsest_stride, self.coarsest_k)] + stages
            return stages + [('finest', 1, self.finest_k)] if self.finest_stage else stages
        if 'coarsetofine' in self.model:
            return [('coarse', self.coarse_stride, self.coarse_k), fine]
        return [fine]

    @property
    def stage_names(self):
        """Every stage that outputs a field, in order: the graph stages, then the dense refinement head."""
        refine = ['refine'] + [f'refine{index}' for index in range(2, self.refine_rounds + 1)]
        return [name for name, _, _ in self.levels] + (refine if self.refine_head != 'none' else [])

    def to_dict(self):
        return asdict(self)


@dataclass
class LossConfig:
    sim_loss: str = 'lncc'
    sim_alpha: float = 0.5
    lncc_window: int = 9
    lncc_windows: str = ''      # multi-scale LNCC: comma-separated odd windows, e.g. 9,5, averaged with equal weight; empty uses lncc_window alone
    lam_sim: float = 1.0
    lam_aux_sim: float = 0.25   # similarity of every intermediate cumulative field (deep supervision); inactive for one-stage models
    aux_sim_scale: int = 2
    lam_diff: float = 0.01
    lam_bend: float = 0.01
    stage_reg_weights: str = '1,1,1'   # multipliers on the diffusion/bending energy of the coarse, fine and finer stage fields before the stage mean (optionally a 4th for finest and a 5th for refine); 1,1,1 = plain mean
    physical_regularization: bool = False
    lam_jac: float = 0.02
    lam_cell_jac: float = 0.0
    jac_margin: float = 0.0
    jac_loss: str = 'all'
    lam_cap: float = 0.005
    lam_dice: float = 2.0
    dice_loss: str = 'hybrid'
    dice_w_coarse: float = 0.6
    dice_w_fine: float = 1.0
    dice_w_finer: float = 1.0
    dice_w_finest: float = 1.0
    dice_w_refine: float = 1.0
    dice_chunk: int = 4
    mask_similarity: bool = True
    checkpoint: bool = True
    lam_inverse: float = 0.0
    lam_sym: float = 0.0        # symmetric similarity: the fixed image warped by the inverse map against the moving image (SVF models; no second forward)
    inverse_mode: str = 'displacement'
    inverse_border: int = 2

    def __post_init__(self):
        finite_fields(self)
        if self.sim_loss not in ('lncc', 'mse', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind') or not 0 <= self.sim_alpha <= 1:
            raise ValueError('Invalid similarity configuration')
        if self.lncc_window < 1 or self.lncc_window % 2 != 1:
            raise ValueError('lncc_window must be a positive odd integer')
        windows = self.similarity_windows()
        if any(window < 1 or window % 2 != 1 for window in windows) or len(set(windows)) != len(windows):
            raise ValueError('lncc_windows must be distinct positive odd integers, e.g. 9,5')
        if self.dice_loss not in (*STAGE_NAMES, 'final', 'hybrid') or self.dice_chunk < 1:
            raise ValueError('Invalid Dice configuration')
        for name, value in asdict(self).items():
            if name.startswith(('lam_', 'dice_w_')) and value < 0:
                raise ValueError(f'{name} must be nonnegative')
        if self.jac_margin < 0 or self.aux_sim_scale < 1 or self.inverse_border < 0:
            raise ValueError('Invalid margin, auxiliary scale or inverse border')
        if self.jac_loss not in ('all', 'final') or self.inverse_mode not in ('displacement', 'gradient'):
            raise ValueError('Invalid Jacobian or inverse-consistency mode')
        if sum(value for name, value in asdict(self).items() if name.startswith('lam_')) <= 0:
            raise ValueError('At least one loss weight must be positive')
        weights = self.stage_values()
        if not 3 <= len(weights) <= len(STAGE_NAMES) or min(weights) < 0 or sum(weights) <= 0:
            raise ValueError('stage_reg_weights must be three to five nonnegative multipliers coarse,fine,finer[,finest[,refine]], not all zero')

    def similarity_windows(self):
        """LNCC window sizes in use: lncc_windows when given, otherwise the single lncc_window."""
        if not str(self.lncc_windows).strip():
            return (self.lncc_window,)
        try:
            return tuple(int(value) for value in str(self.lncc_windows).split(','))
        except ValueError:
            raise ValueError('lncc_windows must be comma-separated odd integers, e.g. 9,5') from None

    def stage_weights(self):
        """Multiplier per stage name; stages without an entry (finest, refine) use 1."""
        weights = dict(zip(STAGE_NAMES, (*self.stage_values(), 1.0, 1.0)))
        weights['coarsest'] = weights['coarse']   # the optional stage before coarse shares the coarse multiplier
        return weights

    def stage_values(self):
        try:
            return tuple(float(value) for value in str(self.stage_reg_weights).split(','))
        except ValueError:
            raise ValueError('stage_reg_weights must be comma-separated numbers, e.g. 1,1,0.3') from None

    def to_dict(self):
        return asdict(self)
