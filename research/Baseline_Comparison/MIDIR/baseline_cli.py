import argparse
import os
from pathlib import Path

from baseline_variants import LEARNED, family, variant_choices

CONVENTIONAL = ('NiftyReg', 'SyN', 'LDDMM', 'deedsBCV')
SIMILARITY_CHOICES = ('mse', 'lncc', 'hybrid', 'mi', 'nmi', 'ccre', 'ngf', 'mind')


def add_data(parser):
    parser.add_argument('--root-dir', default='.', help='Dataset root; relative image folders are resolved here')
    parser.add_argument('--dataset-json', default='dataset.json', help='Fallback manifest containing registration_train/val/test')
    for prefix, suffix in (('', 'Tr'), ('val-', 'Val'), ('test-', 'Ts')):
        for item in ('images', 'masks', 'labels'):
            parser.add_argument(f'--{prefix}{item}-dir', default=item + suffix, help=f'{prefix or "training-"}{item} folder')
    parser.add_argument('--cache-dir', default='rigid_cache', help='Reusable ANTs rigid cache')
    parser.add_argument('--device', default='cuda', help='Torch device: cuda, cuda:1, or cpu; SyN/deeds execute on CPU')
    parser.add_argument('--workers', type=int, default=0, help='DataLoader workers')
    parser.add_argument('--threads', type=int, default=4, help='CPU/ITK/OpenMP threads per process')
    parser.add_argument('--progress', action=argparse.BooleanOptionalAction, default=True, help='Show progress bars')


def add_preprocessing(parser):
    parser.add_argument('--prealign', choices=('none', 'rigid', 'deeds_affine', 'deeds_affine_zsearch'), default='none', help='Optional ANTs rigid or deeds linearBCV affine (deeds_affine_zsearch: with a head-to-foot start search) prealignment (deeds_affine.py)')
    parser.add_argument('--normalization', choices=('robust', 'minmax', 'zscore', 'none'), default='robust', help='Masked network/optimizer input normalization')
    parser.add_argument('--label-ids-json', help='JSON list of original label IDs, beginning with background 0')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')


def model_arguments(parser, model):
    if model == 'CycleMorph':
        parser.add_argument('--cycle-weight', type=float, default=0.1, help='Cycle reconstruction loss weight')
        parser.add_argument('--identity-weight', type=float, default=0.5, help='Identity reconstruction loss weight')
    if model in ('VoxelMorph-diff', 'TransMorph_diff'):
        parser.add_argument('--image-sigma', type=float, default=0.01, help='Probabilistic image likelihood scale')
        parser.add_argument('--prior-lambda', type=float, default=10., help='Probabilistic variance prior weight')
        parser.add_argument('--prior-lambda-mean', type=float, default=10., help='Probabilistic mean prior weight')
    if model in ('MIDIR', 'TransMorph_bspl'):
        parser.add_argument('--control-spacing', type=int, nargs=3, default=[3, 3, 3], help='B-spline control point spacing in voxels')
    if model in ('MIDIR', 'TransMorph_bspl', 'TransMorph_diff', 'VoxelMorph-diff'):
        parser.add_argument('--integration-steps', type=int, default=7, help='Scaling and squaring steps')
    if model == 'TransMorph_Bayes':
        parser.add_argument('--mc-samples', type=int, default=8, help='Dropout displacement samples averaged in validation/inference')
    if model == 'OTMorph':
        # Defaults: official scripts/train.sh (loss_alpha 10, OTsteps 100).
        parser.add_argument('--ot-alpha', type=float, default=10., help='Weight of the registration loss against the optimal-transport loss')
        parser.add_argument('--ot-steps', type=int, default=100, help='Training iterations per update of the transport critic')


def add_profiling(parser):
    parser.add_argument("--profile-macs", action=argparse.BooleanOptionalAction, default=True, help="Count supported-operation GMACs on the first step; no extra model forward")
    parser.add_argument("--warmup-steps", type=int, default=2, help="Untimed prediction passes before testing timing")


def add_variant(parser, model):
    parser.add_argument("--variant", choices=variant_choices(model), help="Exact supplied architecture; training uses entry default, testing restores checkpoint")
    parser.add_argument("--output-root", default="experiments", help="Parent of automatic variant/training or variant/testing folders")


def train_parser(model):
    parser = argparse.ArgumentParser(description=f'Train one {model} baseline', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_data(parser)
    add_preprocessing(parser)
    parser.add_argument('--train-pairs-json', help='Explicit registration_train JSON or plain pair list')
    parser.add_argument('--val-pairs-json', help='Explicit registration_val JSON or plain pair list')
    parser.add_argument('--train-ratio', type=float, default=1.0, help='Fraction of ordered training pairs retained')
    parser.add_argument('--train-limit', type=int, help='Use the first N training pairs')
    parser.add_argument('--val-limit', type=int, help='Use the first N validation pairs')
    parser.add_argument('--epochs', type=int, default=200, help='Maximum total epochs, including completed epochs on resume')
    parser.add_argument('--batch-size', type=int, default=1, help='Training batch size')
    parser.add_argument('--lr', type=float, default={'CycleMorph': 0.0002, 'OTMorph': 0.0002, 'TransMatch': 0.0004}.get(model, 0.0001), help='Initial learning rate')
    parser.add_argument('--smooth-weight', type=float, default=0.02, help='Native smoothness loss weight; unused by probabilistic variants')
    parser.add_argument('--sim-loss', choices=SIMILARITY_CHOICES, default='mse', help='Image similarity: mse (original objective), lncc, hybrid, mi, nmi, ccre, ngf (gradient orientation) or mind')
    parser.add_argument('--sim-weight', type=float, default=1.0, help='Multiplier on the image similarity term; probabilistic models keep their 1/image_sigma^2 scaling only for mse')
    parser.add_argument('--sim-alpha', type=float, default=0.5, help='Hybrid LNCC weight in [0,1]; MSE gets 1-alpha')
    parser.add_argument('--lncc-window', type=int, default=9, help='Positive odd LNCC window length for lncc/hybrid')
    parser.add_argument('--dice-weight', '--lam-dice', type=float, default=0.0, help='Additional moving-to-fixed soft Dice supervision (weakly supervised track); the default 0 is the unsupervised objective')
    parser.add_argument('--dice-chunk-size', type=int, default=4, help='Foreground labels warped per Dice chunk')
    parser.add_argument('--val-every', type=int, default=1, help='Validate every N epochs and at the last epoch')
    parser.add_argument('--patience', type=int, default=10, help='Consecutive validation checks without improvement; 0 disables early stopping')
    from training_control import add_control_arguments
    add_control_arguments(parser)
    parser.add_argument('--no-dice-loss', action='store_const', const=0.0, dest='dice_weight', default=argparse.SUPPRESS)
    parser.add_argument('--resume', nargs='?', const='auto', default='auto', help='auto resumes output-dir/last.pt; or provide a checkpoint path')
    parser.add_argument('--no-resume', action='store_const', const=None, dest='resume', help='Require a fresh output directory')
    parser.add_argument('--output-dir', default=None, help='Explicit training directory; otherwise output-root/selected-variant/training (legacy VoxelMorph default preserved)')
    model_arguments(parser, family(model))
    add_variant(parser, model)
    add_profiling(parser)
    return parser


def infer_parser(model):
    parser = argparse.ArgumentParser(description=f'Evaluate {model}: moving to fixed', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_data(parser)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='test', help='Select manifest key and image folders')
    parser.add_argument('--test-pairs-json', '--pairs-json', dest='pairs_json', help='Explicit pairs JSON for the selected split')
    parser.add_argument('--limit', type=int, help='Evaluate the first N pairs')
    parser.add_argument('--labels', action=argparse.BooleanOptionalAction, default=True, help='Read segmentation labels and compute label metrics')
    parser.add_argument('--cell-metrics', action=argparse.BooleanOptionalAction, default=False, help='Compute the optional six-tetrahedron cell folding metric')
    parser.add_argument('--output-dir', default=None if model in LEARNED else f'experiments/{model}/testing', help='Parent for a new run_*; learned default: output-root/checkpoint-variant/testing')
    if model in LEARNED:
        add_variant(parser, model)
        add_profiling(parser)
        parser.add_argument('--checkpoint', required=True, help='Own model training/best.pt checkpoint')
        parser.add_argument('--allow-training-subjects', action='store_true', help='Allow diagnostic evaluation on training subjects')
    else:
        add_preprocessing(parser)
        if model == 'NiftyReg':
            parser.add_argument('--niftyreg-bin', default=os.environ.get('NIFTYREG_BIN', str(Path.home()/'software/niftyreg-install-cuda/bin')), help='NiftyReg executable directory')
            parser.add_argument('--platform', type=int, choices=(0, 1), default=1, help='NiftyReg platform: 0 CPU, 1 CUDA')
            parser.add_argument('--gpu-id', type=int, default=0, help='NiftyReg CUDA device index')
            # Defaults: TransMorph (Chen et al., MedIA 2022) inter-patient brain setting: SSD, bending 0.0002, 3 levels x 300 iterations.
            parser.add_argument('--similarity', choices=('ssd', 'nmi'), default='ssd', help='reg_f3d similarity; nmi (reg_f3d default) for multi-modal pairs')
            parser.add_argument('--bending-weight', type=float, default=0.0002, help='reg_f3d bending energy penalty')
            parser.add_argument('--levels', type=int, default=3, help='reg_f3d pyramid levels')
            parser.add_argument('--max-iterations', type=int, default=300, help='reg_f3d iterations per level')
        elif model == 'SyN':
            # Defaults: TransMorph brain setting: MSQ, Gaussian smoothing 3, three scales of 180, 80 and 40 iterations.
            parser.add_argument('--syn-iterations', type=int, nargs='+', default=[180, 80, 40], help='SyN iterations per multiresolution level')
            parser.add_argument('--syn-metric', choices=('meansquares', 'CC', 'mattes', 'demons'), default='meansquares', help='SyN image similarity metric')
            parser.add_argument('--grad-step', type=float, default=.2, help='SyN update step')
            parser.add_argument('--flow-sigma', type=float, default=3., help='SyN update-field smoothing')
            parser.add_argument('--total-sigma', type=float, default=0., help='SyN total-field smoothing')
        elif model == 'LDDMM':
            # Defaults: TransMorph brain setting: kernel size 5, power 2, matching coefficient 4, regularization coefficient 10, 500 iterations.
            for flag, default, kind, help_text in (
                ('a', 5., float, 'Kernel length scale'), ('p', 2, int, 'Kernel exponent'),
                ('niter', 500, int, 'Per-pair optimization iterations'), ('epsilon', .005, float, 'Gradient descent step'),
                ('sigma', 4., float, 'Image matching scale'), ('sigmaR', 10., float, 'Regularization scale'),
                ('nt', 5, int, 'Velocity time steps'), ('v-scale', 1., float, 'Velocity grid scale'),
                ('intensity-scale', 255., float, 'Multiply the [0, 1] images before LDDMM: sigma and epsilon are in 8-bit intensity units; at 1 the velocity never moves')):
                parser.add_argument('--'+flag, default=default, type=kind, help=help_text)
        elif model == 'deedsBCV':
            parser.add_argument('--deeds-bin', default=os.environ.get('DEEDS_BIN', str(Path.home()/'software/deedsBCV')), help='deedsBCV executable directory')
            # Defaults: TransMorph brain setting (grid 6x5x4x3x2, radius 6x5x4x3x2, quantization 5x4x3x2x1); abdomen recipes pass 8x7x6x5x4.
            parser.add_argument('--grid-spacing', type=int, nargs='+', default=[6,5,4,3,2], help='Grid spacing by level')
            parser.add_argument('--search-radius', type=int, nargs='+', default=[6,5,4,3,2], help='Search radius by level')
            parser.add_argument('--quantisation', type=int, nargs='+', default=[5,4,3,2,1], help='Displacement quantization by level')
            parser.add_argument('--regularisation', type=float, default=1.6, help='deeds regularization strength')
            parser.add_argument('--isotropic-spacing', type=float, help='Registration spacing; default: minimum fixed voxel spacing')
    return parser


def validate_arguments(args, training=False):
    import math
    if getattr(args, 'warmup_steps', 0) < 0:
        raise ValueError('warmup-steps must be nonnegative')
    if args.workers < 0 or args.threads < 1:
        raise ValueError('workers must be nonnegative and threads must be positive')
    for key, value in vars(args).items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'{key} must be finite')
    if training:
        if min(args.epochs, args.batch_size, args.val_every, args.dice_chunk_size) < 1 or args.lr <= 0:
            raise ValueError('Epochs, batch size, validation interval, Dice chunk size and learning rate must be positive')
        if min(args.patience, args.min_delta, args.smooth_weight, args.dice_weight) < 0:
            raise ValueError('Patience and loss weights must be nonnegative')
        if args.sim_weight <= 0 or not 0 <= args.sim_alpha <= 1 or args.lncc_window < 1 or args.lncc_window % 2 != 1:
            raise ValueError('sim-weight must be positive, sim-alpha in [0,1] and lncc-window a positive odd integer')
    for key in ('niter', 'nt', 'p', 'max_iterations'):
        if hasattr(args, key) and getattr(args, key) < 1:
            raise ValueError(f'{key} must be positive')
    for key in ('a', 'epsilon', 'sigma', 'sigmaR', 'v_scale', 'grad_step', 'regularisation', 'isotropic_spacing'):
        if getattr(args, key, None) is not None and getattr(args, key) <= 0:
            raise ValueError(f'{key} must be positive')
    for key in ('grid_spacing', 'quantisation'):
        if hasattr(args, key) and any(value < 1 for value in getattr(args, key)):
            raise ValueError(f'{key} values must be positive')
    for key in ('syn_iterations', 'search_radius'):
        if hasattr(args, key) and any(value < 0 for value in getattr(args, key)):
            raise ValueError(f'{key} values must be nonnegative')
    for key in ('bending_weight', 'flow_sigma', 'total_sigma', 'gpu_id'):
        if hasattr(args, key) and getattr(args, key) < 0:
            raise ValueError(f'{key} must be nonnegative')
    if getattr(args, 'mc_samples', 1) < 1:
        raise ValueError('MC samples must be positive')
    for key in ('limit', 'train_limit', 'val_limit'):
        if getattr(args, key, None) is not None and getattr(args, key) < 1:
            raise ValueError(f'{key} must be positive')


def configure_threads(args):
    for key in ('OMP_NUM_THREADS', 'ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = str(args.threads)
