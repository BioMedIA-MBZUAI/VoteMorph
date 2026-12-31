import argparse
from dataclasses import fields

from configuration_data import LossConfig, MODEL_NAMES, ModelConfig
from pair_selection import ROOT_DIR


def add_data_arguments(parser):
    parser.add_argument('--root-dir', default=ROOT_DIR)
    parser.add_argument('--images-dir', default='imagesTr')
    parser.add_argument('--masks-dir', default='masksTr')
    parser.add_argument('--labels-dir', default='labelsTr')
    parser.add_argument('--val-images-dir', default='imagesVal')
    parser.add_argument('--val-masks-dir', default='masksVal')
    parser.add_argument('--val-labels-dir', default='labelsVal')
    parser.add_argument('--dataset-json', default='dataset.json')
    parser.add_argument('--cache-dir', default='rigid_cache')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--workers', type=int, default=4, help='Data-loading processes; loading then overlaps the GPU step. 0 loads in the training process. The data are the same either way')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--precision', choices=('auto', 'float32', 'float16', 'bfloat16'), default='auto')


def add_dataclass_arguments(parser, cls, skip=()):
    for field in fields(cls):
        if field.name in skip:
            continue
        name = '--' + field.name.replace('_', '-')
        if isinstance(field.default, bool):
            parser.add_argument(name, action=argparse.BooleanOptionalAction, default=field.default)
        else:
            parser.add_argument(name, type=type(field.default), default=field.default)


def add_progress_arguments(parser):
    parser.add_argument('--progress', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--progress-interval', type=float, default=1.0,
                        help='Minimum seconds between terminal progress updates; logs use at least 30 seconds')


def training_parser(default_model=None):
    parser = argparse.ArgumentParser(description='Full-volume, single-device VoteMorph training')
    parser.add_argument('--model', type=lambda s: s.replace('votemorph_', 'votemorph_'), choices=MODEL_NAMES, default=default_model or 'votemorph_svf')
    add_data_arguments(parser)
    add_progress_arguments(parser)
    add_dataclass_arguments(parser, ModelConfig, skip=('model',))
    add_dataclass_arguments(parser, LossConfig)
    parser.add_argument('--profile-macs', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--train-pairs-json')
    parser.add_argument('--val-pairs-json')
    parser.add_argument('--train-pair-source', choices=('adjacent', 'registration_train'), default='registration_train')
    parser.add_argument('--train-ratio', type=float, default=1.0)
    parser.add_argument('--train-limit', type=int)
    parser.add_argument('--val-limit', type=int)
    parser.add_argument('--prealign', choices=('rigid', 'none', 'deeds_affine', 'deeds_affine_zsearch'), default='rigid', help='ANTs rigid, none (one grid), deeds linearBCV affine, or the same with a head-to-foot start search (deeds_affine.py)')
    parser.add_argument('--normalization', choices=('none', 'minmax', 'robust', 'zscore'), default='none')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--val-every', type=int, default=1)
    parser.add_argument('--save-every', type=int, default=10)
    parser.add_argument('--patience', type=int, default=10)
    from training_control import add_control_arguments
    add_control_arguments(parser)
    parser.add_argument('--dice-weight', type=float, dest='lam_dice', default=argparse.SUPPRESS, help='Alias for --lam-dice; zero disables training segmentation supervision')
    parser.add_argument('--no-dice-loss', action='store_const', const=0.0, dest='lam_dice', default=argparse.SUPPRESS)
    parser.add_argument('--label-ids-json')
    parser.add_argument('--cell-metrics', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--train-metrics', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--augment', action=argparse.BooleanOptionalAction, default=False,
                        help='Training augmentation on the GPU: the same random flips and small affine for both images, masks and labels; independent gamma and bias field per image')
    parser.add_argument('--augment-strength', type=float, default=1.0, help='Scales every augmentation range (1 = up to 5 degrees, scale within 0.95-1.05, gamma exp(+-0.3), bias field sd 0.1)')
    parser.add_argument('--resume', nargs='?', const='auto', default='auto')
    parser.add_argument('--no-resume', action='store_const', const=None, dest='resume')
    parser.add_argument('--output-dir')
    return parser


class InferenceParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        parsed = super().parse_args(args, namespace)
        try:
            return resolve_inference_pairs(parsed)
        except ValueError as error:
            self.error(str(error))


def inference_parser(default_model=None):
    parser = InferenceParser(description='Full-volume moving-to-fixed VoteMorph inference and evaluation')
    add_data_arguments(parser)
    add_progress_arguments(parser)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--warmup-steps', type=int, default=2)
    parser.add_argument('--profile-macs', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--model', type=lambda s: s.replace('votemorph_', 'votemorph_'), choices=MODEL_NAMES, default=default_model)
    parser.add_argument('--split', choices=('val', 'test', 'train'),
                        help='Default: val, or test when --test-pairs-json is supplied')
    manifests = parser.add_mutually_exclusive_group()
    manifests.add_argument('--pairs-json', help='Pair manifest for the selected split')
    manifests.add_argument('--test-pairs-json', help='Test pair manifest; selects --split test automatically')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--output-dir')
    parser.add_argument('--without-labels', action='store_true')
    parser.add_argument('--allow-training-subjects', action='store_true')
    parser.add_argument('--query-chunk', type=int)
    parser.add_argument('--symmetric', action='store_true',
                        help='Symmetric inference (SVF models): average the forward field with the exact inverse of the reverse (fixed-to-moving) prediction; two network passes per pair')
    parser.add_argument('--cell-metrics', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--test-images-dir', default='imagesTs')
    parser.add_argument('--test-masks-dir', default='masksTs')
    parser.add_argument('--test-labels-dir', default='labelsTs')
    return parser


def resolve_inference_pairs(args):
    if args.test_pairs_json is not None:
        if args.split not in (None, 'test'):
            raise ValueError('--test-pairs-json requires the test split; use --pairs-json for validation or training pairs')
        args.pairs_json = args.test_pairs_json
        args.split = 'test'
    elif args.split is None:
        args.split = 'val'
    return args
