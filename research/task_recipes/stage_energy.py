"""Per-stage regularisation energies of a VoteMorph checkpoint on validation pairs.

Run from the VoteMorph code directory:
  python stage_energy.py --checkpoint best.pt --root-dir <dataset> --split val --limit 8 --device cuda:0 \
      --model votemorph_coarsetofinest_svf
Reports, per stage, the diffusion and bending energies of the stage field (what the loss regularises),
their share of the averaged loss term, the field magnitudes, and the same energies of the composed displacement.
"""
import sys
import numpy as np
import torch

from votemorph_cli import inference_parser
from configuration_data import ModelConfig
from model import make_model
from model.losses import diffusion_energy, bending_energy
from pair_selection import select_pairs, validation_directories
from registration_common import (autocast_context, loader_for, move_batch, read_checkpoint, setup_runtime, model_forward)
from registration_data import RegistrationPairs


def main():
    parser = inference_parser()
    arguments = sys.argv[1:]
    args = parser.parse_args(arguments)
    args.explicit_options = [v.split('=')[0] for v in arguments if v.startswith('--')]
    payload = read_checkpoint(args.checkpoint)
    config = payload['config']
    explicit = set(args.explicit_options)
    for name, value in config.get('data', {}).items():
        if '--' + name.replace('_', '-') not in explicit:
            setattr(args, name, value)
    model_config = ModelConfig(**config['model'])
    preprocessing = config['preprocessing']
    loss_config = config.get('loss', {})
    print('checkpoint epoch', payload['epoch'], '| best dice', payload.get('best_dice'))
    print('loss config:', {k: loss_config[k] for k in loss_config if k.startswith('lam_') or k in ('jac_loss',)})
    device, dtype, precision = setup_runtime(args, preprocessing['seed'])
    split = args.split or 'val'
    pairs = select_pairs(args, split, args.pairs_json, limit=args.limit)
    if split == 'val':
        args = validation_directories(args)
    dataset = RegistrationPairs(args, pairs, preprocessing, require_labels=False)
    loader = loader_for(dataset, args)
    model = make_model(model_config).to(device)
    model.load_state_dict(payload['state_dict'], strict=True)
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in loader:
            batch = move_batch(batch, device)
            with autocast_context(device, dtype):
                output = model_forward(model, batch, False)
            names = output['stage_names']
            fields = [f.float() for f in output['regularization_fields']]
            stages = [f.float() for f in output['stage_displacements']]
            U = output['U_dense'].float()
            row = {}
            for name, field, disp in zip(names, fields, stages):
                mag = field.norm(dim=1)
                row[f'{name}/diff'] = float(diffusion_energy(field))
                row[f'{name}/bend'] = float(bending_energy(field))
                row[f'{name}/|v| mean'] = float(mag.mean())
                row[f'{name}/|v| p99'] = float(torch.quantile(mag.flatten()[::97], 0.99))
                row[f'{name}/|U_composed| mean'] = float(disp.norm(dim=1).mean())
            row['composed/diff'] = float(diffusion_energy(U))
            row['composed/bend'] = float(bending_energy(U))
            row['composed/|U| mean'] = float(U.norm(dim=1).mean())
            rows.append(row)
            print(f'pair {len(rows)}: ' + ', '.join(f'{k} {v:.3g}' for k, v in row.items() if k.endswith('/diff')), flush=True)
            del output, fields, stages, U, batch
    keys = list(rows[0])
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    print(f'\nMean over {len(rows)} {split} pairs (fields in voxels):')
    for k in keys:
        print(f'  {k:28s} {mean[k]:.5g}')
    names = [k.split('/')[0] for k in keys if k.endswith('/diff') and not k.startswith('composed')]
    for term in ('diff', 'bend'):
        total = sum(mean[f'{n}/{term}'] for n in names)
        shares = ', '.join(f'{n} {100 * mean[f"{n}/{term}"] / total:.1f}%' for n in names)
        lam = loss_config.get('lam_' + term)
        print(f'\n{term}: share of the stage-averaged loss term -> {shares}')
        print(f'      loss value as trained = lam {lam} x mean over stages {total / len(names):.5g} = {lam * total / len(names):.5g}'
              f' | same energy on the composed field = {mean[f"composed/{term}"]:.5g}')


if __name__ == '__main__':
    main()
