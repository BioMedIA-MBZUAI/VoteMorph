"""Register one pair with the released uniGradICON weights; runs in the separate unigradicon environment.

Writes the displacement on the fixed grid (LPS millimetres, array order x,y,z,component) and the model seconds.
Pre-processing and registration are the released command-line path (unigradicon.preprocess + register_pair).
"""
import argparse
import json
import time

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fixed', required=True); p.add_argument('--moving', required=True)
    p.add_argument('--modality', choices=('mri', 'ct'), default='mri')
    p.add_argument('--io-iterations', type=int, default=0, help='Instance-optimisation steps; 0 = zero-shot network output')
    p.add_argument('--io-lr', type=float, default=2e-5)
    p.add_argument('--model', choices=('unigradicon', 'multigradicon'), default='unigradicon')
    p.add_argument('--displacement-out', required=True); p.add_argument('--timing-out', required=True)
    args = p.parse_args()
    import itk
    import torch
    import icon_registration.itk_wrapper
    import unigradicon
    fixed, moving = itk.imread(args.fixed), itk.imread(args.moving)
    net = unigradicon.get_model_from_model_zoo(args.model, unigradicon.make_sim('lncc'))
    started = time.perf_counter()
    phi_AB, _ = icon_registration.itk_wrapper.register_pair(
        net, unigradicon.preprocess(moving, args.modality), unigradicon.preprocess(fixed, args.modality),
        finetune_steps=args.io_iterations or None, learning_rate=args.io_lr)
    if torch.cuda.is_available(): torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    field = itk.transform_to_displacement_field_filter(phi_AB, reference_image=fixed, use_reference_image=True)
    array = np.transpose(itk.array_from_image(field), (2, 1, 0, 3)).astype(np.float32)   # itk arrays are z,y,x
    np.save(args.displacement_out, array)
    json.dump(dict(model_seconds=seconds, io_iterations=args.io_iterations, model=args.model,
                   unigradicon=getattr(unigradicon, '__version__', None), torch=torch.__version__), open(args.timing_out, 'w'))


if __name__ == '__main__':
    main()
