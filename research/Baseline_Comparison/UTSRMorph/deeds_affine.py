"""deeds linearBCV affine prealignment (--prealign deeds_affine), shared by VoteMorph and every baseline.

linearBCV (tools/deeds/README.md) estimates one affine per pair from MIND-SSC features, which works across CT and MR.
Its matrix is stored once per pair in <root>/prealign_deeds_affine/ so every method, cache folder and machine uses the
same transform. registration_data.py converts it to an ANTs affine (fixed LPS point -> moving LPS point) and then
follows the rigid path: cached prealigned volumes, and the composed native-space warp at test time.

Precompute all pairs in parallel before training (otherwise each missing matrix is estimated when the data load):
    python deeds_affine.py --root-dir ROOT --pairs-json ROOT/registration_train.json ROOT/registration_val.json ... --workers 6

--prealign deeds_affine_zsearch (add --mode deeds_affine_zsearch above) is the same affine with a head-to-foot start
search: linearBCV searches only a few voxels per level, so a pair whose organs sit 30-70 mm apart along the body axis
(AbdomenMRCT: 8 of 20 unpaired test pairs started below Dice 0.2) keeps that offset. The moving image is shifted by each
of ZSEARCH_SHIFTS_MM along the head-to-foot axis, linearBCV runs from every start, the shift is composed into its matrix
and the result with the best label-free score is stored (mutual information high and MIND-SSC difference low inside
both body regions). Its matrices live in their own folder, so deeds_affine stays as it was.
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

MATRIX_DIR = 'prealign_deeds_affine'
MATRIX_DIRS = {'deeds_affine': MATRIX_DIR, 'deeds_affine_zsearch': 'prealign_deeds_affine_zsearch'}   # one folder per mode
ZSEARCH_SHIFTS_MM = (-80.0, -40.0, 0.0, 40.0, 80.0)
BODY_THRESHOLD = 0.02   # fraction of the image maximum that counts as body
IMAGE_DIRS = ('imagesTr', 'imagesVal', 'imagesTs')


def linear_bcv():
    for candidate in (os.environ.get('LINEARBCV'), shutil.which('linearBCV')):
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    for parent in Path(__file__).resolve().parents:
        candidate = parent / 'tools' / 'deeds' / 'linearBCV'
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError('--prealign deeds_affine needs the linearBCV binary: set LINEARBCV, put it on PATH, '
                            'or build it into tools/deeds (see tools/deeds/README.md)')


def matrix_path(root, pair, mode='deeds_affine'):
    stem = lambda name: name.split('.nii')[0]
    return Path(root) / MATRIX_DIRS[mode] / f"{stem(pair['moving'])}__to__{stem(pair['fixed'])}.txt"


def estimate(fixed_path, moving_path, output):
    """Run linearBCV (fixed and moving must share one voxel grid) and store its matrix atomically."""
    with tempfile.TemporaryDirectory(prefix='deeds_affine_') as temporary:
        subprocess.run([linear_bcv(), '-F', str(fixed_path), '-M', str(moving_path), '-O', f'{temporary}/affine'],
                       check=True, capture_output=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        partial = output.with_name(f'{output.name}.{os.getpid()}.partial')   # one per process: concurrent estimates never mix
        shutil.copyfile(f'{temporary}/affine_matrix.txt', partial)
        os.replace(partial, output)


def mind_ssc(image, dilation=1, radius=1):
    """MIND-SSC descriptor (12 channels) of a 3-D array, as in model/losses.py."""
    from scipy.ndimage import uniform_filter
    six = [(0, 1, 1), (1, 1, 0), (1, 0, 1), (1, 1, 2), (2, 1, 1), (1, 2, 1)]
    pairs = [(six[i], six[j]) for i in range(6) for j in range(i + 1, 6)
             if sum((a - b) ** 2 for a, b in zip(six[i], six[j])) == 2]
    d = dilation
    padded = np.pad(image, d, mode='edge')
    shifted = lambda o: padded[tuple(slice(d + (c - 1) * d, d + (c - 1) * d + n) for c, n in zip(o, image.shape))]
    distances = np.stack([uniform_filter((shifted(a) - shifted(b)) ** 2, 2 * radius + 1, mode='nearest')
                          for a, b in pairs]).astype(np.float32)
    distances -= distances.min(0, keepdims=True)
    variance = distances.mean(0, keepdims=True)
    variance = np.clip(variance, variance.mean() * 1e-3, variance.mean() * 1e3) + 1e-6
    descriptor = np.exp(-distances / variance)
    return descriptor / descriptor.max(0, keepdims=True)


def mutual_information(a, b, bins=48):
    histogram, _, _ = np.histogram2d(a, b, bins=bins, range=[[0, 1], [0, 1]])
    p = histogram / max(histogram.sum(), 1)
    entropy = lambda q: float(-(q[q > 0] * np.log(q[q > 0])).sum())
    return entropy(p.sum(1)) + entropy(p.sum(0)) - entropy(p)


def body_mask(image_path, volume):
    """The dataset's body mask of an image (masksTr/Val/Ts beside imagesTr/Val/Ts), else a threshold of the image."""
    image_path = Path(image_path)
    mask_path = image_path.parent.parent / image_path.parent.name.replace('images', 'masks') / image_path.name
    if 'images' in image_path.parent.name and mask_path.is_file():
        import nibabel as nib
        mask = np.asarray(nib.load(str(mask_path)).dataobj) > 0
        if mask.shape == volume.shape:
            return mask
    return volume > BODY_THRESHOLD * max(float(volume.max()), 1e-6)


def alignment_scores(fixed, moving, written, fixed_body=None, moving_body=None):
    """Label-free quality of a written matrix: (mutual information, MIND-SSC difference), both inside the overlap of
    the fixed body and the warped moving body. Images are scaled by their maximum first."""
    from scipy.ndimage import affine_transform
    fixed, moving = fixed / max(float(fixed.max()), 1e-6), moving / max(float(moving.max()), 1e-6)
    fixed_body = fixed > BODY_THRESHOLD if fixed_body is None else fixed_body
    moving_body = moving > BODY_THRESHOLD if moving_body is None else moving_body
    x = np.asarray(written, dtype=np.float64).T
    warp = lambda volume: affine_transform(volume, x[:3, :3], offset=x[:3, 3], order=1, mode='constant', cval=0.0)
    warped = warp(moving)
    overlap = fixed_body & (warp(moving_body.astype(np.float32)) > 0.5)
    if overlap.sum() < 1000:
        return -np.inf, np.inf
    half = (slice(None, None, 2),) * 3
    difference = ((mind_ssc(fixed[half]) - mind_ssc(warped[half])) ** 2).mean(0)
    return mutual_information(fixed[overlap], warped[overlap]), float(difference[overlap[half]].mean())


def select_start(scores):
    """Index of the best start: highest z-score of mutual information minus z-score of the MIND-SSC difference."""
    mi, mind = (np.array([s[i] for s in scores], dtype=np.float64) for i in (0, 1))
    usable = np.isfinite(mi) & np.isfinite(mind)
    if usable.sum() < 2:
        return int(np.argmax(usable)) if usable.any() else 0
    z = lambda v: (v - v[usable].mean()) / (v[usable].std() + 1e-9)
    return int(np.argmax(np.where(usable, z(mi) - z(mind), -np.inf)))


def estimate_zsearch(fixed_path, moving_path, output, shifts_mm=ZSEARCH_SHIFTS_MM):
    """linearBCV from several head-to-foot starts; store the matrix with the best label-free score.

    Start k shifts the moving image by s voxels along the head-to-foot array axis, moving'(j) = moving(j + s e), so the
    matrix linearBCV writes for (fixed, moving') samples moving at X' i + s e: the shift is added to the translation
    row of the written matrix (written = X.T). A log of all starts is kept beside the matrices in log/."""
    import nibabel as nib
    fixed_image, moving_image = nib.load(str(fixed_path)), nib.load(str(moving_path))
    fixed = np.asarray(fixed_image.dataobj, dtype=np.float32)
    moving = np.asarray(moving_image.dataobj, dtype=np.float32)
    axis = int(np.argmax(np.abs(moving_image.affine[2, :3])))            # array axis closest to world z (head-foot)
    spacing = float(np.linalg.norm(moving_image.affine[:3, axis]))
    fixed_body, moving_body = body_mask(fixed_path, fixed), body_mask(moving_path, moving)
    candidates = []
    with tempfile.TemporaryDirectory(prefix='deeds_affine_') as temporary:
        for shift in sorted({int(round(mm / spacing)) for mm in shifts_mm}):
            shifted = np.zeros_like(moving)
            source = [slice(None)] * 3
            target = [slice(None)] * 3
            if shift > 0:
                source[axis], target[axis] = slice(shift, None), slice(None, -shift)
            elif shift < 0:
                source[axis], target[axis] = slice(None, shift), slice(-shift, None)
            shifted[tuple(target)] = moving[tuple(source)]
            nib.save(nib.Nifti1Image(shifted, moving_image.affine, moving_image.header), f'{temporary}/moving.nii.gz')
            subprocess.run([linear_bcv(), '-F', str(fixed_path), '-M', f'{temporary}/moving.nii.gz', '-O', f'{temporary}/affine'],
                           check=True, capture_output=True)
            written = np.loadtxt(f'{temporary}/affine_matrix.txt')
            written[3, axis] += shift
            candidates.append((shift, written, alignment_scores(fixed, moving, written, fixed_body, moving_body)))
    best = select_start([scores for _, _, scores in candidates])
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f'{output.name}.{os.getpid()}.partial')
    np.savetxt(partial, candidates[best][1], fmt='%.8g', delimiter='  ')
    os.replace(partial, output)
    log = output.parent / 'log' / (output.stem + '.json')
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps({'axis': axis, 'spacing_mm': spacing, 'chosen_shift_voxels': candidates[best][0],
                               'starts': [{'shift_voxels': s, 'mutual_information': float(mi), 'mind_difference': float(md),
                                           'matrix': w.tolist()} for s, w, (mi, md) in candidates]}))


def matrix(root, images_dir, pair, mode='deeds_affine'):
    """The pair's stored matrix, estimated now if missing. Returns (4x4 array as written by linearBCV, file)."""
    path = matrix_path(root, pair, mode)
    if not path.is_file():
        print(f'Estimating {mode} for {pair} (precompute with deeds_affine.py to run all pairs in parallel)', flush=True)
        run = estimate_zsearch if mode == 'deeds_affine_zsearch' else estimate
        run(Path(root) / images_dir / pair['fixed'], Path(root) / images_dir / pair['moving'], path)
    return np.loadtxt(path), path


def itk_affine(written, fixed_affine, moving_affine):
    """ITK matrix M and translation c with moving_LPS = M @ fixed_LPS + c.

    applyBCV reads the written matrix transposed (X = written.T) and, for fixed voxel index i (NIfTI array axes),
    samples the moving image at X[:3, :3] @ i + X[:3, 3]."""
    lps = np.diag([-1.0, -1.0, 1.0])
    x = np.asarray(written, dtype=np.float64).T
    a, t = x[:3, :3], x[:3, 3]
    fixed_basis, fixed_origin = lps @ fixed_affine[:3, :3], lps @ fixed_affine[:3, 3]
    moving_basis, moving_origin = lps @ moving_affine[:3, :3], lps @ moving_affine[:3, 3]
    to_fixed_index = np.linalg.inv(fixed_basis)
    m = moving_basis @ a @ to_fixed_index
    c = moving_basis @ (t - a @ to_fixed_index @ fixed_origin) + moving_origin
    return m, c


def write_transform(written, fixed_affine, moving_affine, path):
    import ants
    m, c = itk_affine(written, fixed_affine, moving_affine)
    transform = ants.create_ants_transform(transform_type='AffineTransform', dimension=3, matrix=m,
                                           translation=c, center=(0.0, 0.0, 0.0))
    ants.write_transform(transform, str(path))


def _find(root, name):
    for folder in IMAGE_DIRS:
        if (Path(root) / folder / name).is_file():
            return Path(root) / folder / name
    raise FileNotFoundError(f'{name} is in none of {IMAGE_DIRS} under {root}')


def _estimate_pair(job):
    root, pair, mode = job
    path = matrix_path(root, pair, mode)
    if not path.is_file():
        run = estimate_zsearch if mode == 'deeds_affine_zsearch' else estimate
        run(_find(root, pair['fixed']), _find(root, pair['moving']), path)
    return str(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Precompute the deeds linearBCV affine of every pair (--prealign deeds_affine)')
    parser.add_argument('--root-dir', required=True)
    parser.add_argument('--pairs-json', nargs='+', required=True, help='Pair files; every list inside each file is used')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads', type=int, default=2, help='OpenMP threads per linearBCV run')
    parser.add_argument('--mode', choices=tuple(MATRIX_DIRS), default='deeds_affine',
                        help='deeds_affine_zsearch: head-to-foot start search (about five linearBCV runs per pair)')
    args = parser.parse_args(argv)
    os.environ['OMP_NUM_THREADS'] = str(args.threads)
    pairs = []
    for file in args.pairs_json:
        for value in json.loads(Path(file).read_text()).values():
            pairs += [{'fixed': p['fixed'], 'moving': p['moving']} for p in value]
    pairs = list({(p['fixed'], p['moving']): p for p in pairs}.values())
    todo = [p for p in pairs if not matrix_path(args.root_dir, p, args.mode).is_file()]
    print(f'{len(pairs)} pairs, {len(pairs) - len(todo)} already estimated, {len(todo)} to run (binary {linear_bcv()})', flush=True)
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        for done, _ in enumerate(pool.imap_unordered(_estimate_pair, [(args.root_dir, p, args.mode) for p in todo]), start=1):
            if done % 20 == 0 or done == len(todo):
                print(f'{done}/{len(todo)}', flush=True)


if __name__ == '__main__':
    main()
