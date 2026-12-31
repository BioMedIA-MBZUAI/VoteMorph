import json
from pathlib import Path


def make_synthetic_dataset(root, shape=(24, 28, 24)):
    import nibabel as nib
    import numpy as np
    from scipy.ndimage import shift
    root = Path(root)
    for suffix in ('Tr', 'Val', 'Ts'):
        for prefix in ('images', 'masks', 'labels'):
            (root / (prefix + suffix)).mkdir(parents=True, exist_ok=True)
    coordinates = np.stack(np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing='ij'))
    radius = np.sum(coordinates ** 2, axis=0)
    mask = radius < 0.8
    first = np.sum((coordinates - np.array([-.25, 0, 0])[:, None, None, None]) ** 2, axis=0) < 0.15
    second = np.sum((coordinates - np.array([.35, .2, 0])[:, None, None, None]) ** 2, axis=0) < 0.08
    labels = np.where(first, 1, np.where(second, 2, 0)).astype(np.int16)
    image = ((np.exp(-3 * radius) + 0.3 * first + 0.6 * second + 0.05 * coordinates[1]) * mask).astype(np.float32)
    affine = np.array([[0, -1.5, 0, 12], [1.25, 0, 0, -8], [0, 0, 2, 3], [0, 0, 0, 1]], dtype=float)
    train_ids, val_ids, test_ids = [1, 2, 3, 4], [5, 6, 7], [8, 9, 10]
    names = {}
    for index, subject in enumerate(train_ids + val_ids + test_ids):
        filename = f'subject_{subject:04d}.nii.gz'
        names[subject] = filename
        suffix = 'Tr' if subject in train_ids else 'Val' if subject in val_ids else 'Ts'
        offset = ((index % 3) - 1, ((index // 3) % 3) - 1, index % 2)
        for folder, values, order, dtype in (('images' + suffix, image, 1, np.float32),
                                             ('masks' + suffix, mask, 0, np.uint8),
                                             ('labels' + suffix, labels, 0, np.int16)):
            shifted = shift(values.astype(np.float32), offset, order=order, mode='constant', cval=0, prefilter=False)
            output = nib.Nifti1Image(shifted.astype(dtype), affine)
            output.header.set_xyzt_units('mm')
            nib.save(output, str(root / folder / filename))
    def pairs(ids):
        return [{'fixed': names[first], 'moving': names[second]} for first, second in zip(ids, ids[1:])]
    description = {
        'training': [{'image': './imagesTr/' + names[index]} for index in train_ids],
        'validation': [{'image': './imagesVal/' + names[index]} for index in val_ids],
        'test': [{'image': './imagesTs/' + names[index]} for index in test_ids],
        'registration_train': pairs(train_ids), 'registration_val': pairs(val_ids),
        'registration_test': pairs(test_ids),
    }
    (root / 'dataset.json').write_text(json.dumps(description, indent=2))
    (root / 'label_ids.json').write_text(json.dumps([0,1,2]))
    for split in ('train','val','test'):
        (root / f'registration_{split}.json').write_text(json.dumps({f'registration_{split}':description[f'registration_{split}']}))
    return root


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Create a small synthetic full-volume registration dataset')
    parser.add_argument('--output-dir', required=True)
    print(make_synthetic_dataset(parser.parse_args().output_dir))
