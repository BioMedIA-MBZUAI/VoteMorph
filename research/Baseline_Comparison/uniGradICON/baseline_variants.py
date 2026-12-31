from pathlib import Path

VXM_VARIANTS = ('VxmDense_1', 'VxmDense_2', 'VxmDensex2', 'VxmDense_huge')
TM_CONFIGS = {
    'TransMorph': 'get_3DTransMorph_config',
    'TransMorph-No-Conv-Skip': 'get_3DTransMorphNoConvSkip_config',
    'TransMorph-No-Trans-Skip': 'get_3DTransMorphNoTransSkip_config',
    'TransMorph-No-Skip': 'get_3DTransMorphNoSkip_config',
    'TransMorph-Lrn': 'get_3DTransMorphLrn_config',
    'TransMorph-Sin': 'get_3DTransMorphSin_config',
    'TransMorph-No-RelPosEmbed': 'get_3DTransMorphNoRelativePosEmbd_config',
    'TransMorph-Large': 'get_3DTransMorphLarge_config',
    'TransMorph-Small': 'get_3DTransMorphSmall_config',
    'TransMorph-Tiny': 'get_3DTransMorphTiny_config',
}
# UTSRMorph (Zhang et al., IEEE TMI 2024): the three configurations of the official models_*/configs_UTSRMorph.py.
UTSR_CONFIGS = {
    'UTSRMorph': 'get_UTSRMorph_config',
    'UTSRMorph-Small': 'get_UTSRMorphSmall_config',
    'UTSRMorph-Large': 'get_UTSRMorphLarge_config',
}
# ModeTv2 (Wang et al., MedIA 2025): small and large models, each plain or diffeomorphic (paper Tables 1-4).
MODET_CONFIGS = {
    'ModeTv2': dict(diffeomorphic=False, channels=4, head_dim=6, num_heads=[8, 4, 2, 1, 1]),
    'ModeTv2-Large': dict(diffeomorphic=False, channels=16, head_dim=12, num_heads=[32, 16, 8, 4, 1]),
    'ModeTv2-diff': dict(diffeomorphic=True, channels=4, head_dim=6, num_heads=[8, 4, 2, 1, 1]),
    'ModeTv2-diff-Large': dict(diffeomorphic=True, channels=16, head_dim=12, num_heads=[32, 16, 8, 4, 1]),
}
BASE_LEARNED = ('VoxelMorph', 'VoxelMorph-diff', 'CycleMorph', 'MIDIR', 'PVT', 'ViTVNet', 'nnFormer',
                'TransMorph', 'TransMorph_diff', 'TransMorph_bspl', 'TransMorph_Bayes')
# Added after the original campaign; run them by name (run_baselines.py --models, or the recipes' model lists).
# TransMatch (Chen et al., IEEE TMI 2024); GMF (Zhang et al., Opt. Laser Technol. 2026,
# implemented from the paper: no official code).
RECENT_LEARNED = ('UTSRMorph', 'OTMorph', 'GroupMorph', 'ModeTv2', 'TransMatch', 'GMF')
LEARNED = (*BASE_LEARNED, *VXM_VARIANTS, *tuple(name for name in TM_CONFIGS if name != 'TransMorph'),
           *RECENT_LEARNED, *tuple(name for name in UTSR_CONFIGS if name != 'UTSRMorph'),
           *tuple(name for name in MODET_CONFIGS if name != 'ModeTv2'))


def family(name):
    if name in VXM_VARIANTS:
        return 'VoxelMorph'
    if name in TM_CONFIGS:
        return 'TransMorph'
    if name in UTSR_CONFIGS:
        return 'UTSRMorph'
    if name in MODET_CONFIGS:
        return 'ModeTv2'
    return name


def default_variant(name):
    return 'VxmDense_2' if name == 'VoxelMorph' else name


def variant_choices(name):
    if family(name) == 'VoxelMorph':
        return VXM_VARIANTS if name == 'VoxelMorph' else (name,)
    if family(name) == 'TransMorph':
        return tuple(TM_CONFIGS) if name == 'TransMorph' else (name,)
    if family(name) == 'UTSRMorph':
        return tuple(UTSR_CONFIGS) if name == 'UTSRMorph' else (name,)
    if family(name) == 'ModeTv2':
        return tuple(MODET_CONFIGS) if name == 'ModeTv2' else (name,)
    return (name,)


def selection(name, variant=None):
    selected = variant or default_variant(name)
    if selected not in variant_choices(name):
        raise ValueError(f'{name} does not provide variant {selected}')
    run_name = 'VoxelMorph' if name == 'VoxelMorph' and variant is None else selected
    return family(name), selected, run_name


def checkpoint_selection(config, entry, requested=None, training=False):
    result = dict(config)
    saved_family = family(result['model'])
    saved_variant = result.get('variant', default_variant(result['model']))
    if saved_variant not in variant_choices(saved_family):
        raise ValueError(f'Unknown checkpoint variant: {saved_variant}')
    expected = selection(entry, requested)[1] if training or requested is not None or family(entry) != entry else None
    if saved_family != family(entry) or (expected is not None and expected != saved_variant):
        raise ValueError(f'Selected {entry}/{requested or default_variant(entry)} but checkpoint contains {saved_family}/{saved_variant}')
    result.update(model=saved_family, variant=saved_variant)
    result.setdefault('run_name', 'VoxelMorph' if saved_family == 'VoxelMorph' and saved_variant == 'VxmDense_2' else saved_variant)
    return result


def output_path(args, run_name, phase):
    return Path(args.output_dir or Path(args.output_root) / run_name / phase).expanduser().resolve()
