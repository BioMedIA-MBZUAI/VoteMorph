"""VoteMorph experiment presets (hypotheses, not results).

E01 is the base model. Every other preset is E01 with the listed changes, so each one tests one idea against E01.
Groups for --experiments: core (E01-E09), extension (E10-E12, full-resolution refinement), matching (E13-E16),
combined (E17-E20), ablation (E21-E23), all (every preset). Any presets can also be combined on the command line
with '+', e.g. --experiments E04+E13 (their changes are merged; a later preset wins on a shared setting).
"""
from configuration_data import ModelConfig,LossConfig

# What E01 is, on top of the reference architecture below (pyramid features with top-down fusion, half-resolution
# encoder, 16 base channels, 32 matching channels, group norm, normalised positions, masked attention):
#   position_bias mlp        nonlinear geometric score with the distance as an input
#   head_offsets per_head    every attention head's expected offset and confidence reach the displacement head
#   lam_aux_sim 0.25         similarity on the intermediate cumulative fields at half resolution (deep supervision)
#   stage_reg_weights 1,1,1  per-stage multipliers on the regulariser; the value is set per dataset by the sweep
BASE_MODEL=dict(feature_mode='pyramid',feature_scale=2,base_ch=16,feat_ch=32,norm='group',use_fpn=True,
                normalize_position=True,mask_attention=True,position_bias='mlp',head_offsets='per_head',
                gnn_branches='both',share_gnn=True,gnn_per_level=True,gnn_depth=2,gnn_norm=True,gnn_residual_scale=.1)
BASE_LOSS=dict(dice_loss='final',dice_chunk=2,mask_similarity=True,lam_aux_sim=.25,aux_sim_scale=2,
               inverse_mode='displacement',inverse_border=2)

WIDE=dict(feat_ch=64,heads=8,head_hidden=128)

EXPERIMENTS={
# ---- core -------------------------------------------------------------------------------------------------------
'E01': dict(name='base',reference=None,changes={},
            hypothesis='Base model: MLP position bias, per-head offsets to the displacement head, auxiliary similarity on the intermediate stages, per-stage regularisation weights.'),
'E02': dict(name='dense_decoder',reference='E01',changes={'feature_mode':'dense'},
            hypothesis='A dense decoder (one full feature map for all stages) may retain local detail at a higher activation cost.'),
'E03': dict(name='head_statistics',reference='E01',changes={'match_uncertainty':True},
            hypothesis='Entropy, spatial variance and valid-neighbour fraction of the match may help the head handle ambiguity.'),
'E04': dict(name='gated_gnn',reference='E01',changes={'intra_gnn':'gated'},
            hypothesis='Geometry-aware gated messages inside each image may add context to the node features before matching.'),
'E05': dict(name='gatv2_gnn',reference='E01',changes={'intra_gnn':'gatv2'},
            hypothesis='Dynamic (GATv2) attention inside each image may aggregate context better than gating.'),
'E06': dict(name='inverse_loss',reference='E01',changes={'lam_inverse':.01},
            hypothesis='Forward/reverse displacement consistency may reduce directional disagreement (a second forward pass per step).'),
'E07': dict(name='gated_gnn_inverse',reference='E04,E06',changes={'intra_gnn':'gated','lam_inverse':.01},
            hypothesis='E04 + E06: context and inverse consistency may interact.'),
'E08': dict(name='gatv2_gnn_inverse',reference='E05,E06',changes={'intra_gnn':'gatv2','lam_inverse':.01},
            hypothesis='E05 + E06: GATv2 context with inverse consistency.'),
'E09': dict(name='statistics_gated_inverse',reference='E03,E07',changes={'match_uncertainty':True,'intra_gnn':'gated','lam_inverse':.01},
            hypothesis='E03 + E04 + E06 combined.'),
# ---- extension: full-resolution refinement after the finer stage (cheapest first) -------------------------------
'E10': dict(name='finer_linear',reference='E01',changes={'finer_interpolator':'linear'},
            hypothesis='Trilinear instead of cubic B-spline interpolation of the finer nodes (support 2 cells instead of 4) lets the field follow node-level detail; no extra cost. The field is rougher: check the finer regularisation weight.'),
'E11': dict(name='finest_stage',reference='E01',changes={'finest_stage':True,'finest_k':8},
            hypothesis='A fourth graph stage at stride 1 (one node per voxel, 8 candidates) removes the interpolation floor entirely; 8x the finer nodes, heavy.'),
'E12': dict(name='refine_cnn',reference='E01',changes={'refine_head':'cnn'},
            hypothesis='A small dense U-Net (about 0.3 M parameters) on [fixed, warped moving, field] adds a voxel-level residual after the graph stages, composed and regularised like a stage.'),
# ---- matching ---------------------------------------------------------------------------------------------------
'E13': dict(name='two_rounds',reference='E01',changes={'match_rounds':2},
            hypothesis='Two matching rounds per stage (attend, update the fixed features with the message, attend again), SuperGlue-style; about 2x attention time.'),
'E14': dict(name='wide_matching',reference='E01',changes=dict(WIDE),
            hypothesis='Wider matching modules only (64 channels, 8 heads, head hidden 128), encoder unchanged: more distinct per-head votes.'),
'E15': dict(name='larger_candidates',reference='E01',changes={'coarse_k':64,'fine_k':128,'finer_k':64},
            hypothesis='Twice the candidates per stage: larger capture range at more memory; matters most where organs move far (abdomen).'),
'E16': dict(name='larger_candidates_dense_coarse',reference='E15',changes={'coarse_k':64,'fine_k':128,'finer_k':64,'cross_connectivity':'dense','lam_cap':0.},
            hypothesis='E15 with global sampled candidates at the coarse stage (no capacity loss, which assumes local candidates).'),
# ---- combinations -----------------------------------------------------------------------------------------------
'E17': dict(name='wide_two_rounds',reference='E13,E14',changes={**WIDE,'match_rounds':2},
            hypothesis='E13 + E14: the second round is more useful once the attention is wider.'),
'E18': dict(name='wide_finer_linear',reference='E10,E14',changes={**WIDE,'finer_interpolator':'linear'},
            hypothesis='E10 + E14: better votes and a field that can follow them, at no resolution cost.'),
'E19': dict(name='wide_refine_cnn',reference='E12,E14',changes={**WIDE,'refine_head':'cnn'},
            hypothesis='E12 + E14: wide matching for correspondence, CNN for sub-node detail.'),
'E20': dict(name='wide_two_rounds_refine_cnn',reference='E17,E19',changes={**WIDE,'match_rounds':2,'refine_head':'cnn'},
            hypothesis='E12 + E13 + E14: every correspondence and resolution change together; the largest model.'),
# ---- ablations of the base (what each new default contributes) --------------------------------------------------
'E21': dict(name='ablate_per_head',reference='E01',changes={'head_offsets':'mean'},
            hypothesis='E01 with the head-averaged offset: isolates the per-head offsets.'),
'E22': dict(name='ablate_aux_sim',reference='E01',changes={'lam_aux_sim':0.},
            hypothesis='E01 without the auxiliary similarity: isolates the deep supervision.'),
'E23': dict(name='ablate_mlp_bias',reference='E01',changes={'position_bias':'linear'},
            hypothesis='E01 with the linear position bias: isolates the geometric MLP.'),
}

GROUPS={'core':[f'E{i:02d}' for i in range(1,10)],'extension':['E10','E11','E12'],'matching':['E13','E14','E15','E16'],
        'combined':['E17','E18','E19','E20'],'ablation':['E21','E22','E23'],'all':list(EXPERIMENTS)}


def definition(experiment):
    """Preset by ID; 'E04+E13' merges the changes of several presets (a later one wins on a shared setting)."""
    if experiment in EXPERIMENTS:return EXPERIMENTS[experiment]
    parts=experiment.split('+')
    if len(parts)<2 or len(set(parts))!=len(parts) or any(part not in EXPERIMENTS for part in parts):
        raise ValueError(f'Unknown experiment: {experiment}')
    changes={}
    for part in parts:changes.update(EXPERIMENTS[part]['changes'])
    return dict(name='_'.join(EXPERIMENTS[part]['name'] for part in parts),reference=','.join(parts),changes=changes,
                hypothesis='Combination of '+', '.join(parts)+'.')


def configured(model,experiment,dice_weight=2.,defaults=None,**overrides):
    """Model and loss configuration of a preset: base, then `defaults` (campaign-wide settings a preset may replace),
    then the preset's changes, then `overrides` (explicit settings that win over everything)."""
    base=dict(model=model,**BASE_MODEL);losses=dict(lam_dice=dice_weight,**BASE_LOSS)
    model_fields=ModelConfig.__dataclass_fields__;loss_fields=LossConfig.__dataclass_fields__
    chosen=definition(experiment)
    for key,value in {**(defaults or {}),**chosen['changes'],**chosen.get('model_changes',{}).get(model,{}),**overrides}.items():
        if key in model_fields:base[key]=value
        elif key in loss_fields:losses[key]=value
        else:raise ValueError(f'Unknown experiment setting: {key}')
    return ModelConfig(**base),LossConfig(**losses)
