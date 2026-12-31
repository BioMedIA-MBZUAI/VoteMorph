import hashlib
import json
import math
import platform
import re
from pathlib import Path


def safe_value(value):
    if isinstance(value, dict): return {str(k):safe_value(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [safe_value(v) for v in value]
    if isinstance(value, Path): return str(value)
    if hasattr(value,'item'): return safe_value(value.item())
    if isinstance(value,float) and not math.isfinite(value): return None
    return value


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(safe_value(value),indent=2,allow_nan=False))
    temp.replace(path)


def slug(value):
    return re.sub(r'[^A-Za-z0-9_.-]+','-',str(value)).strip('-') or 'default'


def identity(context, model):
    config=context.get('model',{})
    if isinstance(config,str): config={'model':config}
    name=config.get('model',model)
    if name.startswith('votemorph_'):
        return 'VoteMorph', name
    return name, config.get('variant','default')


def filenames(context,model):
    name,variant=identity(context,model)
    stem=slug(name)+'-'+slug(variant)
    return stem+'-summary.json',stem+'-cases.csv'


def checkpoint_info(path):
    if not path: return None
    p=Path(path)
    if not p.is_file():return {'path':str(p),'sha256':None,'size_bytes':None,'reason':'file unavailable'}
    digest=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):digest.update(block)
    return dict(path=str(p.resolve()),sha256=digest.hexdigest(),size_bytes=p.stat().st_size)


def build_summary(flat,context,efficiency,output,csv_name):
    name,variant=identity(context,flat['model']);efficiency=efficiency or {}
    deformation={k:v for k,v in flat.items() if any(t in k for t in ('jacobian','cell_fold','tetra','log_jacobian'))}
    computational_tokens=('seconds','memory','gmacs','parameters','cuda','reserved')
    quality={k:v for k,v in flat.items() if k not in deformation and not any(t in k for t in computational_tokens)
             and k not in ('model','pairs','std_definition','inference_split','split','checkpoint','labels_available')}
    checkpoint=context.get('checkpoint');train_file=Path(checkpoint).parent/'efficiency.json' if checkpoint else None
    training=json.loads(train_file.read_text()) if train_file and train_file.is_file() else None
    environment=context.get('environment') or {k:efficiency.get(k) for k in ('device','gpu_name','gpu_capacity_gib','precision','torch_version','cuda_version','python_version','cpu_threads')}
    if not environment.get('python_version'):environment['python_version']=platform.python_version()
    return dict(schema_version=2,model=dict(name=name,variant=variant),
        run=dict(directory=str(Path(output).resolve()),experiment=context.get('experiment',{}),checkpoint=checkpoint_info(checkpoint)),
        evaluation=dict(pairs=flat['pairs'],split=context.get('split'),labels_available=context.get('labels_available'),
                        preprocessing=context.get('preprocessing'),data=context.get('data_locations') or context.get('inference_arguments'),
                        aggregation='Unweighted mean and population SD of available per-case metrics; counts are reported; no voxel pooling'),
        registration_quality=quality,jacobian_and_deformation=deformation,
        computational_complexity=dict(parameters_total=efficiency.get('parameters_total'),parameters_trainable=efficiency.get('parameters_trainable'),
            inference=efficiency.get('inference_compute'),training=training.get('training_compute') if training else None,
            unavailable_reason=None if efficiency.get('parameters_total') is not None else 'No neural parameters/counting support for this method'),
        memory=dict(inference={k:v for k,v in flat.items() if any(t in k for t in ('memory','reserved'))},
                    scope=efficiency.get('memory_scope'),training=training,
                    training_unavailable_reason=None if training else 'Training measurements not present beside checkpoint; no training rerun'),
        timing=dict(per_case_scope=context.get('registration_timing') or context.get('timing_scope') or efficiency.get('timing_scope'),
                    inference=efficiency.get('timing'),aggregate={k:v for k,v in flat.items() if 'seconds' in k},
                    throughput_cases_per_second=efficiency.get('timing',{}).get('throughput_cases_per_second'),
                    preparation_seconds=context.get('preparation_seconds'),end_to_end_evaluation_seconds=context.get('evaluation_seconds'),
                    actual_training_seconds=training.get('total_measured_training_seconds') if training else None),
        environment=environment,per_case_results=dict(csv=csv_name,individual_json='pair_*/moving_to_fixed/metrics.json'),
        missing_value_policy='JSON null for unavailable/NaN; mathematical infinities are strings +inf/-inf with counts')


def read_summary(folder):
    files=sorted(Path(folder).glob('*-summary.json'))
    if len(files)==1:
        obj=json.loads(files[0].read_text())
        return dict(model=obj['model']['name'],pairs=obj['evaluation']['pairs'],
                    **obj['registration_quality'],**obj['jacobian_and_deformation'],**obj['timing']['aggregate'])
    old=Path(folder)/'summary.json'
    if old.is_file():return json.loads(old.read_text())
    raise FileNotFoundError(f'Expected one model-variant-summary.json in {folder}')
