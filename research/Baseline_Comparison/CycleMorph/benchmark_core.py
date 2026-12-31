"""Measured synthetic microbenchmarks; no claims about clinical registration accuracy."""
import importlib.metadata
import platform
import time


def environment(device='cpu', precision='float32'):
    result=dict(device=str(device),precision=precision,python_version=platform.python_version(),platform=platform.platform(),packages={})
    for package in ('torch','numpy','scipy','nibabel','timm','antspyx'):
        try:result['packages'][package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:result['packages'][package]=None
    try:
        import torch
        d=torch.device(device)
        if d.type=='cuda' and d.index is None and torch.cuda.is_available():
            d=torch.device('cuda',torch.cuda.current_device());result['device']=str(d)   # 'cuda' -> 'cuda:0', as VoteMorph reports it
        result.update(torch=str(torch.__version__),numpy=result['packages']['numpy'],torch_version=str(torch.__version__),cuda_runtime=torch.version.cuda,cudnn_version=torch.backends.cudnn.version(),
                      cpu_threads=torch.get_num_threads(),deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                      cudnn_benchmark=torch.backends.cudnn.benchmark,tf32_matmul=torch.backends.cuda.matmul.allow_tf32)
        if d.type=='cuda' and torch.cuda.is_available():
            props=torch.cuda.get_device_properties(d);free,total=torch.cuda.mem_get_info(d)
            result.update(gpu_name=props.name,gpu_capacity_gib=props.total_memory/2**30,gpu_free_gib=free/2**30,
                          compute_capability=[props.major,props.minor])
        else:result.update(gpu_name=None,gpu_capacity_gib=None,gpu_free_gib=None)
        result['gpu']=result['gpu_name']
    except ImportError:
        result.update(gpu_name=None,gpu_capacity_gib=None,unavailable_reason='PyTorch is not installed')
    return result


def measure(callback, device, warmup=2, repeats=10, profile=True, training=False):
    import torch
    from model_profile import MacCounter, reset_memory, memory_stats, synchronize, timing_summary
    if warmup<0 or repeats<1:raise ValueError('Use nonnegative warmup and positive repeats')
    def invoke():
        if training:return callback()
        with torch.inference_mode():return callback()
    for _ in range(warmup):
        output=invoke();del output
    synchronize(device)
    # Operator counting is an extra untimed call, so it cannot inflate reported latency.
    counts={'status':'disabled','gmacs':None}
    if profile:
        with MacCounter(True) as counter:
            output=invoke()
        del output;counts=counter.result
    values=[];peaks=[]
    for _ in range(repeats):
        reset_memory(device);synchronize(device);start=time.perf_counter()
        output=invoke()
        synchronize(device);values.append(time.perf_counter()-start);peaks.append(memory_stats(device))
        del output
    return dict(status='measured',samples_seconds=values,timing=timing_summary(values),complexity=counts,
        peak_allocated_gib=max((p['peak_allocated_gib'] for p in peaks if p['peak_allocated_gib'] is not None),default=None),
        peak_reserved_gib=max((p['peak_reserved_gib'] for p in peaks if p['peak_reserved_gib'] is not None),default=None),
        warmup=warmup,repeats=repeats,extra_profile_calls=int(profile),
        memory_scope='Selected-device PyTorch allocator; excludes CUDA context, external libraries and other processes',
        scope='forward + actual configured loss + backward + optimizer step' if training else 'model prediction only, after warmup')
