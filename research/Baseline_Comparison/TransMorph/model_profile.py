import csv
import platform
import statistics
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from result_schema import atomic_json

MAC_PREFIXES = ('aten.mm', 'aten.bmm', 'aten.addmm', 'aten.baddbmm', 'aten.convolution',
                'aten._convolution', 'aten._scaled_mm', 'aten._scaled_dot_product_', 'aten._flash_attention_')


def summarize_counts(counts, observed):
    flops = {str(key): int(value) for key, value in counts.items()}
    mac_flops = {key: value for key, value in flops.items() if key.startswith(MAC_PREFIXES)}
    return dict(macs=sum(mac_flops.values()) / 2 if mac_flops else None, gmacs=sum(mac_flops.values()) / 2e9 if mac_flops else None, supported_flops=sum(flops.values()) if flops else None,
                mac_convention='One multiply-accumulate = two FLOPs; 1 GMAC = 1e9 MACs',
                coverage='Supported convolution/matrix-product/attention formulas only; excludes interpolation, most elementwise operations and unregistered custom kernels; supported matrix products inside losses are included when training is profiled',
                counted_operator_flops=mac_flops,
                other_registered_operator_flops={k:v for k,v in flops.items() if k not in mac_flops},
                uncounted_operator_calls={key: count for key, count in sorted(observed.items()) if key not in mac_flops})


class MacCounter:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.counter = None
        self.result = dict(status='disabled', gmacs=None)

    def __enter__(self):
        if not self.enabled:
            return self
        try:
            from torch.utils.flop_counter import FlopCounterMode
        except ImportError as error:
            self.result = dict(status='unavailable', gmacs=None, reason=str(error))
            return self
        class ObservedCounter(FlopCounterMode):
            def __init__(self):
                super().__init__(display=False)
                self.observed = Counter()
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                self.observed[str(func._overloadpacket)] += 1
                return super().__torch_dispatch__(func, types, args, kwargs or {})
        self.counter = ObservedCounter()
        self.counter.__enter__()
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.counter is not None:
            self.counter.__exit__(exc_type, exc, traceback)
            if exc_type is None:
                counts = self.counter.get_flop_counts().get('Global', {})
                self.result = dict(status='measured_supported_operations', **summarize_counts(counts, self.counter.observed))
        return False


def synchronize(device):
    import torch
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def reset_memory(device):
    import torch
    if device.type == 'cuda':
        synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def memory_stats(device):
    import torch
    if device.type != 'cuda':
        return dict(peak_allocated_gib=None, peak_reserved_gib=None)
    synchronize(device)
    return dict(peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 1024**3,
                peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 1024**3)


def model_information(model, config, device):
    import torch
    parameters = list(model.parameters())
    return dict(model=config['model'], variant=config.get('variant', config['model']),
                parameters_total=sum(p.numel() for p in parameters),
                parameters_trainable=sum(p.numel() for p in parameters if p.requires_grad),
                parameter_memory_mib=sum(p.numel() * p.element_size() for p in parameters) / 1024**2,
                buffer_memory_mib=sum(p.numel() * p.element_size() for p in model.buffers()) / 1024**2,
                native_shape=config['native_shape'], padded_shape=config['padded_shape'],
                input_channels_per_image=1, input_images_per_pair=2,
                precision=str(parameters[0].dtype) if parameters else None,
                device=str(device), gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                gpu_capacity_gib=torch.cuda.get_device_properties(device).total_memory / 1024**3 if device.type == 'cuda' else None,
                torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                python_version=platform.python_version(), cpu_threads=torch.get_num_threads(),
                mc_samples=config.get('mc_samples', 1),
                memory_scope='This process PyTorch allocator on the selected device; allocated is live tensor memory, reserved includes the cache. Excludes CUDA context, external libraries and other processes.',
                parameter_scope='All stored networks, including both CycleMorph branches; forward GMACs/timing use only the prediction path')


@contextmanager
def preserve_rng(device):
    import random
    import numpy as np
    import torch
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def warmup_and_count(model, moving, fixed, config, device, warmup_steps, profile_macs):
    import torch
    from baseline_runtime import predict
    report = dict(status='disabled', gmacs=None)
    count = max(warmup_steps, int(profile_macs))
    with preserve_rng(device), torch.no_grad():
        for index in range(count):
            with MacCounter(enabled=profile_macs and index == 0) as counter:
                result = predict(model, moving, fixed, config)
            del result
            if index == 0:
                report = counter.result
    synchronize(device)
    return dict(**report, batch_size=int(moving.shape[0]), untimed_passes=count,
                scope='One moving-to-fixed prediction including all configured Bayes MC samples; no backward pass')


def timed_prediction(model, moving, fixed, config, device):
    from baseline_runtime import predict
    synchronize(device)
    started = time.perf_counter()
    result = predict(model, moving, fixed, config)
    synchronize(device)
    return result, time.perf_counter() - started


def timing_summary(values):
    import numpy as np
    if not values: return dict(count=0, mean_seconds=None, throughput_cases_per_second=None)
    return dict(p05_seconds=float(np.percentile(values,5)), p95_seconds=float(np.percentile(values,95)),
                throughput_cases_per_second=1/statistics.mean(values) if statistics.mean(values)>0 else None, count=len(values), mean_seconds=statistics.mean(values), median_seconds=statistics.median(values),
                std_seconds=statistics.pstdev(values), min_seconds=min(values), max_seconds=max(values))


def save_efficiency(output, report, rows, row_file):
    output = Path(output)
    atomic_json(output / 'efficiency.json', report)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    if rows:
        temporary = output / (row_file + '.tmp')
        with temporary.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(output / row_file)
