import argparse
from pathlib import Path
from tempfile import mkdtemp


def main(argv=None):
    parser = argparse.ArgumentParser(description='Profile a trained baseline checkpoint with full-size synthetic inputs; no dataset required', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--warmup-steps', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--profile-macs', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--output-dir', help='Parent for run_*; default: checkpoint training-folder parent/profiling')
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.warmup_steps < 0 or args.threads < 1:
        parser.error('repeats/threads must be positive; warmup-steps must be nonnegative')
    from baseline_cli import configure_threads
    configure_threads(args)
    import torch
    from baseline_runtime import read_checkpoint, make_model, load_model_state
    from baseline_variants import checkpoint_selection
    from model_profile import model_information, warmup_and_count, reset_memory, memory_stats, timed_prediction, timing_summary, save_efficiency
    from console_reporting import format_table
    checkpoint = read_checkpoint(args.checkpoint)
    config = checkpoint_selection(checkpoint['config'], checkpoint['config']['model'])
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(config['seed'])
    model = make_model(config, device)
    load_model_state(model, checkpoint['state_dict'])
    model.eval()
    moving = torch.rand(1, 1, *config['native_shape'], device=device)
    fixed = torch.rand_like(moving)
    report = model_information(model, config, device)
    report.update(checkpoint=str(Path(args.checkpoint).resolve()), input_source='synthetic uniform random; checkpoint native/padded shape',
                  timing_scope='Synchronized prediction only; excludes loading, transfers, metrics, saving and untimed warm-up/profile passes')
    report['inference_compute'] = warmup_and_count(model, moving, fixed, config, device, args.warmup_steps, args.profile_macs)
    rows = []
    with torch.no_grad():
        for index in range(args.repeats):
            reset_memory(device)
            result, elapsed = timed_prediction(model, moving, fixed, config, device)
            rows.append(dict(repeat=index+1, inference_seconds=elapsed, **memory_stats(device)))
            del result
    report['timing'] = timing_summary([row['inference_seconds'] for row in rows])
    report['peak_allocated_gib'] = max((r['peak_allocated_gib'] for r in rows if r['peak_allocated_gib'] is not None), default=None)
    report['peak_reserved_gib'] = max((r['peak_reserved_gib'] for r in rows if r['peak_reserved_gib'] is not None), default=None)
    output = Path(args.output_dir or Path(args.checkpoint).resolve().parent.parent / 'profiling').expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix='run_', dir=output))
    save_efficiency(run, report, rows, 'benchmark.csv')
    print(format_table('MODEL | EFFICIENCY', [('Variant',config['variant']), ('Parameters',report['parameters_total']),
        ('GMACs (supported ops)',report['inference_compute']['gmacs']), ('Inference mean seconds',report['timing']['mean_seconds']),
        ('Peak allocated GiB',report['peak_allocated_gib']), ('Peak reserved GiB',report['peak_reserved_gib']), ('Report',run)]))
    return run


if __name__ == '__main__':
    main()
