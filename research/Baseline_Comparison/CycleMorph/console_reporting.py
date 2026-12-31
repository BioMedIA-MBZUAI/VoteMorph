import math
import shutil
import sys
import textwrap
import time
from pathlib import Path


def format_table(title, rows, width=None):
    width = max(48, min(width or shutil.get_terminal_size((100, 24)).columns, 120))
    key_width = min(24, max(12, max(len(str(key)) for key, _ in rows)))
    value_width = width - key_width - 7
    border = '+' + '-' * (key_width + 2) + '+' + '-' * (value_width + 2) + '+'
    lines = [title, border]
    for key, value in rows:
        keys = textwrap.wrap(str(key), key_width) or ['']
        values = textwrap.wrap(str(value), value_width, break_long_words=True, break_on_hyphens=False) or ['']
        for index in range(max(len(keys), len(values))):
            left = keys[index] if index < len(keys) else ''
            right = values[index] if index < len(values) else ''
            lines.append(f'| {left:<{key_width}} | {right:<{value_width}} |')
    lines.append(border)
    return '\n'.join(lines)


def display_training_setup(config, args, device, precision, output, completed_epochs=0, stream=None, learning_rate=None):
    stream = sys.stdout if stream is None else stream
    model = config['model']
    preprocessing = config['preprocessing']
    optimizer = config['optimizer']
    from configuration_data import ModelConfig
    levels = ModelConfig(**model).levels
    train_subjects = {value for pair in config['train_pairs'] for value in pair.values()}
    val_subjects = {value for pair in config['val_pairs'] for value in pair.values()}
    rows = [('Model', model['model']),
            ('Run', 'Resume' if completed_epochs else 'New training'),
            ('Epochs', f'{completed_epochs + 1} through {args.epochs} ({args.epochs - completed_epochs} remaining)'),
            ('Validation schedule', f'Every {args.val_every} epoch(s), and the final epoch'),
            ('Training data', f'{len(config["train_pairs"])} pairs / {len(train_subjects)} subjects'),
            ('Validation data', f'{len(config["val_pairs"])} pairs / {len(val_subjects)} subjects'),
            ('Batch size', args.batch_size),
            ('Volume grid', ' x '.join(map(str, preprocessing['native_shape']))),
            ('Device / precision', f'{device} / {precision}')]
    gpu = config.get('environment', {}).get('gpu')
    if gpu:
        rows.append(('GPU', gpu))
    rows.extend([('Prealignment', preprocessing['prealign']),
                 ('Normalization', preprocessing['normalization']),
                 ('Optimizer', f'AdamW; weight decay {optimizer["weight_decay"]:.3g}'),
                 ('Learning rate', f'{optimizer["lr"] if learning_rate is None else learning_rate:.3g}'),
                 ('Scheduler',str(config.get('controls',{}))),
                 ('Train / val labels',f'{config.get("training_labels")} / {config.get("validation_labels")}'),
                 ('Similarity loss', config['loss']['sim_loss']),
                 ('GNN', model['intra_gnn']),
                 ('Shared GNN weights', 'Yes' if model['share_gnn'] else 'No'),
                 ('Seed / workers', f'{preprocessing["seed"]} / {args.workers}')])
    for level, stride, neighbors in levels:
        rows.append((level.capitalize() + ' level', f'Stride {stride}; cross-image KNN {neighbors}'))
    root = Path(args.root_dir)
    for split, prefix in (('Training', ''), ('Validation', 'val_')):
        for kind in ('images', 'masks', 'labels'):
            rows.append((split + ' ' + kind, str((root / getattr(args, prefix + kind + '_dir')).resolve())))
    rows.extend([('Output directory', str(Path(output).resolve())),
                 ('Progress display', 'Enabled' if args.progress else 'Disabled')])
    print('\n' + format_table('VOTEMORPH | TRAINING SETUP', rows), file=stream, flush=True)


def duration(seconds):
    if seconds is None or not math.isfinite(seconds):
        return '--:--'
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}' if hours else f'{minutes:02d}:{seconds:02d}'


def display_inference_setup(run_config, args, pairs, output, stream=None):
    from configuration_data import ModelConfig
    stream = sys.stdout if stream is None else stream
    model = ModelConfig(**run_config['model'])
    preprocessing = run_config['preprocessing']
    environment = run_config['environment']
    root = Path(args.root_dir)
    manifest = Path(args.pairs_json) if args.pairs_json else root / args.dataset_json
    names = {name for pair in pairs for name in pair.values()}
    rows = [('Model', model.model), ('Split', args.split), ('Direction', 'Moving to fixed'),
            ('Checkpoint', run_config['checkpoint']), ('Checkpoint epoch', run_config['checkpoint_epoch']),
            ('Pair manifest', str(manifest.resolve())), ('Evaluation data', f'{len(pairs)} pairs / {len(names)} subjects'),
            ('Volume grid', ' x '.join(map(str, preprocessing['native_shape']))),
            ('Device / precision', f'{environment["device"]} / {environment["precision"]}')]
    if environment.get('gpu'):
        rows.append(('GPU', environment['gpu']))
    rows.extend([('Segmentation labels', 'Enabled: Dice and label exports' if run_config['labels_available'] else 'Disabled: --without-labels'),
                 ('Foreground label IDs', len(preprocessing['label_ids']) - 1 if run_config['labels_available'] else 'Not evaluated'),
                 ('Prealignment', preprocessing['prealign']), ('Normalization', preprocessing['normalization']),
                 ('GNN', model.intra_gnn), ('Shared GNN weights', 'Yes' if model.share_gnn else 'No'),
                 ('Query chunk', model.query_chunk), ('Cell folding metrics', 'Enabled' if run_config['cell_metrics'] else 'Disabled')])
    for level, stride, neighbors in model.levels:
        rows.append((level.capitalize() + ' level', f'Stride {stride}; cross-image KNN {neighbors}'))
    for kind in ('images', 'masks', 'labels'):
        path = 'Not loaded' if kind == 'labels' and not run_config['labels_available'] else str((root / getattr(args, kind + '_dir')).resolve())
        rows.append((kind.capitalize() + ' folder', path))
    rows.extend([('Output directory', str(Path(output).resolve())), ('Progress display', 'Enabled' if args.progress else 'Disabled')])
    print('\n' + format_table('VOTEMORPH | INFERENCE SETUP', rows), file=stream, flush=True)


class InferenceRunningMetrics:
    def __init__(self, labels_available):
        self.labels_available = labels_available
        self.sums, self.counts = {}, {}

    def update(self, metrics):
        selected = [('dice', 'Dice', 1.0), ('ncc', 'NCC', 1.0),
                    ('nonpositive_jacobian', 'fold', 100.0), ('registration_seconds', 's/pair', 1.0)]
        result = {}
        for key, name, scale in selected:
            if key == 'dice' and not self.labels_available:
                continue
            value = metrics.get(key)
            if value is not None and math.isfinite(value):
                self.sums[key] = self.sums.get(key, 0.0) + value
                self.counts[key] = self.counts.get(key, 0) + 1
            average = scale * self.sums[key] / self.counts[key] if self.counts.get(key) else None
            result[name] = 'n/a' if average is None else f'{average:.4f}' + ('%' if name == 'fold' else '')
        return result


def format_inference_results(summary, output, labels_available, width=None):
    pairs = summary['pairs']
    def statistic(key, scale=1.0):
        mean, std = summary.get(key + '_mean'), summary.get(key + '_std')
        count = summary.get(key + '_count', 0)
        if mean is None or not math.isfinite(mean):
            return f'n/a [{count}/{pairs} pairs]'
        spread = 'n/a' if std is None or not math.isfinite(std) else f'{scale * std:.6g}'
        return f'{scale * mean:.6g} +/- {spread} [{count}/{pairs} pairs]'
    rows = [('Model', summary['model']), ('Run identity', context_label()), ('Split / completed pairs', f'{summary.get("inference_split", "inference")} / {pairs}'),
            ('Statistics', 'Mean +/- population std [valid/total pairs]')]
    if labels_available:
        rows.extend([('Foreground Dice', statistic('dice')), ('Prealigned Dice', statistic('prealigned_dice'))])
    else:
        rows.append(('Dice', 'Not evaluated (--without-labels)'))
    for title, key, scale in [('NCC (brain)', 'ncc', 1), ('MSE (brain)', 'mse', 1),
                              ('Nonpositive J (%)', 'nonpositive_jacobian', 100),
                              ('Nonpositive J brain (%)', 'nonpositive_jacobian_brain', 100),
                              ('SDlogJ positive', 'log_jacobian_std_positive', 1),
                              ('SDlogJ positive brain', 'log_jacobian_std_positive_brain', 1),
                              ('Mean Jacobian', 'jacobian_mean', 1),
                              ('Forward time (s/pair)', 'registration_seconds', 1),
                              ('Peak CUDA (GiB/pair)', 'peak_cuda_memory_gib', 1)]:
        rows.append((title, statistic(key, scale)))
    for title, key in [('Folded cells (%)', 'cell_fold_fraction'), ('Folded cells brain (%)', 'cell_fold_fraction_brain')]:
        if key + '_mean' in summary:
            rows.append((title, statistic(key, 100)))
    rows.extend([('Data preparation time', duration(summary.get('preparation_seconds'))),
                 ('Evaluation wall time', duration(summary.get('evaluation_seconds'))),
                 ('Results directory', str(Path(output).resolve()))])
    text = format_table(context_label() + ' | INFERENCE RESULTS', rows, width)
    if labels_available:
        keys = [key[:-5] for key in summary if key.startswith('dice_label_') and key.endswith('_mean')]
        keys.sort(key=lambda key: int(key.removeprefix('dice_label_')))
        if keys:
            label_rows = [('Statistics', 'Mean +/- population std [valid/total pairs]')]
            label_rows += [('Label ' + key.removeprefix('dice_label_'), statistic(key)) for key in keys]
            text += '\n\n' + format_table('DICE BY LABEL | ORIGINAL LABEL IDS', label_rows, width)
    return text


_CONTEXT = {'model': 'Registration', 'variant': 'default', 'experiment': {}}
_ACTIVE = None


def set_run_context(model, variant='default', experiment=None):
    _CONTEXT.update(model=str(model), variant=str(variant or 'default'), experiment=experiment or {})


def context_label():
    exp = _CONTEXT['experiment']
    parts = [_CONTEXT['model'], _CONTEXT['variant']]
    if exp.get('id'): parts.append(exp['id'])
    if exp.get('description'): parts.append(exp['description'])
    return ' | '.join(parts)


def log_message(message):
    print(f'[{context_label()}] {message}', flush=True)


# Epoch summary shared by VoteMorph and the learned baselines, so both print the same fields in the same order.

def metric_row(name, training=None, validation=None, percent=False):
    def show(value):
        return 'n/a' if value is None else f'{100 * value:.4f}%' if percent else f'{value:.6f}'
    return name, show(training), show(validation)


def validation_metric_rows(validation, training_dice=None):
    return [metric_row('Foreground Dice', training_dice, validation.get('dice')),
            metric_row('Nonpositive Jacobian', None, validation.get('nonpositive_jacobian'), True),
            metric_row('Folded cells', None, validation.get('cell_fold_fraction'), True),
            metric_row('Folded cells (brain)', None, validation.get('cell_fold_fraction_brain'), True),
            metric_row('SDlogJ (brain)', None, validation.get('log_jacobian_std_positive_brain'))]


def selection_status_rows(control, validated, improved):
    settings = control.settings
    patience = settings['patience']
    bad = f'{control.bad_checks}/{patience} validation checks' if patience else f'{control.bad_checks} validation checks (early stopping off)'
    if patience and control.since_lr < settings['grace']:
        bad += f'; LR just reduced, stopping waits at least {settings["grace"] - control.since_lr} more check(s)'
    return [(f'Best validation {settings["monitor"]}', 'not evaluated' if control.best is None else f'{control.best:.6f}'),
            ('No improvement', bad),
            ('Best checkpoint', 'not validated this epoch' if not validated else 'updated' if improved else 'unchanged')]


def print_epoch_report(epoch, epochs, lr, training_seconds, validation_seconds, peaks, metric_rows, status_rows):
    """peaks: (training, validation) peak allocated CUDA GiB, None on CPU or when validation did not run."""
    def gib(value):
        return 'n/a' if value is None else f'{value:.2f}'
    timing = f'validation {validation_seconds:.1f}s' if validation_seconds is not None else 'validation not scheduled'
    print(f'\n{context_label()} | Epoch {epoch}/{epochs}  |  LR {lr:.3g}  |  training {training_seconds:.1f}s  |  {timing}  |'
          f'  peak CUDA {gib(peaks[0])} / {gib(peaks[1])} GiB (training / validation)', flush=True)
    header = ('Metric', 'Training', 'Validation')
    widths = [max(len(row[i]) for row in [header, *metric_rows]) + 2 for i in range(3)]
    line = '+' + '+'.join('-' * width for width in widths) + '+'
    print(line)
    for index, row in enumerate([header, *metric_rows]):
        print('|' + '|'.join(' ' + str(value).ljust(width - 1) for value, width in zip(row, widths)) + '|')
        if index == 0:
            print(line)
    print(line)
    print(format_table('Checkpoint selection', status_rows), flush=True)


class _ProgressStream:
    def __init__(self, bar, original):
        self.bar, self.original, self.pending = bar, original, ''
    def write(self, text):
        self.pending += text
        while '\n' in self.pending:
            line, self.pending = self.pending.split('\n', 1)
            self.bar.stream.write('\r\x1b[2K')
            self.original.write(line + '\n'); self.original.flush()
            self.bar._render(force=True)
        return len(text)
    def flush(self):
        self.original.flush()
    def finish(self):
        if self.pending:
            self.bar.stream.write('\r\x1b[2K')
            self.original.write(self.pending+'\n');self.pending=''
    def __getattr__(self, key):
        return getattr(self.original, key)


class BatchProgress:
    """Single terminal line; throttled plain records when stdout is redirected."""
    def __init__(self, phase, total, epoch=None, epochs=None, enabled=True, interval=1.0, stream=None, clock=None, unit='batches'):
        if total<1 or not math.isfinite(interval) or interval<=0:
            raise ValueError('Progress requires positive total and interval')
        self.phase,self.total,self.epoch,self.epochs=phase,total,epoch,epochs
        self.enabled,self.interval,self.unit=enabled,interval,unit
        self.stream=sys.stdout if stream is None else stream
        self.clock=time.perf_counter if clock is None else clock
        self.interactive=bool(getattr(self.stream,'isatty',lambda:False)())
        self.completed,self.metrics,self.last_count=0,{},-1
        self.started,self.last_time=None,None
        self.originals=None
    def __enter__(self):
        global _ACTIVE
        self.started=self.clock()
        epoch=f'Epoch {self.epoch}/{self.epochs} | ' if self.epoch is not None else ''
        print(f'\n{context_label()} | {epoch}{self.phase} | {self.total} {self.unit}',file=self.stream,flush=True)
        if self.enabled:
            self._render(force=True)
            if self.interactive and _ACTIVE is None:
                self.originals=(sys.stdout,sys.stderr)
                sys.stdout=_ProgressStream(self,sys.stdout);sys.stderr=_ProgressStream(self,sys.stderr)
                _ACTIVE=self
        return self
    def update(self, **metrics):
        self.completed+=1;self.metrics=metrics
        if self.completed>self.total: raise ValueError('More progress updates than cases')
        if self.enabled:self._render(force=self.completed==self.total)
    def _render(self,force=False,status=None):
        now=self.clock()
        period=self.interval if self.interactive else max(30.,self.interval)
        if not force and self.last_time is not None and now-self.last_time<period:return
        elapsed=now-self.started;fraction=self.completed/self.total
        eta=elapsed/self.completed*(self.total-self.completed) if self.completed else None
        columns=max(16,shutil.get_terminal_size((100,24)).columns-2)
        bar='='*int(12*fraction)+'-'*(12-int(12*fraction))
        text=f'{self.phase} {self.completed}/{self.total} [{bar}] {100*fraction:5.1f}% | {duration(elapsed)} | ETA {duration(eta)}'
        text+=''.join(f' | {key} {value}' for key,value in self.metrics.items())
        if status:text+=' | '+status
        if self.interactive:
            self.stream.write('\r\x1b[2K'+text[:columns])
        else:
            self.stream.write(f'[{context_label()}] '+text+'\n')
        self.stream.flush();self.last_time=now;self.last_count=self.completed
    def __exit__(self,exception_type,exception,traceback):
        global _ACTIVE
        if self.originals:
            sys.stdout.finish();sys.stderr.finish()
            sys.stdout,sys.stderr=self.originals;_ACTIVE=None
        if self.enabled:
            if exception_type:self._render(force=True,status='FAILED' if not issubclass(exception_type,KeyboardInterrupt) else 'INTERRUPTED')
            elif self.completed!=self.total:self._render(force=True,status='STOPPED')
            elif self.last_count!=self.completed:self._render(force=True)
            if self.interactive:self.stream.write('\n');self.stream.flush()
        return False
