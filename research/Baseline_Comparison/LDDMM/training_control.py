"""Shared plateau scheduling, stopping, label policy and safe run selection."""
import argparse
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path


def add_control_arguments(parser):
    parser.add_argument('--scheduler', choices=('plateau', 'none'), default='plateau')
    parser.add_argument('--scheduler-patience', type=int, default=3, help='Bad validation checks before the following check reduces LR')
    parser.add_argument('--scheduler-factor', type=float, default=0.5)
    parser.add_argument('--scheduler-cooldown', type=int, default=2)
    parser.add_argument('--min-lr', type=float, default=1e-6)
    parser.add_argument('--min-delta', type=float, default=1e-4, help='Absolute improvement threshold for scheduler and early stopping')
    parser.add_argument('--lr-grace', type=int, default=2, help='Validation checks allowed after the last LR reduction before stopping')
    parser.add_argument('--monitor', choices=('auto', 'dice', 'loss'), default='auto')
    parser.add_argument('--validation-labels', choices=('auto', 'yes', 'no'), default='auto')
    parser.add_argument('--experiment-id', default=None)
    parser.add_argument('--experiment-description', default=None)


def control_settings(args, labels):
    monitor = ('dice' if labels else 'loss') if args.monitor == 'auto' else args.monitor
    if monitor == 'dice' and not labels:
        raise ValueError('Monitoring Dice requires validation labels; select --monitor loss')
    return dict(scheduler=args.scheduler, scheduler_patience=args.scheduler_patience,
                factor=args.scheduler_factor, cooldown=args.scheduler_cooldown, min_lr=args.min_lr,
                min_delta=args.min_delta, patience=args.patience, grace=args.lr_grace,
                monitor=monitor, mode='max' if monitor == 'dice' else 'min')


class TrainingControl:
    def __init__(self, optimizer, settings, state=None):
        self.settings = dict(settings)
        s = self.settings
        if s['scheduler'] not in ('none', 'plateau') or s['mode'] not in ('min', 'max'):
            raise ValueError('Invalid scheduler or monitor direction')
        if any(s[k] < 0 for k in ('scheduler_patience','cooldown','patience','grace','min_delta','min_lr')):
            raise ValueError('Patience, cooldown, grace, thresholds and minimum LR must be nonnegative')
        if not 0 < s['factor'] < 1 or not all(math.isfinite(float(s[k])) for k in ('factor','min_delta','min_lr')):
            raise ValueError('Use a finite factor in (0,1), min_delta and min_lr')
        if s['scheduler'] != 'none' and s['patience'] and s['patience'] < s['scheduler_patience'] + 1 + s['grace']:
            raise ValueError('Early-stopping patience must be >= scheduler-patience + 1 + lr-grace, or 0 to disable stopping')
        if s['min_lr'] > min(g['lr'] for g in optimizer.param_groups):
            raise ValueError('min-lr must not exceed the current optimizer learning rate')
        self.optimizer = optimizer
        if s['scheduler']=='plateau':
            from torch.optim.lr_scheduler import ReduceLROnPlateau
        self.scheduler = (ReduceLROnPlateau(optimizer, mode=s['mode'], factor=s['factor'],
                          patience=s['scheduler_patience'], threshold=s['min_delta'], threshold_mode='abs',
                          cooldown=s['cooldown'], min_lr=s['min_lr'], eps=1e-12) if s['scheduler'] == 'plateau' else None)
        self.best, self.bad_checks, self.since_lr, self.checks = None, 0, s['grace'], 0
        if state:
            for key in ('best','bad_checks','since_lr','checks'):
                setattr(self, key, state.get(key, getattr(self, key)))
            if self.scheduler and state.get('scheduler'):
                self.scheduler.load_state_dict(state['scheduler'])
                # Explicit settings govern behavior; preserve scheduler counters and best metric.
                self.scheduler.patience = s['scheduler_patience']
                self.scheduler.factor = s['factor']
                self.scheduler.cooldown = s['cooldown']
                self.scheduler.threshold = s['min_delta']
                self.scheduler.threshold_mode = 'abs'
                self.scheduler.min_lrs = [s['min_lr']] * len(optimizer.param_groups)

    def update(self, value):
        if value is None or not math.isfinite(float(value)):
            raise FloatingPointError('The monitored validation metric must be finite')
        s = self.settings
        improved = self.best is None or (value > self.best + s['min_delta'] if s['mode']=='max' else value < self.best - s['min_delta'])
        if improved:
            self.best, self.bad_checks = float(value), 0
        else:
            self.bad_checks += 1
        old = [g['lr'] for g in self.optimizer.param_groups]
        if self.scheduler:
            self.scheduler.step(float(value))
        new = [g['lr'] for g in self.optimizer.param_groups]
        reduced = any(b < a for a,b in zip(old,new))
        self.since_lr = 0 if reduced else self.since_lr + 1
        self.checks += 1
        return dict(improved=improved, lr_reduced=reduced, old_lr=old, new_lr=new, stop=self.stopped)

    @property
    def stopped(self):
        s = self.settings
        return bool(s['patience'] and self.bad_checks >= s['patience'] and self.since_lr >= s['grace'])

    def state_dict(self):
        return dict(settings=self.settings, best=self.best, bad_checks=self.bad_checks, since_lr=self.since_lr,
                    checks=self.checks, scheduler=self.scheduler.state_dict() if self.scheduler else None)


def select_checkpoint(output, requested='auto'):
    output = Path(output)
    if requested not in (None, 'auto'):
        path = Path(requested).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'Explicit resume checkpoint not found: {path}')
        return path
    existing = [output / name for name in ('last.pt','best.pt') if (output/name).is_file()]
    if existing:
        if requested is None:
            raise FileExistsError(f'Checkpoint already exists in {output}; use --resume auto or a new directory')
        return existing[0]
    return None


def prepare_fresh_directory(output):
    """Preserve all previous contents instead of silently replacing results."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    items = [p for p in output.iterdir() if p.name not in ('training.lock','previous_attempts')]
    if items:
        from uuid import uuid4
        tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
        archive = output/'previous_attempts'/tag
        archive.mkdir(parents=True)
        for path in items:
            shutil.move(str(path), str(archive/path.name))
        print(f'No selected checkpoint. Starting fresh; previous files preserved in {archive}', flush=True)
    else:
        print(f'Starting a new training run: {output}', flush=True)


def validation_uses_labels(args, pairs):
    from pair_selection import subjects
    paths = [Path(args.root_dir)/args.labels_dir/name for name in subjects(pairs)]
    exists = [p.is_file() for p in paths]
    policy = getattr(args, 'validation_labels', 'auto')
    if policy == 'no':
        return False
    if policy == 'yes' or all(exists):
        if not all(exists):
            raise FileNotFoundError('Validation labels requested but missing: ' + str(next(p for p in paths if not p.is_file())))
        return True
    if any(exists):
        raise ValueError('Only some validation labels exist. Supply all, or explicitly use --validation-labels no')
    return False


def experiment_metadata(args):
    return dict(id=getattr(args,'experiment_id',None), description=getattr(args,'experiment_description',None))
