"""Regenerate PARAMETERS.md from the parsers that the scripts actually use.

Usage: python write_parameters_doc.py [--output PARAMETERS.md]
Sections: the launcher (run_baselines.py), training and inference of every learned model and variant, inference of the
conventional methods, and benchmark.py. Re-run after any change to baseline_cli.py, run_baselines.py or benchmark.py.
"""
import argparse
import datetime
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(parser):
    lines = ['| Argument(s) | Default | Choices / meaning |', '|---|---|---|']
    for action in parser._actions:
        if not action.option_strings or action.dest == 'help':
            continue
        names = ', '.join(f'`{name}`' for name in action.option_strings)
        default = action.default
        if default is argparse.SUPPRESS:
            default = '==SUPPRESS=='
        shown = f'`{json.dumps(default)}`' if not isinstance(default, str) or default != '==SUPPRESS==' else '`"==SUPPRESS=="`'
        meaning = str(list(action.choices)) if action.choices else (action.help or '')
        if action.choices and action.help:
            meaning = f'{list(action.choices)}; {action.help}'
        meaning = meaning.replace('|', '\\|').replace('%(default)s', str(action.default))
        lines.append(f'| {names} | {shown} | {meaning} |')
    return lines


def anchor(title):
    return title.lower().replace(' ', '-').replace('(', '').replace(')', '').replace('.', '')


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--output', default=str(HERE / 'PARAMETERS.md'))
    args = cli.parse_args()
    from baseline_cli import train_parser, infer_parser, CONVENTIONAL
    from run_baselines import REGISTRY, parser as launcher_parser
    from benchmark import parser as benchmark_parser
    learned = [name for name, (_, train, _) in REGISTRY.items() if train]
    sections = [('launcher run_baselines.py', launcher_parser())]
    sections += [(f'training {name}', train_parser(name)) for name in learned]
    sections += [(f'inference {name}', infer_parser(name)) for name in learned]
    sections += [(f'inference {name}', infer_parser(name)) for name in CONVENTIONAL]
    sections += [('benchmark', benchmark_parser())]
    out = ['# Current command-line parameters', '',
           f'Generated from the shipped parsers by `write_parameters_doc.py`. '
           'The recipes in `task_recipes/` call the launcher (`run_baselines.py`), which forwards the shared options to every '
           'model. Model architecture defaults are defined in configuration files and recorded in each run. '
           '`==SUPPRESS==` means an alias leaves the canonical option default unchanged.', '', '## Index', '']
    out += [f'- [{title}](#{anchor(title)})' for title, _ in sections]
    for title, parser in sections:
        out += ['', f'## {title}', ''] + rows(parser)
    Path(args.output).write_text('\n'.join(out) + '\n')
    print(f'wrote {args.output}: {len(sections)} sections')


if __name__ == '__main__':
    main()
