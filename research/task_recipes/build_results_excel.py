#!/usr/bin/env python3
"""Collect the test results of one or more datasets into one Excel workbook per dataset.

Usage: python build_results_excel.py [--datasets OASIS LPBA40 Mindboggle101 AbdomenMRCT AbdomenCTCT] [--experiments ../experiments]
                                     [--label-metrics dice hd95 assd] [--label-names names.json] [--output-dir DIR]

It reads the layout the recipes write:
  <experiments>/<DATASET>/votemorph_v2/<variant>/<track>/testing*/run_*/*-summary.json    VoteMorph (votemorph_v2)
  <experiments>/<DATASET>/votemorph/<variant>/<track>/testing*/run_*/*-summary.json       VoteMorph (older output folder)
  <experiments>/<DATASET>/baselines/<track>/<model>/testing*/run_*/*-summary.json          learned baselines
  <experiments>/<DATASET>/baselines/conventional/<method>/testing*/run_*/*-summary.json    conventional methods
and writes <output-dir or experiments/DATASET>/results_<DATASET>.xlsx. A sheet holds one track and one test set; the
tested checkpoint is best.pt (highest validation score). Each sheet shows the dataset name,
then the VoteMorph, learned-baseline and conventional sections. There is one row per model, and each metric has
its mean and SD over the test pairs: first the volume metrics, then the per-label metrics. The best value of each
metric is highlighted. The newest run_* folder of a testing folder is used. Needs openpyxl.
"""
import argparse
import json
import math
import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
DATASETS = ('OASIS', 'LPBA40', 'Mindboggle101', 'AbdomenMRCT', 'AbdomenCTCT')
VOTEMORPH_ORDER = ('votemorph_disp', 'votemorph_svf', 'votemorph_coarsetofine_disp', 'votemorph_coarsetofine_svf',
                    'votemorph_coarsetofinest_disp', 'votemorph_coarsetofinest_svf')
LEARNED_ORDER = ('VxmDense_1', 'VxmDense_2', 'VoxelMorph', 'VoxelMorph-diff', 'TransMorph', 'TransMorph-Large',
                 'TransMorph-Small', 'TransMorph-Tiny', 'TransMorph_bspl', 'TransMorph_Bayes', 'TransMorph_diff',
                 'CycleMorph', 'MIDIR', 'ViTVNet', 'PVT', 'nnFormer', 'UTSRMorph', 'UTSRMorph-Small', 'UTSRMorph-Large',
                 'OTMorph', 'GroupMorph', 'ModeTv2', 'ModeTv2-Large', 'ModeTv2-diff', 'ModeTv2-diff-Large', 'TransMatch', 'GMF')
CONVENTIONAL_ORDER = ('NiftyReg', 'SyN', 'LDDMM', 'deedsBCV')
MODEL_NOTES = {'GMF': 're-implemented from the paper (no official code)'}   # appended to the Note column of a tested row
TRACK_ORDER = ('unsupervised', 'semisupervised')
CHECKPOINT_ORDER = ('best',)
SECTIONS = (('votemorph_v2', 'VoteMorph'), ('votemorph', 'VoteMorph (older output folder)'),
            ('learned', 'Learned baselines'), ('conventional', 'Conventional methods'))

# Volume metrics: (group, header, where, key, higher is better, scale, number format, has SD).
# where: rq = registration_quality, jac = jacobian_and_deformation, time = timing.aggregate,
# mem = memory.inference, cc = computational_complexity, gmacs = computational_complexity.inference.
METRICS = (
    ('Accuracy', 'Dice', 'rq', 'dice', True, 1, '0.0000', True),
    ('Accuracy', 'HD95', 'rq', 'hd95', False, 1, '0.000', True),
    ('Accuracy', 'ASSD', 'rq', 'assd', False, 1, '0.000', True),
    ('Regularity', 'Fold % (J<=0, grid)', 'jac', 'nonpositive_jacobian', False, 100, '0.0000', True),
    ('Regularity', 'Fold % (J<=0, {mask})', 'jac', 'nonpositive_jacobian_brain', False, 100, '0.0000', True),
    ('Regularity', 'Folded cells % ({mask}, cellB)', 'jac', 'cell_fold_fraction_brain', False, 100, '0.0000', True),
    ('Regularity', 'SDlogJ ({mask})', 'jac', 'log_jacobian_std_positive_brain', False, 1, '0.0000', True),
    ('Regularity', 'SDlogJ (grid)', 'jac', 'log_jacobian_std_positive', False, 1, '0.0000', True),
    ('Image similarity', 'NCC', 'rq', 'ncc', True, 1, '0.0000', True),
    ('Image similarity', 'SSIM', 'rq', 'ssim', True, 1, '0.0000', True),
    ('Image similarity', 'PSNR (dB)', 'rq', 'psnr', True, 1, '0.00', True),
    ('Image similarity', 'MSE', 'rq', 'mse', False, 1, '0.00000', True),
    ('Cost', 'Time per pair (s)', 'time', 'registration_seconds', False, 1, '0.000', True),
    ('Cost', 'Peak GPU memory (GiB)', 'mem', 'peak_cuda_memory_gib', False, 1, '0.00', True),
    ('Cost', 'Parameters (M)', 'cc', 'parameters_total', False, 1e-6, '0.000', False),
    ('Cost', 'GMACs', 'gmacs', 'gmacs', False, 1, '0.0', False),
)
# Before-registration reference row: the metric keys that have a prealigned_* value.
PREALIGNED = {'dice', 'hd95', 'assd', 'ssim', 'psnr'}
LABEL_METRICS = {'dice': ('Dice', True, '0.000'), 'hd95': ('HD95', False, '0.00'), 'assd': ('ASSD', False, '0.00')}

THIN = Side(style='thin', color='B7B7B7')
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
FILLS = {
    'title': PatternFill('solid', fgColor='1F3864'), 'group': PatternFill('solid', fgColor='D9E1F2'),
    'header': PatternFill('solid', fgColor='EDEDED'), 'reference': PatternFill('solid', fgColor='F2F2F2'),
    'votemorph_v2': PatternFill('solid', fgColor='F8CBAD'), 'votemorph': PatternFill('solid', fgColor='FCE4D6'), 'learned': PatternFill('solid', fgColor='E2EFDA'),
    'conventional': PatternFill('solid', fgColor='FFF2CC'),
    'best': PatternFill('solid', fgColor='63BE7B'), 'section_best': PatternFill('solid', fgColor='C6EFCE'),
    'missing': PatternFill('solid', fgColor='F2F2F2'),
}


def number(value):
    """Finite float, or None for missing, non-numeric and infinite values."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def display(value):
    """Cell value: a finite number, 'inf'/'-inf' for the summary's infinity strings, or None."""
    if isinstance(value, str) and value in ('+inf', '-inf'):
        return value.lstrip('+')
    return number(value)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def newest_summary(testing_dir):
    """Newest run_*/<...>-summary.json of a testing folder."""
    found = sorted(testing_dir.glob('run_*/*-summary.json'), key=lambda path: path.stat().st_mtime)
    return found[-1] if found else None


def parse_testing_name(name, test_stems):
    """testing[_<test stem>][_symmetric] -> ('best', test stem). Symmetric-inference results get the stem suffix
    'symmetric', so they land on their own sheets. An older folder name ending in _best is read the same way."""
    rest = name[len('testing'):]
    symmetric = rest.endswith('_symmetric')
    rest = rest[:-len('_symmetric')] if symmetric else rest
    checkpoint = 'best'
    if rest.endswith('_best'):
        rest = rest[:-len('_best')]
    stem = rest[1:] if rest.startswith('_') else rest
    stem = (stem + '_symmetric').lstrip('_') if symmetric else stem
    if stem and stem not in test_stems:
        test_stems.append(stem)
    return checkpoint, stem


def collect(dataset_dir):
    """All test results of one dataset: {(section, track, checkpoint, stem, model): entry} and the model folders."""
    results, models, stems = {}, {}, []

    def add(section, track, model_dir, testing_dir):
        checkpoint, stem = parse_testing_name(testing_dir.name, stems)
        summary_path = newest_summary(testing_dir)
        if summary_path:
            results[(section, track, checkpoint, stem, model_dir.name)] = {'path': summary_path,
                                                                           'summary': read_json(summary_path)}

    for section in ('votemorph_v2', 'votemorph'):
        for model_dir in sorted((dataset_dir / section).glob('*')):
            for track_dir in sorted(p for p in model_dir.glob('*') if p.is_dir()):
                models.setdefault((section, track_dir.name), {})[model_dir.name] = track_dir
                for testing_dir in track_dir.glob('testing*'):
                    add(section, track_dir.name, model_dir, testing_dir)
    for track_dir in sorted((dataset_dir / 'baselines').glob('*')):
        section = 'conventional' if track_dir.name == 'conventional' else 'learned'
        track = None if section == 'conventional' else track_dir.name
        for model_dir in sorted(p for p in track_dir.glob('*') if p.is_dir()):
            if section == 'learned':
                models.setdefault(('learned', track), {})[model_dir.name] = model_dir
            else:
                models.setdefault(('conventional', None), {})[model_dir.name] = model_dir
            for testing_dir in model_dir.glob('testing*'):
                add(section, track, model_dir, testing_dir)
    return results, models, stems


def ordered(names, order):
    rank = {name: index for index, name in enumerate(order)}
    return sorted(names, key=lambda name: (rank.get(name, len(order)), name.lower()))


def track_rank(track):
    return (TRACK_ORDER.index(track) if track in TRACK_ORDER else len(TRACK_ORDER), track)


def sheet_title(track, checkpoint, stem, used):
    short = {'unsupervised': 'Unsup', 'semisupervised': 'Semi'}
    track_name = short.get(track) or (track or 'conventional').replace('semisupervised_dice', 'Semi D')
    parts = [track_name]
    if stem:
        parts.append(stem.replace('registration_', '').replace('_test', ''))
    title = re.sub(r'[\[\]:*?/\\]', '-', ' '.join(parts))[:31]
    while title in used:
        title = title[:28] + f' {len(used)}'
    used.add(title)
    return title


def describe(track, checkpoint, stem):
    tracks = {'unsupervised': 'unsupervised (Dice weight 0)', 'semisupervised': 'semi-supervised (Dice weight 1)'}
    text = tracks.get(track) or (f'semi-supervised (Dice weight {track.removeprefix("semisupervised_dice")})'
                                 if track else 'conventional methods only')
    text += ' | checkpoint: best.pt (highest validation score)'
    if stem:
        text += f' | test set: {stem}'
    return text


def metric_value(summary, where, key):
    """(mean, SD) of one volume metric from a summary; values may be None."""
    if not summary:
        return None, None
    if where == 'cc':
        return summary.get('computational_complexity', {}).get(key), None
    if where == 'gmacs':
        return (summary.get('computational_complexity', {}).get('inference') or {}).get(key), None
    block = {'rq': summary.get('registration_quality'), 'jac': summary.get('jacobian_and_deformation'),
             'time': summary.get('timing', {}).get('aggregate'),
             'mem': (summary.get('memory') or {}).get('inference')}[where] or {}
    return block.get(f'{key}_mean'), block.get(f'{key}_std')


def scaled(value, scale):
    shown = display(value)
    return shown * scale if isinstance(shown, float) else shown


def label_ids(summaries, metrics):
    ids = set()
    for summary in summaries:
        for key in (summary or {}).get('registration_quality', {}):
            for metric in metrics:
                match = re.fullmatch(rf'{metric}_label_(\d+)_mean', key)
                if match:
                    ids.add(int(match.group(1)))
    return sorted(ids)


def row_note(section, track_dir, checkpoint, entry):
    """Status text for a row: the training stop reason, or why the row has no results."""
    result = read_json(track_dir / 'training' / 'training_result.json') if track_dir and section != 'conventional' else None
    if entry is None:
        if result is None and section != 'conventional':
            return 'not trained / still training'
        return 'not tested'
    if result:
        parts = [f"epoch {result.get('epoch')}", str(result.get('stop_reason') or result.get('status') or '')]
        parts += [MODEL_NOTES[track_dir.name]] if track_dir.name in MODEL_NOTES else []
        return ', '.join(part for part in parts if part)
    return ''


def write_sheet(sheet, dataset, track, checkpoint, stem, rows, ids, label_metrics, label_names, mask_name):
    columns = []   # (group, header, kind, key, higher, format) for every numeric column
    for group, header, where, key, higher, scale, fmt, has_sd in METRICS:
        name = header.format(mask=mask_name)
        columns.append((group, name, 'mean', (where, key, scale), higher, fmt))
        if has_sd:
            columns.append((group, name, 'sd', (where, key, scale), higher, fmt))
    for metric in label_metrics:
        label, higher, fmt = LABEL_METRICS[metric]
        for label_id in ids:
            name = f'{label} {label_names.get(str(label_id), f"label {label_id}")}'
            columns.append((f'{label} per label', name, 'mean', ('rq', f'{metric}_label_{label_id}', 1), higher, fmt))
            columns.append((f'{label} per label', name, 'sd', ('rq', f'{metric}_label_{label_id}', 1), higher, fmt))
    fixed = ('Model', 'Pairs', 'Note')
    first = len(fixed) + 1
    last = first + len(columns) - 1

    sheet.cell(1, 1, f'{dataset}').font = Font(bold=True, size=16, color='FFFFFF')
    sheet.row_dimensions[1].height = 24
    for column in range(1, last + 1):
        sheet.cell(1, column).fill = FILLS['title']
    sheet.cell(2, 1, describe(track, checkpoint, stem)).font = Font(italic=True)
    sheet.cell(3, 1, 'Mean and population SD over the test pairs. Dark green: best of the sheet; light green: '
                     'best within its section. Arrows: higher (↑) or lower (↓) is better. '
                     f'"{mask_name}" = the fixed image mask; "grid" = the whole image grid.').font = Font(size=9)

    header_group, header_metric, header_stat = 5, 6, 7
    for index, name in enumerate(fixed, 1):
        sheet.cell(header_metric, index, name)
        sheet.merge_cells(start_row=header_metric, start_column=index, end_row=header_stat, end_column=index)
    previous_group = previous_metric = None
    group_start = metric_start = first
    for offset, (group, name, kind, _source, higher, _fmt) in enumerate(columns + [(None, None, None, None, None, None)]):
        column = first + offset
        if group != previous_group:
            if previous_group is not None and column - 1 > group_start:
                sheet.merge_cells(start_row=header_group, start_column=group_start, end_row=header_group, end_column=column - 1)
            group_start = column
            if group is not None:
                sheet.cell(header_group, column, group)
        if (group, name) != (previous_group, previous_metric):
            if previous_metric is not None and column - 1 > metric_start:
                sheet.merge_cells(start_row=header_metric, start_column=metric_start, end_row=header_metric, end_column=column - 1)
            metric_start = column
            if name is not None:
                sheet.cell(header_metric, column, f'{name} {"↑" if higher else "↓"}')
        if kind is not None:
            sheet.cell(header_stat, column, 'Mean' if kind == 'mean' else 'SD')
        previous_group, previous_metric = group, name
    for row in (header_group, header_metric, header_stat):
        for column in range(1, last + 1):
            cell = sheet.cell(row, column)
            cell.font = Font(bold=True)
            cell.fill = FILLS['group' if row == header_group else 'header']
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
            cell.border = BOX

    def value_of(summary, source, kind):
        where, key, scale = source
        mean, sd = metric_value(summary, where, key)
        return scaled(mean if kind == 'mean' else sd, scale)

    counts = [entry['summary'].get('evaluation', {}).get('pairs') for _section, entries in rows
              for _name, _note, entry in entries if entry and entry['summary']]
    common_pairs = max(set(counts), key=counts.count) if counts else None
    row_index = header_stat + 1
    data_rows = []   # (row index, section) of rows that take part in the highlighting
    reference = next((entry['summary'] for _section, entries in rows for _name, _note, entry in entries
                      if entry and entry['summary']), None)
    if reference:
        sheet.cell(row_index, 1, 'Before registration (after prealignment)')
        sheet.cell(row_index, 2, reference.get('evaluation', {}).get('pairs'))
        for offset, (_group, _name, kind, (where, key, scale), _higher, fmt) in enumerate(columns):
            if where == 'rq' and key in PREALIGNED:
                cell = sheet.cell(row_index, first + offset, value_of(reference, ('rq', f'prealigned_{key}', scale), kind))
                cell.number_format = fmt
        for column in range(1, last + 1):
            sheet.cell(row_index, column).fill = FILLS['reference']
            sheet.cell(row_index, column).font = Font(italic=True)
            sheet.cell(row_index, column).border = BOX
        row_index += 1

    for section, entries in rows:
        title = dict(SECTIONS)[section]
        sheet.cell(row_index, 1, title).font = Font(bold=True, size=12)
        for column in range(1, last + 1):
            sheet.cell(row_index, column).fill = FILLS[section]
        row_index += 1
        if not entries:
            sheet.cell(row_index, 1, '(no results)').font = Font(italic=True, color='808080')
            row_index += 1
            continue
        for name, note, entry in entries:
            summary = entry['summary'] if entry else None
            pairs = (summary or {}).get('evaluation', {}).get('pairs')
            if summary and pairs != common_pairs:
                note = f'{note}; tested on {pairs} pairs, most rows on {common_pairs}'.lstrip('; ')
            sheet.cell(row_index, 1, name).font = Font(bold=True)
            sheet.cell(row_index, 2, pairs)
            sheet.cell(row_index, 3, note)
            if summary and pairs != common_pairs:
                sheet.cell(row_index, 3).font = Font(color='C00000')
            for offset, (_group, _name, kind, source, _higher, fmt) in enumerate(columns):
                if summary:
                    cell = sheet.cell(row_index, first + offset, value_of(summary, source, kind))
                    cell.number_format = fmt
                    cell.alignment = Alignment(horizontal='right')
            for column in range(1, last + 1):
                sheet.cell(row_index, column).border = BOX
                if summary is None:
                    sheet.cell(row_index, column).fill = FILLS['missing']
                    sheet.cell(row_index, column).font = Font(italic=True, color='808080')
            if summary:
                data_rows.append((row_index, section))
            row_index += 1

    # Highlight the best mean of every metric: over the whole sheet, and within each section.
    for offset, (_group, _name, kind, _source, higher, _fmt) in enumerate(columns):
        if kind != 'mean':
            continue
        column = first + offset
        values = [(row, section, sheet.cell(row, column).value) for row, section in data_rows]
        values = [(row, section, value) for row, section, value in values if isinstance(value, (int, float))]
        if len(values) < 2:
            continue
        pick = max if higher else min
        best = pick(value for _row, _section, value in values)
        for section in {section for _row, section, _value in values}:
            in_section = [(row, value) for row, sec, value in values if sec == section]
            section_best = pick(value for _row, value in in_section)
            for row, value in in_section:
                if math.isclose(value, best, rel_tol=1e-9, abs_tol=1e-12):
                    fill, bold = FILLS['best'], True
                elif len(in_section) > 1 and math.isclose(value, section_best, rel_tol=1e-9, abs_tol=1e-12):
                    fill, bold = FILLS['section_best'], True
                else:
                    continue
                for target in (column, column + 1) if (offset + 1 < len(columns) and columns[offset + 1][2] == 'sd') else (column,):
                    sheet.cell(row, target).fill = fill
                sheet.cell(row, column).font = Font(bold=bold)

    sheet.column_dimensions['A'].width = 34
    sheet.column_dimensions['B'].width = 7
    sheet.column_dimensions['C'].width = 30
    for column in range(first, last + 1):
        sheet.column_dimensions[get_column_letter(column)].width = 10
    sheet.row_dimensions[header_metric].height = 45
    sheet.freeze_panes = sheet.cell(header_stat + 1, first)


def write_legend(sheet, dataset, mask_name, sources):
    lines = [
        (f'{dataset}: how to read the result sheets', True),
        ('', False),
        ('Sheets: one per track (Unsup = Dice weight 0, Semi = Dice weight 1, Semi D<w> = Dice weight w) and test set. '
         'The tested checkpoint is best.pt, the epoch with the highest validation score.', False),
        ('Conventional methods have no training, track or checkpoint; the same rows appear on every sheet.', False),
        ('Values: mean and population SD over the test pairs of the newest run_* folder.', False),
        ('Highlighting: dark green = best value of the sheet (ties all highlighted); light green = best within its section.', False),
        ('Grey rows: model folder exists but has no result for this sheet (see the Note column).', False),
        ('', False),
        ('Dice: label overlap after registration, mean over the labels of each pair.', False),
        ('HD95 / ASSD: 95th-percentile Hausdorff and average symmetric surface distance (image grid units).', False),
        ('Fold % (J<=0, grid): share of all grid voxels whose Jacobian determinant is <= 0 (the number papers report).', False),
        (f'Fold % (J<=0, {mask_name}): the same share inside the fixed image mask.', False),
        (f'Folded cells % ({mask_name}, cellB): share of voxel cells touching the mask with any folded tetrahedron; '
         'catches folds the voxel Jacobian misses.', False),
        (f'SDlogJ: standard deviation of log J over voxels with J > 0 ({mask_name} or whole grid); lower = smoother.', False),
        ('NCC / SSIM / PSNR / MSE: intensity similarity of the warped and fixed images.', False),
        ('Time per pair: model prediction only. Peak GPU memory: inference, this process. Parameters and GMACs: per prediction.', False),
        ('Per-label columns: the same metric for each label ID.', False),
        ('Full definitions: VoteMorph/docs/REGULARIZATION_AND_METRICS.md.', False),
        ('', False),
        ('Sources (summary file of every row):', True),
    ]
    for row, (text, bold) in enumerate(lines, 1):
        sheet.cell(row, 1, text).font = Font(bold=bold, size=14 if row == 1 else 11)
    row = len(lines) + 1
    for name, path in sources:
        sheet.cell(row, 1, name)
        sheet.cell(row, 2, str(path))
        row += 1
    sheet.column_dimensions['A'].width = 60
    sheet.column_dimensions['B'].width = 120


def build(dataset, dataset_dir, output, label_metrics, label_names):
    results, models, stems = collect(dataset_dir)
    if not results and not models:
        print(f'{dataset}: no results under {dataset_dir}; skipped')
        return None
    mask_name = 'mask' if dataset.startswith('Abdomen') else 'brain'
    tracks = sorted({track for (section, track) in models if section != 'conventional'}, key=track_rank)
    keys = sorted({(track, checkpoint, stem) for (section, track, checkpoint, stem, _model) in results if section != 'conventional'},
                  key=lambda key: (track_rank(key[0]), CHECKPOINT_ORDER.index(key[1]), stems.index(key[2]) if key[2] in stems else -1))
    # A track whose models are all untested still gets its sheets, so it shows up as missing.
    for track in tracks:
        if not any(key[0] == track for key in keys):
            keys += [(track, checkpoint, stem) for checkpoint in ('best',) for stem in (stems or [''])]
    if not keys:
        keys = [(None, 'best', stem) for stem in (stems or [''])]

    workbook = Workbook()
    workbook.remove(workbook.active)
    used, sources = set(), []
    for track, checkpoint, stem in keys:
        rows = []
        for section, order in (('votemorph_v2', VOTEMORPH_ORDER), ('votemorph', VOTEMORPH_ORDER), ('learned', LEARNED_ORDER), ('conventional', CONVENTIONAL_ORDER)):
            folders = models.get((section, None if section == 'conventional' else track), {})
            entries = []
            for name in ordered(folders, order):
                if section == 'conventional':
                    entry = next((results[key] for key in results if key[0] == 'conventional' and key[4] == name and key[3] == stem), None)
                else:
                    entry = results.get((section, track, checkpoint, stem, name))
                entries.append((name, row_note(section, folders[name], checkpoint, entry), entry))
            rows.append((section, entries))
        title = sheet_title(track, checkpoint, stem, used)
        summaries = [entry['summary'] for _section, entries in rows for _name, _note, entry in entries if entry]
        ids = label_ids(summaries, label_metrics)
        write_sheet(workbook.create_sheet(title), dataset, track, checkpoint, stem, rows, ids, label_metrics,
                    label_names, mask_name)
        sources += [(f'{title} | {name}', entry['path']) for _section, entries in rows for name, _note, entry in entries if entry]
    write_legend(workbook.create_sheet('Legend'), dataset, mask_name, sources)
    output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output)
    print(f'{dataset}: {len(keys)} sheet(s), {len(sources)} result row(s) -> {output}')
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--experiments', default=str(HERE.parent / 'experiments'), help='Folder holding <DATASET>/ result folders')
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS))
    parser.add_argument('--output-dir', help='Where to write results_<DATASET>.xlsx (default: next to each dataset folder)')
    parser.add_argument('--label-metrics', nargs='+', default=['dice'], choices=sorted(LABEL_METRICS),
                        help='Per-label metrics to add after the volume metrics (default: dice)')
    parser.add_argument('--label-names', help='Optional JSON {"<label id>": "name"} used in the per-label headers')
    args = parser.parse_args(argv)
    label_names = {str(k): v for k, v in (read_json(args.label_names) or {}).items()} if args.label_names else {}
    experiments = Path(args.experiments)
    for dataset in args.datasets:
        dataset_dir = experiments / dataset
        output = Path(args.output_dir) / f'results_{dataset}.xlsx' if args.output_dir else dataset_dir / f'results_{dataset}.xlsx'
        build(dataset, dataset_dir, output, args.label_metrics, label_names)


if __name__ == '__main__':
    main()
