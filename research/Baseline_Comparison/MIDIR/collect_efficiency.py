import argparse
import csv
import json
from pathlib import Path


def collect(root):
    rows=[]
    for path in sorted(Path(root).rglob('efficiency.json')):
        report=json.loads(path.read_text())
        epochs=report.get('epochs',[])
        timing=report.get('timing',{})
        def maximum(key):
            return max((row[key] for row in epochs if row.get(key) is not None),default=None)
        rows.append(dict(model=report['model'],variant=report.get('variant',report['model']),
            phase='training' if 'epochs' in report else 'synthetic_benchmark' if report.get('input_source','').startswith('synthetic') else 'testing',
            parameters_total=report['parameters_total'],parameters_trainable=report['parameters_trainable'],
            inference_gmacs=report.get('inference_compute',{}).get('gmacs'),
            gmac_status=report.get('inference_compute',{}).get('status','not_measured'),
            inference_mean_seconds=timing.get('mean_seconds'),inference_std_seconds=timing.get('std_seconds'),
            inference_median_seconds=timing.get('median_seconds'),timed_predictions=timing.get('count'),
            training_peak_allocated_gib=maximum('train_peak_allocated_gib'),training_peak_reserved_gib=maximum('train_peak_reserved_gib'),
            testing_peak_allocated_gib=report.get('peak_allocated_gib'),testing_peak_reserved_gib=report.get('peak_reserved_gib'),
            grid='x'.join(map(str,report['padded_shape'])),precision=report.get('precision'),
            gpu=report.get('gpu_name'),device=report.get('device'),torch_version=report.get('torch_version'),
            mc_samples=report.get('mc_samples'),checkpoint=report.get('checkpoint'),report=str(path.resolve())))
    return rows


def main(argv=None):
    parser=argparse.ArgumentParser(description='Collect measured neural model efficiency reports into one comparison CSV')
    parser.add_argument('--output-root',default='experiments/baselines')
    parser.add_argument('--csv',help='Default: output-root/model_efficiency.csv')
    args=parser.parse_args(argv)
    rows=collect(args.output_root)
    if not rows:
        parser.error('No efficiency.json reports found; run training, inference or profile_baseline.py first')
    output=Path(args.csv or Path(args.output_root)/'model_efficiency.csv').expanduser().resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Collected {len(rows)} reports: {output}')
    return output


if __name__=='__main__':
    main()
