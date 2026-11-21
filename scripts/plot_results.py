"""Export source CSV and validation communication/training curves; final tests separate.

Optional matplotlib, installed in an isolated plotting environment (see server guide).
"""
import argparse
import csv
import json
from pathlib import Path
import shutil


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', nargs='+', required=True, help='LABEL=run_directory')
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    shutil.copy2(__file__, out / 'plot_results.py')
    rows, final = [], []
    for spec in args.runs:
        label, sep, location = spec.partition('=')
        if not sep:
            raise ValueError('Use LABEL=run_directory')
        directory = Path(location)
        cfg = json.loads((directory / 'config.json').read_text())
        manifest = json.loads((directory / 'run_manifest.json').read_text())
        if cfg['data']['task'] not in ('massive', 'mock_cls'):
            raise ValueError('Accuracy curves require a classification task')
        central_upload = manifest['central_upload_bytes'] if cfg['fed']['mode'] == 'centralized' else 0
        for row in json.loads((directory / 'history.json').read_text()):
            b = row['cumulative_budget']
            rows.append({'run': label, 'round': row['round'], 'split': 'validation',
                         'communication_bytes': b['upload_bytes'] + b['download_bytes'] + central_upload,
                         'tokens_seen': b['tokens_seen'], 'examples_seen': b['examples_seen'],
                         'macro_accuracy': row['macro_accuracy']})
        test = json.loads((directory / 'final_test.json').read_text())
        comm = test['communication']
        final.append({'run': label, 'split': 'test', 'macro_accuracy': test['macro_accuracy'],
                      'accuracy': test.get('accuracy'),
                      'communication_bytes': comm['upload_bytes'] + comm['download_bytes'],
                      'training_seconds': test['cumulative_budget']['training_seconds']})
    for name, records in [('validation.csv', rows), ('final_test.csv', final)]:
        with (out / name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for x, title in [('communication_bytes', 'Cumulative payload bytes (transport headers excluded)'),
                     ('tokens_seen', 'Training input tokens visited')]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for label in dict.fromkeys(r['run'] for r in rows):
            curve = [r for r in rows if r['run'] == label]
            ax.plot([r[x] for r in curve], [r['macro_accuracy'] for r in curve], marker='o', label=label)
        ax.set(xlabel=title, ylabel='Validation macro accuracy')
        ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
        for ext in ('png', 'svg'):
            fig.savefig(out / f'validation_{x}.{ext}', dpi=180)
        plt.close(fig)
    (out / 'README.txt').write_text('Validation curves only. Final test values are in final_test.csv. '
                                   'Centralized curves include one-time encoded JSON upload; '
                                   'final results additionally include final adapter distribution. '
                                   'Base acquisition/distribution and transport headers are excluded and reported separately.\n')


if __name__ == '__main__':
    main()
