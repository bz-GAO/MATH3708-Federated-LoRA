"""Run predeclared independent seeds, then summarize final test scores (not weights).

python scripts/run_seeds.py --config configs/a100.yaml --set fed.mode=federated
"""
import argparse
import json
import statistics
import sys
from pathlib import Path
from datetime import datetime
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fedlora.config import load_config, deep_update, parse_dot_overrides
from fedlora.fed.loop import run

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',required=True)
    ap.add_argument('--set',nargs='*',default=[])
    args=ap.parse_args()
    cfg=deep_update(load_config(args.config),parse_dot_overrides(args.set))
    seeds=cfg.get('experiment',{}).get('seeds',[42,43,44])
    if len(set(seeds)) != len(seeds) or len(seeds)<2:
        raise ValueError('At least two distinct seeds are required')
    root=Path(cfg['output_dir'])/('seeds_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    rows=[]
    for seed in seeds:
        c=deep_update(cfg,{'seed':seed,'output_dir':str(root/f'seed_{seed}')})
        run(c)
        result=json.loads((Path(c['output_dir'])/'final_test.json').read_text(encoding='utf-8'))
        scores={}
        for metric in ('loss','accuracy','macro_accuracy','ppl'):
            values=[x[metric] for x in result['clients'].values() if metric in x]
            if values:
                scores['mean_client_'+metric]=statistics.mean(values)
            if metric in result:
                scores['global_'+metric]=result[metric]
        rows.append({'seed':seed,'scores':scores})
    keys=set.intersection(*(set(r['scores']) for r in rows))
    summary={k:{'mean':statistics.mean(r['scores'][k] for r in rows),
                'sample_std':statistics.stdev(r['scores'][k] for r in rows)} for k in sorted(keys)}
    (root/'summary.json').write_text(json.dumps({'runs':rows,'summary':summary},indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()
