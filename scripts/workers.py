"""Run one shard at a time per process. See scripts/reproduce.sh."""
from scripts.run_experiments import *
import itertools
cfg=yaml.safe_load(Path('configs/experiments.yaml').read_text())
grid=cfg['grid']
tasks=list(itertools.product(grid['rates_hz'],grid['sensors'],grid['seeds']))
tasks+=list(itertools.product(cfg['uci_har']['rates_hz'],['HAR'],grid['seeds']))
i,n=map(int,sys.argv[1:])
for rate,sensor,seed in tasks[i::n]:
    u=sensor=='HAR'
    if u:
        key=dict(dataset='UCI_HAR',rate_hz=rate)
        data=np.load(f'data/u{rate}.npz')
    else:
        key=dict(sensor=sensor,rate_hz=rate)
        data=np.load(f'data/w{rate}.npz')
    split=json.loads(Path('results/'+('uci_' if u else '')+'split.json').read_text())
    parts=pp.partition(data['X'],data['y'],data['g'],split,'FUSION' if u else sensor)
    st=Store(f"data/{'uci_har' if u else 'metrics'}_{i}.csv",[*key,'precision','seed'])
    run_cnn(st,parts,6 if u else 5,key,seed,cfg,Path('models/uci_har' if u else 'models'),['FP32','INT8'] if u else grid['precisions'])
