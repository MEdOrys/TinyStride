from scripts.run_experiments import *
cfg=yaml.safe_load(Path('configs/experiments.yaml').read_text())
root=find('data/raw','UCI HAR Dataset')
for rate in cfg['uci_har']['rates_hz']:
    X,y,g,sp=pp.load_uci_har(root,rate,cfg)
    Path('results/uci_split.json').write_text(json.dumps({k:v.tolist() for k,v in sp.items()}))
    print(rate,X.shape,flush=True)
    np.savez(f'data/u{rate}.npz',X=X,y=y,g=g)
