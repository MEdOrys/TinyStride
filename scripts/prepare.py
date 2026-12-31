from scripts.run_experiments import *
cfg=yaml.safe_load(Path('configs/experiments.yaml').read_text())
seg,sp=wisdm(cfg,Path('data/raw'),Path('results'))
print(sp,flush=True)
for rate in cfg['grid']['rates_hz']:
    X,y,g=pp.make_windows(seg,20//rate,cfg)
    print(rate,X.shape,np.unique(g).size,flush=True)
    np.savez(f'data/w{rate}.npz',X=X,y=y,g=g)
