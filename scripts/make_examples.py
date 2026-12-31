"""Rebuild example windows and firmware vectors from the original WISDM archive."""
from pathlib import Path
from scripts.run_experiments import find, pp
from scripts.release import demo, cfg
import json
import numpy as np

if __name__ == '__main__':
    Path('examples').mkdir(exist_ok=True)
    Path('firmware').mkdir(exist_ok=True)
    rate=json.loads(Path('examples/demo.json').read_text())['rate_hz']
    segments,_=pp.load_wisdm(find('data/raw','raw'),cfg)
    X,y,g=pp.make_windows(segments,20//rate,cfg)
    np.savez(f'data/w{rate}.npz',X=X,y=y,g=g)
    split=pp.split_subjects(g,cfg)
    Path('results/split.json').write_text(json.dumps({k:v.tolist() for k,v in split.items()}))
    demo()
