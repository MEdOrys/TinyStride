"""Run the bundled INT8 model on one or more uniform-rate motion trials."""
import argparse,json
from pathlib import Path
import numpy as np
from src.benchmark import LiteModel
from src.signal_processing import reduced_windows
from src.evaluation import summary,confusion

ROOT=Path(__file__).resolve().parents[1]

def windows(path,meta,hz):
    names=meta['columns']
    if path.open().readline().strip().split(',')!=names:
        raise ValueError(f'{path} requires exactly {names} in that order')
    x=np.loadtxt(path,delimiter=',',skiprows=1,ndmin=2)
    if x.shape[1]!=len(names) or not np.isfinite(x).all() or len(x)<5*hz:
        raise ValueError('Each trial needs at least 5 seconds of finite samples')
    if hz not in (20,meta['rate_hz']):
        raise ValueError('Use uniform 20 Hz or the demo model rate')
    w=reduced_windows(x,hz//meta['rate_hz'],5*hz,5*hz)
    return (w.astype('float32')-np.float32(meta['mean']))/np.float32(meta['sd'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('files',nargs='*',type=Path)
    p.add_argument('--hz',type=int,help='Input Hz, defaults to the model rate')
    args=p.parse_args()
    m=json.loads((ROOT/'examples/demo.json').read_text())
    labels=m['labels']
    if not args.files and not (ROOT/'examples/Walking.csv').is_file():
        p.error("Provide a motion CSV or run python data/download_data.py and python -m scripts.make_examples first.")
    lite=LiteModel((ROOT/m['path']).read_bytes())
    y,pred=[],[]
    print('trial,window,prediction,score')
    for f in args.files or [ROOT/'examples'/f'{a}.csv' for a in labels]:
        probs=lite.predict(windows(f,m,args.hz or m['rate_hz']))
        for i,v in enumerate(probs):
            j=int(v.argmax())
            print(f'{f.name},{i},{labels[j]},{v[j]:.4f}')
            truth=f.stem.split('_')[0]
            if truth in labels:
                y.append(labels.index(truth))
                pred.append(j)
    if len(set(y))==5:
        cm=confusion(np.array(y),np.array(pred),5)
        print('Labelled windows only. Rows = truth, columns = predictions',labels)
        print(cm)
        print(summary(cm))
if __name__=='__main__':
    main()
