"""Check the full matrix, replay all exported models and prepare the demo."""
from scripts.run_experiments import *
from src.benchmark import LiteModel
import hashlib, itertools
from src.evaluation import confusion
R=Path('results')
cfg=yaml.safe_load(Path('configs/experiments.yaml').read_text())
grid=cfg['grid']

def merge():
    for stem in ['metrics','uci_har']:
        files=sorted(Path('data').glob(stem+'_*.csv'))
        if files:
            d=pd.concat(map(pd.read_csv,files))
            assert len(d)==(108 if stem=='metrics' else 30)
            d.sort_values(list(d.columns[:4])).to_csv(R/(stem+'.csv'),index=False)
    analyse(cfg,R)

def replay():
    norms,checks,counts={},{},[]
    for u in [False,True]:
        frame=pd.read_csv(R/('uci_har.csv' if u else 'metrics.csv'))
        split=json.loads((R/('uci_split.json' if u else 'split.json')).read_text())
        assert sum(map(len,split.values()))==len(set(sum(split.values(),[])))==(30 if u else 51)
        name='dataset' if u else 'sensor'
        rates=cfg['uci_har']['rates_hz'] if u else grid['rates_hz']
        expected=set(itertools.product(['UCI_HAR'] if u else grid['sensors'],rates,['FP32','INT8'] if u else grid['precisions'],grid['seeds']))
        assert len(frame)==len(expected) and set(frame[[name,'rate_hz','precision','seed']].itertuples(index=False,name=None))==expected
        for (s,r),rows in frame.groupby([name,'rate_hz']):
            data=np.load(f"data/{'u' if u else 'w'}{r}.npz")
            X,y,g=[data[k] for k in ('X','y','g')]
            sensor='FUSION' if u else s
            parts=pp.partition(X,y,g,split,sensor)
            tr=X[np.isin(g,split['train']),:,pp.CHANNELS[sensor]]
            norms[f'{s}_{r}']=dict(mean=tr.mean((0,1)).tolist(),sd=tr.std((0,1)).tolist(),length=X.shape[1])
            if r==max(rates) and sensor=='FUSION':
                for part,(x,t,ids) in parts.items():
                    assert set(ids)==set(split[part])
                    counts.append(dict(dataset='HAR' if u else 'WISDM',split=part,people=len(set(ids)),windows=len(t),class_counts=json.dumps(np.bincount(t).tolist())))
            for row in rows.itertuples():
                path=Path('models/uci_har' if u else 'models')/row.precision.lower()/f'{s}_{r}_s{row.seed}.tflite'
                blob=path.read_bytes()
                assert len(blob)==row.size_bytes
                checks[str(path)]=hashlib.sha256(blob).hexdigest()
                lite=LiteModel(blob)
                assert lite.i['dtype']==lite.o['dtype']==(np.int8 if row.precision=='INT8' else np.float32)
                x,t,ids=parts['test']
                pred=lite.predict(x).argmax(1)
                people,cms=by_subject(t,pred,ids,6 if u else 5)
                assert people.tolist()==json.loads(row.test_subjects) and cms.tolist()==json.loads(row.test_cms),path
    Path('models/normalization.json').write_text(json.dumps(norms,indent=2))
    (R/'sha256.json').write_text(json.dumps(checks,indent=2))
    pd.DataFrame(counts).to_csv(R/'counts.csv',index=False)
    print('Replayed',len(checks),'models. All test confusion matrices match.')

def demo():
    a=pd.read_csv(R/'summary.csv')
    b=a[a.precision=='INT8']
    feasible=b[b.feasible].sort_values(['macs','size_bytes','val_f1'],ascending=[True,True,False])
    row=(feasible if len(feasible) else b.sort_values('val_f1',ascending=False)).iloc[0]
    s,r=row.sensor,int(row.rate_hz)
    path=f'models/int8/{s}_{r}_s42.tflite'
    blob=Path(path).read_bytes()
    m=LiteModel(blob)
    d=np.load(f'data/w{r}.npz')
    ids=json.loads((R/'split.json').read_text())['test']
    pick=[np.flatnonzero(np.isin(d['g'],ids)&(d['y']==j))[0] for j in range(5)]
    X=d['X'][pick,:,pp.CHANNELS[s]]
    cols=np.array('ax ay az gx gy gz'.split())[pp.CHANNELS[s]].tolist()
    meta=json.loads(Path('models/normalization.json').read_text())[f'{s}_{r}']
    labels=list(cfg['data']['activities'].values())
    meta.update(path=path,labels=labels,columns=cols,rate_hz=r,feasible=bool(row.feasible))
    Path('examples/demo.json').write_text(json.dumps(meta,indent=2))
    z=(X-np.float32(meta['mean']))/np.float32(meta['sd'])
    for x,label in zip(X,labels):
        np.savetxt(f'examples/{label}.csv',x,fmt='%.9g',delimiter=',',header=','.join(cols),comments='')
    def array(name,typ,v):
        vals=list(map(str,v))
        return f'alignas(16) const {typ} {name}[] = {{\n'+',\n'.join(','.join(vals[i:i+16]) for i in range(0,len(vals),16))+'\n};\n'
    header='#pragma once\n#include <stdint.h>\n'+array('model_data','unsigned char',blob)
    header+=array('inputs','int8_t',np.stack([m.prepare(x) for x in z]).ravel())
    out=[]
    for x in z:
        m(x)
        out.extend(m.it.get_tensor(m.o['index'])[0])
    header+=array('expected','int8_t',out)
    Path('firmware/model_data.h').write_text(header)
    print(meta)
if __name__=='__main__':
    merge()
    replay()
    demo()
