"""Offline verification of the bundled release. No downloads or training."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from src.benchmark import LiteModel
from src.evaluation import summary
from src.pareto import choose
from scripts.predict import windows

R=Path(__file__).parents[1]

def test_exports():
    hashes=json.loads((R/'results/sha256.json').read_text())
    assert len(hashes)==138
    for path,digest in hashes.items():
        blob=(R/path).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==digest
        model=LiteModel(blob)
        if '/int8/' in path:
            assert model.i['dtype']==model.o['dtype']==np.int8
            assert all(t['dtype']!=np.float32 for t in model.it.get_tensor_details())
            assert model.i['quantization'][0]>0

def test_scores():
    for stem,n in [('baselines',9),('metrics',108),('uci_har',30)]:
        d=pd.read_csv(R/f'results/{stem}.csv')
        assert len(d)==n
        for row in d.itertuples():
            cm=(np.array(json.loads(row.test_confusion)) if hasattr(row,"test_confusion") else np.array(json.loads(row.test_cms)).sum(0))
            for k,v in summary(cm).items():
                assert abs(getattr(row,'test_'+k)-v)<1e-10

def test_decision():
    d=pd.read_csv(R/'results/summary.csv')
    limits=yaml.safe_load((R/'configs/experiments.yaml').read_text())['constraints']
    _,_,i=choose(d[['sensor','rate_hz','precision','macs','size_bytes','val_f1']],limits)
    assert d.selected.sum()==1 and d.loc[i,'selected'] and d.loc[i,'pareto']

import pytest

@pytest.mark.skipif(not (R/"firmware/model_data.h").exists(), reason="Run python -m scripts.make_examples for local vectors")
def test_vectors():
    meta=json.loads((R/'examples/demo.json').read_text())
    m=LiteModel((R/meta['path']).read_bytes())
    h=(R/'firmware/model_data.h').read_text()
    def vector(name):
        return np.fromstring(h.split(name+'[] = {')[1].split('}')[0],sep=',',dtype=int)
    assert bytes(vector('model_data').tolist())==(R/meta['path']).read_bytes()
    for i,a in enumerate(meta['labels']):
        w=windows(R/'examples'/f'{a}.csv',meta,meta['rate_hz'])
        assert np.array_equal(m.prepare(w[0]).ravel(),vector('inputs').reshape(5,-1)[i])
        m(w[0])
        assert np.array_equal(m.it.get_tensor(m.o['index'])[0],vector('expected').reshape(5,-1)[i])
