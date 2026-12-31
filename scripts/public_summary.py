"""Export aggregate test scores and confusion counts without participant IDs."""
import numpy as np
import pandas as pd
import json
from pathlib import Path
def export(source,destination):
    destination.mkdir(exist_ok=True,parents=True)
    for stem in ['metrics','baselines','uci_har']:
        d=pd.read_csv(source/(stem+'.csv'))
        d['test_confusion']=d.test_cms.map(lambda x:json.dumps(np.array(json.loads(x)).sum(0).tolist()))
        d.drop(columns=['test_subjects','test_cms']).to_csv(destination/(stem+'.csv'),index=False)
if __name__=='__main__':
    export(Path('results'),Path('aggregate'))
