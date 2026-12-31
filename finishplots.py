from illustrate import *
res=ROOT/'results'
out=res/'figures'
cfg=yaml.safe_load(Path('configs/experiments.yaml').read_text())
names=list(cfg['data']['activities'].values())
s,m=pd.read_csv(res/'summary.csv'),pd.read_csv(res/'metrics.csv')
baseline(res,out)
rates(s,names,out)
heat(s,out)
quant(s,pd.read_csv(res/'contrasts.csv'),out)
confusions(m,s,names,out)
pareto(s,cfg['constraints'],out)
replication(res,s,out)
