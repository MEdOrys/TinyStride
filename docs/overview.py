"""Generate the README figure, in light and dark, from the released WISDM summary table."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

root = Path(__file__).resolve().parents[1]
data = pd.read_csv(root / "results/summary.csv")
ref = data.query("sensor == 'FUSION' and precision == 'FP32' and rate_hz == 20").iloc[0]
pick = data[data.selected].iloc[0]
THEMES = {
    "overview.png": ("white", "#DBE4E6", "#122E40", "#4F6576", "#007969", "#B04C27", "#38668F"),
    "overview-dark.png": ("#0D1117", "#26323A", "#E6EFF0", "#8FA3AD", "#5CC9B3", "#F2915F", "#7FB2E0"),
}


def draw(name, paper, rule, ink, grey, green, rust, blue):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":ink,
                         "axes.edgecolor":ink,"axes.facecolor":paper,"axes.spines.top":False,"axes.spines.right":False,
                         "xtick.color":ink,"ytick.color":ink,"axes.labelcolor":ink})
    f=plt.figure(figsize=(12,4.75),facecolor=paper)
    for x,letter,title in [(.034,"a","Recognition by sampling rate"),(.563,"b","Cost per five-second window")]:
        f.text(x,.89,letter,fontsize=18,color=green,weight="bold")
        f.text(x+.03,.89,title,fontsize=15,weight="bold")
    a=f.add_axes([.095,.19,.392,.52])
    a.set_axisbelow(True)
    a.grid(axis="y",color=rule)
    for sensor,label,c,marker,ls in [("FUSION","Both",green,"o","-"),("ACC","Accelerometer",blue,"s","--"),("GYRO","Gyroscope",rust,"^",":")]:
        d=data[(data.sensor==sensor)&(data.precision=="FP32")].sort_values("rate_hz")
        a.plot(d.rate_hz,d.test_f1,color=c,lw=2.3,marker=marker,ms=7,mec=paper,ls=ls,label=label)
    a.set_xscale("log")
    a.set_xticks([2,5,10,20],["2","5","10","20"])
    a.minorticks_off()
    a.set(xlim=(1.75,23),ylim=(.59,.85),xlabel="Sampling rate (Hz)",ylabel="Test macro F1")
    a.legend(ncol=3,frameon=False,loc="lower center",bbox_to_anchor=(.5,1.015),columnspacing=1,handletextpad=.45,fontsize=10)
    for j,(key,title) in enumerate([("macs","Multiply–accumulates"),("size_bytes","File size (bytes)")]):
        y=.505-.318*j
        b=f.add_axes([.699,y,.267,.19])
        b.set(xlim=(0,1.33),ylim=(-.55,1.55)); b.axis("off")
        f.text(.564,y+.245,title,fontsize=12,weight="bold")
        f.text(.963,y+.245,f"−{1-pick[key]/ref[key]:.1%}",color=green,ha="right",weight="bold",fontsize=13)
        for z,(row,c) in enumerate([(ref,grey),(pick,green)]):
            ratio=row[key]/ref[key]
            b.barh(1-z,ratio,height=.61,color=c)
            b.text(-.055,1-z,f"{row.rate_hz} Hz {row.precision}",va="center",ha="right",fontsize=10.5)
            b.text(ratio+.04,1-z,f"{row[key]:,.0f}",va="center",fontsize=10.5)
    f.text(.034,.035,"WISDM wrist signals    /    Five activities    /    Three training seeds    /    Eight held-out participants",color=grey,fontsize=10)
    f.savefig(root/"docs"/name,dpi=180)
    plt.close(f)


for name, colors in THEMES.items():
    draw(name, *colors)
