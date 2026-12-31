from src.figures import *
from run_experiments import find
def workflow(out):
    fig,ax=plt.subplots(figsize=(8,3.3))
    ax.set(xlim=(0,3),ylim=(0,2))
    ax.axis('off')
    for i,(title,detail) in enumerate([
        ('Wrist signals','51 people   /   5 activities'),('Align & filter','5 s windows   /   50% overlap'),('Train','3 inputs × 4 rates × 3 seeds'),
        ('Export','FP32   /   FP16   /   INT8'),('Select on validation','F1 floor   /   bytes   /   MACs'),('Evaluate','8 test subjects   /   2,000 draws')]):
        x,y=i%3+.05,1.9-i//3
        ax.text(x,y,f'0{i+1}',fontsize=10,color='#00867D',weight='bold')
        ax.plot([x,x+.87],[y-.09]*2,color='#00867D',lw=1.2)
        ax.text(x,y-.34,title,fontsize=11,weight='bold',color='#173555')
        ax.text(x,y-.56,detail,fontsize=8,color='#375168')
    save(fig,out,'fig1_framework')
if __name__=='__main__':
    out=ROOT/'results/figures'
    workflow(out)
    main()
