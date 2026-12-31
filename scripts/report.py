"""Typeset the technical report from released tables and figures.

python -m scripts.report
"""
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from pathlib import Path
import pandas as pd
import numpy as np
import json
import re
R=Path('results')
m=pd.read_csv(R/'metrics.csv')
s=pd.read_csv(R/'summary.csv')
q=s[s.selected].iloc[0]
ref=s.query('sensor=="FUSION" and rate_hz==20 and precision=="FP32"').iloc[0]
# The paired interval needs participant-level counts, so it comes from the release verification log.
lo,hi=map(float,re.search(r'\[(-?[\d.]+), \+?(-?[\d.]+)\]',(R/'verification.txt').read_text()).groups())
u=pd.read_csv(R/'uci_har.csv').groupby(['precision','rate_hz']).test_macro_f1.mean()
p=Canvas('report/TinyStride_Technical_Report.pdf',pagesize=(612,792))
AUTHOR='Yilin Wang'
p.setTitle('TinyStride | Resource-efficient wrist activity recognition')
p.setAuthor(AUTHOR)
p.setSubject('Sampling rate, sensors and quantization for wrist activity recognition')
p.setCreator('TinyStride')
navy='#1b2947';blue='#3C5488';slate='#56637D'
def text(x,y,t,n=10,col=navy,b=False):
    p.setFillColor(HexColor(col));p.setFont('Helvetica-Bold' if b else 'Helvetica',n)
    p.drawString(x,792-y,t)
def para(y,t,n=11,w=520,x=46,limit=110):
    # Helvetica's built-in encoding has no minus sign, and its en dash has the right width.
    t=re.sub(r'(?<![\w.])-(?=\d)','–',t)
    a=Paragraph(t,ParagraphStyle('body',fontName='Helvetica',fontSize=n,leading=n*1.38,textColor=HexColor(slate)))
    h=a.wrap(w,700)[1]
    if h>limit:print('Overflow',y,h,limit,t[:32])
    a.drawOn(p,x,792-y-h)
def page(i,k,t):
    text(46,43,'TINYSTRIDE    /    WEARABLE COMPUTING',9,blue,True)
    text(436,43,'TECHNICAL REPORT     01',9,slate)
    p.setStrokeColor(HexColor('#C5CFE0'));p.line(46,736,566,736);p.line(46,49,566,49)
    text(46,82,k.upper(),10,blue,True);text(46,116,t,23,navy,True)
    text(46,761,'WISDM   /   UCI HAR                                      REPRODUCIBLE SOFTWARE STUDY',8,slate)
    text(530,761,f'{i}  /  7',9,blue,True)
def fig(i,y,h,x=46,w=520):
    im=ImageReader(str(next((R/'figures').glob(f'fig{i}_*.png')) if isinstance(i,int) else Path('docs/assets')/f'{i}.png'))
    p.drawImage(im,x,792-y-h,w,h,preserveAspectRatio=True,anchor='c',mask='auto')
def sub(y,t):text(46,y,t,13,blue,True)
def table(y,rows,widths):
    for j,row in enumerate(rows):
        x=46
        p.setFillColor(HexColor(navy if j==0 else '#EEF2F8' if j%2 else '#F7F9FC'))
        p.rect(x,792-y-22,520,22,stroke=0,fill=1)
        for v,w in zip(row,widths):
            text(x+8,y+15,str(v),9,'#FFFFFF' if j==0 else navy,j==0);x+=w
        y+=22
NAMES={'FUSION':'Both sensors','ACC':'Accelerometer','GYRO':'Gyroscope'}
def label(a):return f'{NAMES[a.sensor]}, {a.rate_hz} Hz, {a.precision}'
V=pd.read_csv(R/'validation/folds.csv')
P=pd.read_csv(R/'validation/participants.csv').set_index('design')
D=pd.read_csv(R/'validation/paired.csv').iloc[0]
T=pd.read_csv(R/'extensions/gyroscope_tradeoff.csv').set_index(['sensor','rate_hz'])
B=pd.read_csv(R/'extensions/robustness.csv').query('kind=="rotation" and axis=="mean" and level==30').change*-100
a5,a20=P.loc['FUSION 5 Hz INT8'],P.loc['Reference']
assert not V.design.eq('FUSION 5 Hz INT8').any()
abstract=f'Across 51 participants, we compared 36 classifiers of five wrist activities that differ in sensors, sampling rate and numerical format. In the original split, a validation rule selected both sensors at 5 Hz with INT8 weights, which uses {1-q.macs/ref.macs:.1%} fewer multiply–accumulates (MACs) than the 20 Hz FP32 reference. In five-fold cross-validation this design scored {a5.oof_f1:.2%} macro F1 and the reference {a20.oof_f1:.2%} (difference {100*D.delta:+.2f} points, 95% CI {100*D.ci_low:+.2f} to {100*D.ci_high:+.2f}). The rule did not select it in any fold. An accelerometer alone at 5 Hz scored {T.loc["ACC",5].f1:.2%}. A 30° rotation of the watch cost {B.min():.1f} to {B.max():.1f} points.'
Path('report/abstract.md').write_text('# TinyStride\n\n'+re.sub(r'(?<![\w.])-(?=\d)','−',abstract)+' Resource figures describe computation and storage. On-device power remains unmeasured.\n')
page(1,'01   /   Summary','TinyStride  |  Wrist activity recognition')
p.setFont('Helvetica-Bold',11);p.setFillColor(HexColor(navy));p.drawRightString(566,792-82,AUTHOR)
para(137,abstract,11,limit=119)
table(262,[['Original split','Val F1','Test F1','Accuracy','Bytes','MACs']]+[[label(a),f'{a.val_f1:.4f}',f'{a.test_f1:.4f}',f'{a.test_accuracy:.2%}',f'{a.size_bytes:,.0f}',f'{a.macs:,}'] for a in [ref,q]],[164,62,65,77,70,82])
fig(9,343,240)
para(595,'<b>Figure 1.</b> Both panels project the same three-objective frontier. The ring marks the selected design and dark outlines the nondominated ones. The three formats of a design share its MACs, so they overlap in <b>a</b>.',9.5,limit=50)
sub(659,'Decision rule')
para(672,f'Keep files up to 32 KiB, at most 100,000 MACs and validation macro F1 of at least {ref.val_f1-.02:.5f} (reference minus 0.02). Of {s.feasible.sum()} eligible designs, minimize MACs, then bytes, then maximize validation F1. The rate and file savings do not establish battery life.',10,limit=66)
p.showPage()
page(2,'02   /   Data and methods','Compare the same moments at every rate')
fig(1,132,156)
para(291,'<b>Figure 2. Study design.</b> The same participant split and window starts apply at every sampling rate. Traces are schematic.',9.5,limit=28)
sub(329,'Wrist signals and quality control')
c=pd.read_csv(R/'counts.csv').iloc[:3]
para(342,f'WISDM [1] provides watch acceleration and angular velocity for walking, jogging, stair use, sitting and standing. We retained 248 of 255 participant-activity pairs. Five lacked paired data and two failed the clock check. Duplicate timestamps were removed. Both streams were interpolated on their shared 20 Hz grid, splitting at gaps over 250 ms. The 35 / 8 / 8 participant split yielded {", ".join(f"{v:,}" for v in c.windows)} windows in training, validation and test respectively.',10.5,limit=104)
fig(3,450,178,46,255)
para(455,'<b>Figure 3. Spectral content.</b> Welch spectra of acceleration magnitude use ten-second segments, averaging within each training participant first. At 2 Hz sampling, frequencies above 1 Hz cannot be preserved. An eighth-order Chebyshev I filter with 0.05 dB ripple and a cutoff at 80% of the new Nyquist frequency precedes decimation.',10,244,321,173)
sub(652,'Timing and leakage controls')
para(665,'Five-second windows start every 2.5 seconds at every rate. Normalization uses only training windows. Forward-backward filtering uses future samples within the segment. A live system would need causal filtering and a new latency evaluation.',10.5,limit=72)
p.showPage()
page(3,'03   /   Model comparison','Where does sampling rate matter?')
fig(4,135,158)
para(299,'<b>Figure 4.</b> The baselines use 36 channel statistics at 20 Hz. Sizes compare serialized scikit-learn objects with LiteRT files. The forest counts nodes. The MLP reached its 200-iteration cap. Baseline timing includes features, while CNN timing measures invocation only.',9.5,limit=57)
sub(374,'A fixed network across input conditions')
para(386,'The CNN applies 16 width-5 filters, batch normalization, ReLU and 2:1 max pooling, then 32 width-3 filters with ReLU, global average pooling, 16 hidden units and softmax. Adam minimizes sparse cross-entropy at 0.001 with batches of 64. Training stops at 50 epochs or after seven without lower validation loss. The best weights are restored for each seed (42, 123, 2027).',10,limit=77)
fig(5,469,186)
f=s[(s.sensor=='FUSION')&(s.precision=='FP32')].set_index('rate_hz')
para(665,f'<b>Figure 5.</b> For both sensors, reducing 20 Hz to 5 Hz changed test macro F1 from {ref.test_f1:.3f} to {f.loc[5].test_f1:.3f}. At 2 Hz it reached {f.loc[2].test_f1:.3f}. Jogging F1 changed from {ref.f1_Jogging:.3f} to {f.loc[2].f1_Jogging:.3f} at 2 Hz. The fixed kernels span longer physical times at lower rates, so this comparison also changes temporal context.',10,limit=71)
p.showPage()
page(4,'04   /   Quantization and errors','What survives integer conversion?')
fig(7,133,218)
same=s[(s.sensor==q.sensor)&(s.rate_hz==q.rate_hz)&(s.precision=='FP32')].iloc[0]
para(360,f'<b>Figure 6.</b> Calibration used 300 class-balanced training windows per WISDM model. For {NAMES[q.sensor].lower()} at {q.rate_hz} Hz, INT8 reduced weight and bias bytes by {1-q.weight_bytes/same.weight_bytes:.1%} and file bytes by {1-q.size_bytes/same.size_bytes:.1%}. Metadata and quantization scales occupy part of the file. INT8 and FP32 agreed on {q.agreement_vs_fp32:.2%} of predictions. FP16 describes weight storage with floating-point input and output.',10,limit=80)
fig(8,450,188)
cm=sum(np.array(json.loads(v)) for v in m[(m.sensor==q.sensor)&(m.rate_hz==q.rate_hz)&(m.precision==q.precision)].test_confusion)
cm=cm/cm.sum(1,keepdims=True)
np.fill_diagonal(cm,0)
a,b=np.unravel_index(cm.argmax(),cm.shape)
classes=['walking','jogging','stairs','sitting','standing']
para(651,f'<b>Figure 7.</b> The largest directional error for the selected model was {classes[a]} classified as {classes[b]} ({cm[a,b]:.1%} of true {classes[a]} windows, pooled across seeds). Test macro F1 was {q.test_f1:.3f} with seed SD {q.test_f1_sd:.3f} and participant bootstrap interval [{q.ci_low:.3f}, {q.ci_high:.3f}]. The validation-to-test gap of {q.val_f1-q.test_f1:.3f} cautions against assuming the same accuracy for a new wearer.',10,limit=83)
p.showPage()
page(5,'05   /   Independent replication','Does the trend carry over to phones?')
fig(10,139,183,46,255)
para(145,'<b>Figure 8. UCI HAR [2].</b> A separately trained six-class model used total acceleration and body gyroscope signals. The official nine-person test group stayed intact. Four of the 21 training participants provided validation data. Each 128-sample window was filtered independently before decimation. Shaded bars span the three seeds.',10,239,327,165)
table(337,[['Phone rate','50 Hz','25 Hz','10 Hz','5 Hz','2 Hz']]+[[p0+' macro F1']+[f'{u[p0,r]:.4f}' for r in (50,25,10,5,2)] for p0 in ['FP32','INT8']],[125,80,80,80,80,75])
sub(430,'Interpretation')
para(442,f'At 5 Hz the phone INT8 model scored {u["INT8",5]:.3f}, compared with {u["INT8",50]:.3f} at 50 Hz. Both tasks lost performance at 2 Hz relative to 5 Hz. Device placement, activity labels and window duration differ. This tests a trend after retraining. It does not show that a wrist model works unchanged on a phone.',10.5,limit=75)
sub(530,'Uncertainty and hardware limits')
para(542,f'In the original split the paired 95% interval of selected minus reference test F1 was {lo:+.3f} to {hi:+.3f}, which includes zero. A higher point estimate alone cannot establish superiority or equivalence. We resampled eight test people 2,000 times, pooled their confusion counts per seed and averaged seed F1. These intervals condition on one split. The selected model used an estimated {int(q.peak_activation_bytes):,} bytes for its largest adjacent activation pair. Scratch space, firmware, sensing and filtering are excluded. Single-thread host timings under concurrent load cannot predict microcontroller energy.',10,limit=102)
sub(655,'Data and attribution')
para(666,'[1] G. Weiss (2019). WISDM Smartphone and Smartwatch Activity and Biometrics Dataset. UCI Machine Learning Repository. doi:10.24432/C5HK59.<br/>[2] J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto and X. Parra (2013). Human Activity Recognition Using Smartphones. UCI Machine Learning Repository. doi:10.24432/C54S4K.',9,limit=71)
p.showPage()
G=pd.read_csv(R/'validation/gap.csv').set_index('design').loc['FUSION 5 Hz INT8']
gaps=100*(V.fusion5_val-V.fusion5_f1)
page(6,'06   /   Five-fold validation','Does the result hold for new wearers?')
para(137,f'We repeated the wrist study with five-fold cross-validation grouped by participant. Each of the 51 participants was tested once. The 180 networks and 540 test evaluations are separate from the single split on pages 1 to 5.',10.5,limit=50)
fig('validation',192,372)
para(574,f'<b>Figure 9.</b> <b>a</b>, Validation and test macro F1 by fold. <b>b</b>, Scores of the 51 held-out participants, one dot each. <b>c</b>, Pooled macro F1 of INT8 models with 95% participant intervals. <b>d</b>, Pooled F1 by activity.',9.5,limit=32)
sub(626,'What changed')
para(638,f'The 5 Hz INT8 design scored {a5.oof_f1:.2%} and the 20 Hz FP32 reference {a20.oof_f1:.2%}. The paired difference was {100*D.delta:+.2f} points (95% interval {100*D.ci_low:+.2f} to {100*D.ci_high:+.2f}). Validation minus test ranged from {gaps.min():+.2f} to {gaps.max():+.2f} points across folds. The original gap of {100*G.original_gap:.2f} points mostly reflected who was in each group. The rule chose the accelerometer at 5 Hz in three folds, both sensors at 10 Hz in one and no design in the last. It never chose the dual-sensor 5 Hz design of the original split.',10,limit=86)
p.showPage()
Y=pd.read_csv(R/'extensions/gyroscope.csv').query('precision=="INT8"').set_index('rate_hz')
page(7,'07   /   Gyroscope and robustness','Which signals does the model need?')
fig('gyroscope',130,196)
para(330,f'<b>Figure 10.</b> Value of a gyroscope, INT8 models. At 10 Hz it added {100*Y.delta[10]:.2f} points (95% interval {100*Y.ci_low[10]:.2f} to {100*Y.ci_high[10]:.2f}), mainly on stairs. At 5 Hz the difference was {100*Y.delta[5]:+.2f} points ({100*Y.ci_low[5]:+.2f} to {100*Y.ci_high[5]:+.2f}).',9.5,limit=45)
fig('robustness',378,318)
para(700,'<b>Figure 11.</b> Simulated disturbances without retraining (<b>a</b>, <b>b</b>, <b>d</b>) and retrained window lengths (<b>c</b>). Bold changes in <b>d</b> have a 95% interval that excludes zero. Intervals are not adjusted for multiple comparisons.',9.5,limit=32)
p.save()
print(abstract)
