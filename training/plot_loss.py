import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('run',type=Path)
a=p.parse_args()
rows=list(csv.DictReader((a.run/'metrics.csv').open()))
train=[(int(r['step']),float(r['train_loss'])) for r in rows if r['train_loss']]
val=[(int(r['step']),float(r['val_loss'])) for r in rows if r['val_loss']]
fig,ax=plt.subplots(figsize=(9,5))
if train:
    x,y=map(np.array,zip(*train)); ax.plot(x,y,alpha=.25,label='Train por paso')
    n=min(25,len(y)); ax.plot(x[n-1:],np.convolve(y,np.ones(n)/n,mode='valid'),label=f'Train media móvil ({n})')
if val: ax.plot(*zip(*val),marker='o',label='Validación fija')
ax.set(xlabel='Paso de optimización',ylabel='MSE de ruido ponderado',title='Entrenamiento LoRA de sombras'); ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(a.run/'loss.png',dpi=160)
