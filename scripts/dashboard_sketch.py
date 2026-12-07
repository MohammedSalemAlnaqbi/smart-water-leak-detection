"""Draw a labelled interface schematic from actual model results, not a browser screenshot."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1]
m=json.loads((ROOT/'outputs/metrics.json').read_text())['test']['xgboost']
fig,ax=plt.subplots(figsize=(12,7.5));ax.set_xlim(0,1200);ax.set_ylim(0,750);ax.axis('off');fig.patch.set_facecolor('#f3f6f6')
def box(x,y,w,h,title,body='',fill='white',ink='#193238'):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor='#b8cbcd',linewidth=1))
    ax.text(x+16,y+h-26,title,fontsize=12,fontweight='bold',va='top',color=ink)
    if body:ax.text(x+16,y+h-60,body,fontsize=10,va='top',color=ink,linespacing=1.7)
ax.text(20,725,'Waterline  /  implemented dashboard schematic',fontsize=19,fontweight='bold',color='#193238')
ax.text(20,690,'Synthetic pipeline data. Test metrics are fixed. Filters change the explorer only.',fontsize=11,color='#536b71')
for i,(label,val) in enumerate([('Test recall',f'{m["recall"]:.2%}'),('Test precision',f'{m["precision"]:.2%}'),('Test F1',f'{m["f1"]:.3f}'),('False-positive rate',f'{m["false_positive_rate"]:.3%}')]):
    box(20+i*295,565,280,95,label,val,'#143b40','white')
box(20,475,1165,70,'Explore readings','Zone    /    dataset split    /    prediction status    /    threshold    /    export CSV')
box(20,285,570,170,'Pressure and flow','Scatter plot of readings\nOrange: possible leak; teal: no leak flagged')
box(610,285,575,170,'What drives the model?','Validation feature permutation importance\nFlow rate and pressure dominate this fitted model')
box(20,160,1165,105,'Inspection queue','Record   |   location   |   pressure   |   flow   |   model score   |   prediction   |   synthetic label\nPaginated records with CSV export')
box(20,20,570,120,'Try one sensor reading','Six numeric inputs\nModel score, trained threshold and range warnings')
box(610,20,575,120,'Evidence before deployment','Majority / decision tree / XGBoost comparison\nTest errors and synthetic-data limitations')
fig.tight_layout();fig.savefig(ROOT/'outputs/figures/dashboard_sketch.png',dpi=160);plt.close(fig)
