import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

def route_plot(b,paths,file):
    fig,axs=plt.subplots(1,len(paths),figsize=(4.4*len(paths),4.7),squeeze=False)
    codes={'.':0,'#':1,'H':2,'S':3,'E':4}; colors=['#f2f5f8','#34465b','#f4a261','#4b96df','#46b88a']
    for ax,(name,path) in zip(axs[0],paths.items()):
        ax.imshow([[codes[x] for x in row] for row in b.grid],cmap=ListedColormap(colors),vmin=0,vmax=4)
        if path: ax.plot([s[1] for s in path],[s[0] for s in path],'-o',color='#552c83',lw=2,ms=3)
        ax.set_title(f'{name}\n{len(path)-1 if path else "No"} moves'); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(b.name.replace('_',' ').title()+' — evacuation routes',fontsize=15,fontweight='bold')
    fig.legend([Patch(color=c) for c in colors],['Open','Wall','Hazard','Start','Exit'],loc='lower center',ncol=5,fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.93)); fig.savefig(file,dpi=140); plt.close(fig)
def summary_plot(rows,file):
    fig,axs=plt.subplots(1,2,figsize=(12,4.8)); names=list(dict.fromkeys(r[0] for r in rows)); x=np.arange(len(names))
    for ax,methods,title in zip(axs,[['BFS','UCS','A*'],['Value Iteration','Q-Learning']],['Deterministic search','Stochastic policies']):
        width=.75/len(methods)
        for j,m in enumerate(methods):
            vals=[next(r[6] for r in rows if r[0]==n and r[1]==m) for n in names]; ax.bar(x+(j-(len(methods)-1)/2)*width,vals,width,label=m)
        ax.set_xticks(x,[n.replace('_','\n') for n in names]); ax.set_ylabel('Mean cost (lower is better)'); ax.set_title(title); ax.legend(); ax.grid(axis='y',alpha=.2)
    fig.tight_layout(); fig.savefig(file,dpi=150); plt.close(fig)
def learning_plot(histories,file):
    fig,ax=plt.subplots(figsize=(9,4.5)); window=min(200,min(len(h) for _,h in histories))
    for name,h in histories:
        arr=np.array(h); n=len(arr)//window; ax.plot(np.arange(1,n+1)*window,arr[:n*window,0].reshape(n,window).mean(axis=1),label=name)
    ax.set(xlabel='Training episode',ylabel=f'Mean return ({window} episodes)',title='Q-learning training progress (random starts)'); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(file,dpi=150); plt.close(fig)
