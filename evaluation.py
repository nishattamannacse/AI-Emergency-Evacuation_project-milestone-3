"""Repeatable experiments; execution timings are machine dependent."""
import csv, random, time
from pathlib import Path
import numpy as np
from environment import BUILDINGS
from algorithms.search import search
from algorithms.learning import value_iteration,q_learning
from visualization import route_plot,summary_plot,learning_plot
FIELDS=['scenario','algorithm','movement','trials','success_rate','mean_steps','mean_cost','mean_hazard_exposure','planning_or_training_ms','mean_rollout_ms','expanded_states']
def metrics(b,path):
    return len(path)-1,sum(b.cost(s) for s in path[1:]),sum(b.cell(s)=='H' for s in path[1:])
def rollout(b,policy,seed,limit=200,slip=.2):
    rng=random.Random(seed); s=b.start; path=[s]
    for _ in range(limit):
        if b.cell(s)=='E': break
        s,_=b.sample(s,policy[s],rng,slip); path.append(s)
    return path

def run(out='results',episodes=6000,trials=200,seed=42):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); rows=[]; histories=[]; trial_rows=[]
    for b in BUILDINGS:
        paths={}
        for method in ('BFS','UCS','A*'):
            start=time.perf_counter(); path,expanded=search(b,method); elapsed=(time.perf_counter()-start)*1000
            steps,cost,haz=metrics(b,path) if path else (None,None,None)
            rows.append([b.name,method,'deterministic',1,float(bool(path)),steps,cost,haz,elapsed,None,expanded]); paths[method]=path
        route_plot(b,paths,out/f'{b.name}_routes.png')
        for method in ('Value Iteration','Q-Learning'):
            start=time.perf_counter()
            if method=='Value Iteration': policy,hist=value_iteration(b)
            else: policy,hist=q_learning(b,seed=seed,episodes=episodes); histories.append((b.name,hist))
            elapsed=(time.perf_counter()-start)*1000
            outcomes=[]; start=time.perf_counter()
            for j in range(trials):
                path=rollout(b,policy,seed+100000+j); success=b.cell(path[-1])=='E'
                result=(int(success),*metrics(b,path)); outcomes.append(result); trial_rows.append([b.name,method,j,*result])
            rollout_ms=(time.perf_counter()-start)*1000/trials
            mean=np.mean(outcomes,axis=0); rows.append([b.name,method,'stochastic',trials,*map(float,mean),elapsed,rollout_ms,None])
            if b.name=='hazards': route_plot(b,{method+' (one trial)':rollout(b,policy,seed+100000)},out/f'{method.lower().replace(" ","_")}_example.png')
            if method=='Value Iteration':
                with (out/f'{b.name}_vi_residual.csv').open('w',newline='') as f:
                    w=csv.writer(f); w.writerow(['iteration','residual']); w.writerows(enumerate(hist,1))
        print(f'Completed {b.name}',flush=True)
    with (out/'comparison.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(FIELDS); w.writerows(rows)
    with (out/'stochastic_trials.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['scenario','algorithm','trial','success','steps','cost','hazard_exposure']); w.writerows(trial_rows)
    with (out/'q_learning_history.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['scenario','episode','return','success']); w.writerows([[name,i,*x] for name,h in histories for i,x in enumerate(h,1)])
    summary_plot(rows,out/'comparison.png'); learning_plot(histories,out/'learning.png')
    return rows
