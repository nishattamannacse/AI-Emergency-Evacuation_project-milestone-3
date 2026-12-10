import argparse
from evaluation import run

def main():
    p=argparse.ArgumentParser(description='Educational emergency evacuation AI prototype')
    p.add_argument('--out',default='results'); p.add_argument('--episodes',type=int,default=6000); p.add_argument('--trials',type=int,default=200); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();
    if a.episodes<1 or a.trials<1: p.error('episodes and trials must be positive')
    rows=run(a.out,a.episodes,a.trials,a.seed)
    print('\nScenario         Algorithm         Success    Mean cost  Hazards')
    for r in rows: print(f'{r[0]:16} {r[1]:17} {r[4]:8.1%} {r[6]:11.2f} {r[7]:8.2f}')
if __name__=='__main__': main()
