"""Synthetic building model; coordinates are (row, column)."""
from dataclasses import dataclass
ACTIONS = ((-1,0),(0,1),(1,0),(0,-1))
@dataclass(frozen=True)
class Building:
    name: str
    grid: tuple[str, ...]
    @property
    def states(self):
        return [(r,c) for r,row in enumerate(self.grid) for c,x in enumerate(row) if x!='#']
    @property
    def start(self):
        return next(s for s in self.states if self.cell(s)=='S')
    @property
    def exits(self):
        return [s for s in self.states if self.cell(s)=='E']
    def cell(self,s): return self.grid[s[0]][s[1]]
    def move(self,s,a):
        if self.cell(s)=='E': return s
        dr,dc=ACTIONS[a]; r,c=s[0]+dr,s[1]+dc
        return (r,c) if 0<=r<len(self.grid) and 0<=c<len(self.grid[0]) and self.grid[r][c]!='#' else s
    def cost(self,s): return 1 + 5*(self.cell(s)=='H')
    def transitions(self,s,a,slip=.2):
        if self.cell(s)=='E': return [(1.,s,0.)]
        return [(p,t,-self.cost(t)) for p,b in [(1-slip,a),(slip/2,(a-1)%4),(slip/2,(a+1)%4)] if p>0 for t in [self.move(s,b)]]
    def sample(self,s,a,rng,slip=.2):
        u=rng.random(); b=a if u<1-slip else (a-1)%4 if u<1-slip/2 else (a+1)%4
        t=self.move(s,b); return t,-self.cost(t) if self.cell(s)!='E' else 0
BUILDINGS = (
 Building('normal',('.......E','........','..##....','........','...##...','........','S.......')),
 Building('blocked',('...#...E','...#....','...#....','........','...#....','...#....','S..#....')),
 Building('hazards',('HHHHHHHE','H......H','H.####.H','H......H','H.####.H','H......H','SHHHHHHH')),
 Building('multiple_exits',('E..#...E','H..#....','H..#....','H.......','H..#....','H..#....','S..#....')),
)
