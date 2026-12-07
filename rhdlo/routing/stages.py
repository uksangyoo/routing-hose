"""Staged routing: track peg-by-peg progress from released observations, add
frontier/retention planning costs, and cap waypoint travel when finishing near the goal.
"""
import numpy as np


def refinement_cap(state, evaluator, *, maximum_m=.09, fine_m=.006, medium_m=.015,
                   free_first=False, self_crossing=None):
    """Keep crossing travel available; shorten already-correct near-goal motions."""
    if not 0<fine_m<=medium_m<=maximum_m<=.09:
        raise ValueError('Invalid finishing waypoint limits')
    g=evaluator.contract.geometry(state)
    wrong=(g['closest_signed'][0]<0).any() or (g['crossing_signed'][0]<0).any()
    near=g['mean'][0]<.08 and g['tip'][0]<.08
    if wrong or not g['crossings'][0].all() or (near and (g['winding'][0]!=0).any()):
        return maximum_m
    if self_crossing:
        from rhdlo.routing.task_geometry import self_crossing_geometry
        if not self_crossing_geometry(state,self_crossing)['valid'][0]:return maximum_m
    mean,largest,tip=(float(g[k][0]) for k in ['mean','maximum','tip'])
    if free_first:tip=max(tip,float(np.linalg.norm(state[0]-evaluator.target[0])))
    if mean<.025 and largest<.035 and tip<.030:return fine_m
    if mean<.060 and largest<.080 and tip<.080:return medium_m
    return maximum_m


class RouteStages:
    """Advance from released observations, retaining previously routed peg gates."""
    def __init__(self,contract,*,point_tol_m=.028,patch_tol_m=.035,retain_tol_m=.045):
        self.contract=contract;self.target=contract.target
        self.point_tol=point_tol_m;self.patch_tol=patch_tol_m;self.retain_tol=retain_tol_m
        self.landmarks=contract.landmarks;self.active=0
        n=len(self.target);arcs=np.arange(n)/(n-1)
        self.weights=[]
        for lm in self.landmarks:
            w=np.exp(-.5*((arcs-lm['arc'])/.055)**2)
            w[(abs(arcs-lm['arc'])>.11)|(np.arange(n)>lm['segment']+1)]=0
            self.weights.append(w/w.sum())

    def geometry(self,batch):
        batch=np.asarray(batch,float)
        if batch.ndim==2:batch=batch[None]
        g=self.contract.geometry(batch)
        error=np.linalg.norm(batch-self.target,axis=-1)
        point=[];patch=[];height=[]
        for lm,w in zip(self.landmarks,self.weights):
            j=lm['segment'];t=lm['arc']*(len(self.target)-1)-j
            p=(1-t)*batch[:,j]+t*batch[:,j+1]
            point.append(np.linalg.norm(p-lm['point'],axis=-1))
            patch.append(error@w);height.append(np.maximum(p[:,2]-lm['top_z'],0))
        stack=lambda rows:np.stack(rows,axis=1) if rows else np.zeros((len(batch),0))
        return dict(point=stack(point),patch=stack(patch),height=stack(height),
                    gap=g['side_gap'],sides=g['sides'],finite=g['finite'])

    def valid(self,batch,*,retain=False):
        g=self.geometry(batch)
        return ((g['point']<=(self.retain_tol if retain else self.point_tol))
                &(g['patch']<=self.patch_tol+(.02 if retain else 0))
                &g['sides']&(g['height']<=(.003 if retain else 1e-8))&g['finite'][:,None])

    def observe(self,state):
        if not np.isfinite(state).all():raise ValueError('Stage observation must be finite')
        before=self.active
        lost=np.flatnonzero(~self.valid(state,retain=True)[0,:self.active])
        if len(lost):self.active=int(lost[0])
        passed=self.valid(state)[0]
        while self.active<len(passed) and passed[self.active]:self.active+=1
        return dict(active=self.active,count=len(self.landmarks),previous=before,
            active_peg=self.landmarks[self.active]['peg_id'] if self.active<len(self.landmarks) else None,
            completed_pegs=[p['peg_id'] for p in self.landmarks[:self.active]],gates_met=passed.tolist())

    def costs(self,batch):
        g=self.geometry(batch);frontier=np.zeros(len(g['point']));retention=frontier.copy()
        if self.active<len(self.landmarks):
            i=self.active
            frontier=.55*g['point'][:,i]+.45*g['patch'][:,i]+2*g['gap'][:,i]+g['height'][:,i]
        if self.active:
            retention=(np.maximum(g['point'][:,:self.active]-self.point_tol,0)
                +np.maximum(g['patch'][:,:self.active]-self.patch_tol,0)
                +2*g['gap'][:,:self.active]+g['height'][:,:self.active]).max(axis=1)
        return frontier,retention

    def grasp_probabilities(self,indices,*,anchor=False):
        if self.active==len(self.landmarks):return np.full(len(indices),1/len(indices))
        arc=self.landmarks[self.active]['arc']
        if anchor:arc=self.landmarks[self.active-1]['arc'] if self.active else max(.12,arc-.18)
        distance=np.asarray(indices)/(len(self.target)-1)-arc
        weights=np.exp(-.5*(distance/.16)**2)
        return .2/len(indices)+.8*weights/weights.sum()


class StageObjective:
    """Planning cost only; the reported full target contract remains unchanged."""
    def __init__(self,base,stages,*,frontier_weight=1.5,retention_weight=4.,global_weight=1.):
        self.base=base;self.stages=stages
        self.frontier_weight=frontier_weight;self.retention_weight=retention_weight
        if not 0<global_weight<=1:raise ValueError('Global objective weight must lie in (0,1]')
        self.global_weight=global_weight

    def __getattr__(self,name):return getattr(self.base,name)

    def __call__(self,points,terminal=False):
        import torch
        cost,valid=self.base(points,terminal=terminal)
        if self.stages.active<len(self.stages.landmarks):cost=cost*self.global_weight
        frontier,retain=self.stages.costs(points.detach().cpu().numpy())
        extra=(self.frontier_weight*frontier+self.retention_weight*retain)/.04
        return cost+torch.as_tensor(extra,dtype=cost.dtype,device=cost.device),valid
