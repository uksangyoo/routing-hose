"""Observed unthread/recross guidance for the free-ended G3 task."""
import numpy as np

from rhdlo.routing.objective import target_crossing_stations
from rhdlo.routing.task_geometry import self_crossing_geometry


class CrossingRepair:
    def __init__(self,contract,spec,*,clearance_m=.06,cross_when_absent=False,repair_self_contact_hard_m=None):
        self.contract=contract;self.target=contract.target;self.spec=spec
        self.stations=target_crossing_stations(self.target,spec)
        self.clearance=clearance_m;self.mode='route'
        n=len(self.target)
        # The free tail on the over branch moves: node 1 when the earlier branch
        # must pass over, node n-2 when the later branch must pass over.
        self.late_over=spec['over_branch_arc_range'][0]>spec['under_branch_arc_range'][0]
        self.primary=n-2 if self.late_over else 1
        self.tail=[n-2,n-1] if self.late_over else [0,1]
        self.anchor=int(np.clip(self.stations[2]+(-2 if self.late_over and self.stations[2]>n//2 else 2),1,n-2))
        self.cross_when_absent=bool(cross_when_absent)
        self.repair_self_contact_hard_m=repair_self_contact_hard_m
        self.clear_target=None;self.origin=None;self.normal=None

    def _enter_clear(self,state):
        _,_,j,t=self.stations
        self.origin=(1-t)*state[j,:2]+t*state[j+1,:2]
        tangent=state[j+1,:2]-state[j,:2]
        normal=np.array([-tangent[1],tangent[0]])
        normal/=max(np.linalg.norm(normal),1e-12)
        n=len(state)
        # Loop material lies between the two branches, on the inner side of the over branch.
        loop=(max(0,int(np.floor(self.spec['over_branch_arc_range'][0]*(n-1)))-2) if self.late_over
              else min(n-1,int(np.ceil(self.spec['over_branch_arc_range'][1]*(n-1)))+2))
        if np.dot(state[loop,:2]-self.origin,normal)<0:normal=-normal
        self.normal=normal
        self.clear_target=state[self.primary].copy()
        self.clear_target[:2]=self.origin+self.clearance*normal
        self.mode='clear'

    def observe(self,state,*,loop_ready):
        state=np.asarray(state)
        if not np.isfinite(state).all():raise ValueError('Crossing repair needs finite observations')
        previous=self.mode;crossing=self_crossing_geometry(state,self.spec)
        g=self.contract.geometry(state)
        topology=bool(g['sides'][0].all() and g['crossings'][0].all() and (g['winding'][0]==0).all())
        pending=self.clear_target is not None
        cleared=pending and not crossing['present'][0] and bool(((state[self.tail,:2]-self.origin)@self.normal>.012).all())
        if crossing['valid'][0]:
            self.mode='route';self.clear_target=None;self.origin=None;self.normal=None
        elif not (loop_ready or (pending and topology)):self.mode='route'
        elif self.mode=='route':
            if cleared:self.mode='cross'
            elif crossing['present'][0]:self._enter_clear(state)
            elif self.cross_when_absent and loop_ready:self.mode='cross'
        elif self.mode=='clear' and cleared:self.mode='cross'
        elif self.mode=='cross' and crossing['present'][0]:self._enter_clear(state)
        return dict(mode=self.mode,previous=previous,primary_node=self.primary,anchor_node=self.anchor,
            crossing_present=bool(crossing['present'][0]),
            vertical_separation_m=float(crossing['vertical_separation_m'][0]),
            loop_topology_pass=topology,
            clear_target=self.clear_target.tolist() if self.clear_target is not None else None,
            clear_origin=self.origin.tolist() if self.origin is not None else None,
            clear_normal=self.normal.tolist() if self.normal is not None else None)

    def proposals(self,state,count,horizon,rng):
        """Three real legs; hold the under strand while moving the free tail."""
        if self.mode not in ('clear','cross'):raise ValueError('No active crossing repair')
        nodes=np.broadcast_to([self.primary,self.anchor],(count,horizon,2)).copy()
        d=np.zeros((count,horizon,2,3,3))
        goal=self.clear_target if self.mode=='clear' else self.target[self.primary]
        net=np.broadcast_to(goal-state[self.primary],(count,3)).copy()
        net*=rng.uniform(.7,1.15,(count,1))
        net[:,:2]+=rng.normal(0,.004,(count,2))
        if self.mode=='clear':d[:,0,0]=net[:,None]/3
        else:
            lift=rng.uniform(.04,.065,count)
            d[:,0,0,0,2]=lift
            d[:,0,0,1,:2]=.6*net[:,:2]
            d[:,0,0,2,:2]=.4*net[:,:2]
            d[:,0,0,2,2]=net[:,2]-lift
        # A released observation, not a predicted candidate, changes the stage.
        # Later actions explicitly include waiting for the first transport.
        return nodes,d


