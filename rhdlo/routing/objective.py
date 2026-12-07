"""Continuous material-direction and over-under guidance for learned MPPI."""
import numpy as np

from rhdlo.routing.task_geometry import self_crossing_geometry


def target_crossing_stations(target,spec):
    """Fix material correspondence from the declared target, never from a rollout."""
    target=np.asarray(target);n=len(target)
    intervals=[range(max(0,int(np.floor(lo*(n-1)))),min(n-1,int(np.ceil(hi*(n-1)))))
               for lo,hi in [spec['over_branch_arc_range'],spec['under_branch_arc_range']]]
    cross=lambda a,b:a[0]*b[1]-a[1]*b[0]
    matches=[]
    for i in intervals[0]:
        for j in intervals[1]:
            a,b=target[i],target[j];u,v=target[i+1]-a,target[j+1]-b
            den=cross(u,v)
            if abs(den)<1e-12:continue
            s,t=cross(b-a,v)/den,cross(b-a,u)/den
            if 0<=s<=1 and 0<=t<=1:matches.append((i,float(s),j,float(t)))
    if len(matches)!=1:raise ValueError('Dense crossing guidance requires one declared target crossing')
    return matches[0]


class GuidedObjective:
    """Extra planning terms with distance units; preserve the base success signal."""
    def __init__(self,base,*,tangent_scale_m=.02,crossing_weight=1.,height_weight=2.,
                 self_crossing=None,reversed_weight=0.,reversed_margin_m=.004,stack_gate=False,radius_m=.0055):
        self.base=base;self.tangent_scale=tangent_scale_m
        self.crossing_weight=crossing_weight;self.height_weight=height_weight;self.spec=self_crossing
        if min(tangent_scale_m,crossing_weight,height_weight)<0:raise ValueError('Guidance weights must be nonnegative')
        # Optional crossing terms; the defaults leave every component unchanged.
        if reversed_weight<0 or reversed_margin_m<0 or radius_m<=0:raise ValueError('Invalid reversed-crossing guidance')
        if (reversed_weight or stack_gate) and not self_crossing:raise ValueError('Crossing guidance requires a declared self-crossing')
        self.reversed_weight=float(reversed_weight);self.reversed_margin=float(reversed_margin_m)
        self.stack_gate=bool(stack_gate);self.radius=float(radius_m)
        self.stations=target_crossing_stations(self.target,self_crossing) if self_crossing else None

    def __getattr__(self,name):return getattr(self.base,name)

    def components(self,points):
        import torch
        target=torch.as_tensor(self.target,dtype=points.dtype,device=points.device)
        direction=points[:,1:]-points[:,:-1];desired=target[1:]-target[:-1]
        cosine=(direction*desired).sum(-1)/(direction.norm(dim=-1)*desired.norm(dim=-1)).clamp_min(1e-12)
        tangent=self.tangent_scale*(1-cosine.clamp(-1,1)).mean(-1)
        zero=torch.zeros_like(tangent)
        crossing=zero;separation=zero;height=zero
        if self.stations:
            i,s,j,t=self.stations
            over=(1-s)*points[:,i]+s*points[:,i+1]
            under=(1-t)*points[:,j]+t*points[:,j+1]
            cross_xy=((1-s)*target[i]+s*target[i+1])[:2]
            crossing=.5*((over[:,:2]-cross_xy).norm(dim=-1)+(under[:,:2]-cross_xy).norm(dim=-1))
            separation=.5*(over[:,:2]-under[:,:2]).norm(dim=-1)
            height=(self.spec['minimum_vertical_separation_m']-(over[:,2]-under[:,2])).clamp_min(0)
            if self.stack_gate:
                # Pull the over branch up only where the two strands are stacked.
                r=self.radius;gap_xy=(over[:,:2]-under[:,:2]).norm(dim=-1)
                height=height*((3*r-gap_xy)/(2*r)).clamp(0,1)
        stages=getattr(self.base,'stages',None)
        readiness=(.25+.75*stages.active/len(stages.landmarks)) if stages is not None and stages.landmarks else 1.
        extra=tangent+readiness*(self.crossing_weight*(crossing+separation)+self.height_weight*height)
        reversed_crossing=None
        if self.reversed_weight and self.spec:
            # Barrier on an observed-order reversal, beyond a margin covering model z
            # noise; not scaled by stage readiness, so reversed costs more than absent.
            import torch
            g=self_crossing_geometry(points.detach().cpu().numpy(),self.spec)
            reversed_crossing=torch.as_tensor(g['present']&(g['vertical_separation_m']<-self.reversed_margin),
                                              dtype=points.dtype,device=points.device)
            extra=extra+self.reversed_weight*.04*reversed_crossing
        out=dict(tangent_m=tangent,crossing_position_m=crossing,branch_separation_m=separation,
                 over_under_shortfall_m=height,extra_cost=extra/.04)
        if reversed_crossing is not None:out['reversed_crossing']=reversed_crossing
        return out

    def __call__(self,points,terminal=False):
        cost,valid=self.base(points,terminal=terminal)
        return cost+self.components(points)['extra_cost'],valid

    def report(self,points):
        import torch
        values=self.components(torch.as_tensor(np.asarray(points)[None],dtype=torch.float32))
        return {key:float(value[0]) for key,value in values.items()}
