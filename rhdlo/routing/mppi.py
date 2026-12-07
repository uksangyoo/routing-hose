"""Vectorized candidate constraints and goal proposals for learned routing."""
import numpy as np

from rhdlo.data import DELTA_SCALE


def bounded_proposal_project(actions,cable,project,cap_m):
    """Limit proposals and reject any geometric projection that exceeds the cap."""
    raw=np.array(actions,np.float32,copy=True)
    motion=raw[...,2:].reshape(*raw.shape[:-1],2,3,3)
    magnitude=np.linalg.norm(motion,axis=-1).max(axis=(-1,-2))*DELTA_SCALE
    raw[...,2:]*=np.minimum(1.,cap_m/np.maximum(magnitude,1e-12))[...,None]
    result,valid=project(raw,cable)
    peak=np.linalg.norm(result[...,2:].reshape(*result.shape[:-1],2,3,3),axis=-1).max(axis=(-1,-2))*DELTA_SCALE
    return result,valid&(peak<=cap_m+1e-6)


class SuccessObjective:
    """Planning-only soft constraints; the reported cost and success are unaffected.

    Capsule orientations are not predicted. Endpoint estimates from centerline
    tangents are only a planning surrogate; success still checks actual poses.
    """
    def __init__(self,evaluator,weight=.5,endpoint_weight=.25,free_first=False,margin_m=0.):
        self.base=evaluator;self.weight=weight;self.endpoint_weight=endpoint_weight
        self.free_first=free_first
        if not 0<=margin_m<min(evaluator.contract.mean_tol,evaluator.contract.max_tol,evaluator.contract.tip_tol):
            raise ValueError('Planning margin must leave positive goal tolerances')
        self.margin_m=margin_m

    def __getattr__(self,name):return getattr(self.base,name)

    def __call__(self,points,terminal=False):
        import torch
        cost,valid=self.base(points,terminal=terminal)
        target=torch.as_tensor(self.target,dtype=points.dtype,device=points.device)
        errors=(points-target).norm(dim=-1)
        contract=self.contract
        excess=lambda value,tolerance:(value/tolerance-1).clamp_min(0)
        mean_tol=contract.mean_tol-self.margin_m
        max_tol=contract.max_tol-self.margin_m
        tip_tol=contract.tip_tol-self.margin_m
        penalty=excess(errors.mean(-1),mean_tol)+excess(errors.amax(-1),max_tol)
        tips=errors[:,[0,-1]] if self.free_first else errors[:,-1:]
        penalty+=excess(tips.amax(-1),tip_tol)
        if hasattr(self.base,'end_targets'):
            delta=points[:,2:]-points[:,:-2]
            tangent=torch.cat([points[:,1:2]-points[:,:1],delta,points[:,-1:]-points[:,-2:-1]],dim=1)
            tangent=tangent/tangent.norm(dim=-1,keepdim=True).clamp_min(1e-12)
            ends=torch.stack([points-.5*self.physical_spacing*tangent,
                              points+.5*self.physical_spacing*tangent],dim=2)
            end_target=torch.as_tensor(np.stack([self.end_targets[:-1],self.end_targets[1:]],axis=1),
                                       dtype=points.dtype,device=points.device)
            end_errors=(ends-end_target).norm(dim=-1)
            endpoint_penalty=excess(end_errors.amax(dim=(1,2)),max_tol)
            tip_errors=torch.stack([end_errors[:,0,0],end_errors[:,-1,1]],dim=-1)
            if not self.free_first:tip_errors=tip_errors[:,-1:]
            endpoint_penalty+=excess(tip_errors.amax(-1),tip_tol)
            cost=cost+self.endpoint_weight*endpoint_penalty
        return cost+self.weight*penalty,valid


def project_pairs(cable,nodes,d,*,tautness=.98):
    if not 0<tautness<=1:raise ValueError('Tautness must lie in (0,1]')
    cable=np.asarray(cable,np.float64)
    arcs=np.r_[0.,np.linalg.norm(np.diff(cable,axis=0),axis=-1).cumsum()]
    available=np.abs(arcs[nodes[:,0]]-arcs[nodes[:,1]])*tautness
    separation=cable[nodes[:,0]]-cable[nodes[:,1]]
    distance=np.linalg.norm(separation,axis=-1)
    limit=np.maximum(available,distance)
    cumulative=np.asarray(d,np.float64).cumsum(axis=2)
    p0,p1=cumulative[:,0],cumulative[:,1]
    needs=np.linalg.norm(separation[:,None]+p0-p1,axis=-1)>limit[:,None]
    magnitude_in=np.maximum(np.linalg.norm(p0,axis=-1),np.linalg.norm(p1,axis=-1))
    common=.5*(p0+p1);half=.5*(p0-p1)
    direction=separation/np.maximum(distance[:,None],1e-30)
    dot=(half*direction[:,None]).sum(-1)
    half-=2*np.maximum(dot,0)[...,None]*direction[:,None]
    delta=2*half;a=(delta*delta).sum(-1);b=2*(separation[:,None]*delta).sum(-1)
    c=(separation*separation).sum(-1)-limit**2
    discriminant=np.sqrt(np.maximum(0,b*b-4*a*c[:,None]))
    root=np.where((b>0)&(b+discriminant>0),
        -2*c[:,None]/np.maximum(b+discriminant,1e-30),
        (-b+discriminant)/np.maximum(2*a,1e-30))
    root=np.where(a<=1e-30,1.,root)
    scale=np.clip(np.floor(root*2**24),0,2**24-1)/2**24
    q0=common+scale[...,None]*half;q1=common-scale[...,None]*half
    magnitude_out=np.maximum(np.linalg.norm(q0,axis=-1),np.linalg.norm(q1,axis=-1))
    gain=np.where((magnitude_out>magnitude_in)&(magnitude_in>0),
                  magnitude_in/np.maximum(magnitude_out,1e-30),1.)
    q0*=gain[...,None];q1*=gain[...,None]
    cumulative[:,0]=np.where(needs[...,None],q0,p0).astype(np.float32)
    cumulative[:,1]=np.where(needs[...,None],q1,p1).astype(np.float32)
    cumulative[available<=1e-9]=0.
    return np.diff(np.concatenate([np.zeros((*cumulative.shape[:2],1,3)),cumulative],axis=2),axis=2).astype(np.float32)


def hose_sweep_clear(cable,nodes,d,radius,*,clearance=None,exclude=4,samples=8,chunk=256):
    """True where no gripper path passes through another strand of the hose.

    A grasped capsule is driven kinematically, so a planar path through a
    non-adjacent strand tunnels into it instead of pushing it aside. A path point
    is blocked when it is within ``clearance`` (default one hose diameter) of a
    strand segment more than ``exclude`` capsules from the grasp, unless it is
    lifted above that strand by the same clearance (lift-cross-lower). Strands
    already touching the grasp at the start of the motion are not counted.
    """
    cable=np.asarray(cable,np.float32);n=len(cable)
    clearance=np.float32(2*radius if clearance is None else clearance)
    a=cable[:-1];v=cable[1:]-a;length=np.maximum((v*v).sum(-1),1e-12)
    segment=np.arange(n-1)
    f=np.linspace(0,1,samples,dtype=np.float32)
    ok=np.ones(len(d),bool)
    for lo in range(0,len(d),chunk):
        dd=np.asarray(d[lo:lo+chunk],np.float32);nn=nodes[lo:lo+chunk]
        previous=np.concatenate([np.zeros((*dd.shape[:2],1,3),np.float32),dd.cumsum(axis=2)[:,:,:-1]],axis=2)
        start=cable[nn]
        trace=(start[:,:,None,None]+previous[:,:,:,None]+f[None,None,None,:,None]*dd[:,:,:,None]).reshape(len(dd),2,-1,3)
        for hand in range(2):
            pts=trace[:,hand]
            rel=pts[:,:,None,:]-a[None,None]
            u=np.clip((rel*v[None,None]).sum(-1)/length,0,1)
            closest=a[None,None]+u[...,None]*v[None,None]
            planar=np.linalg.norm(pts[:,:,None,:2]-closest[...,:2],axis=-1)
            below=pts[:,:,None,2]<closest[...,2]+clearance
            far=(segment[None]<nn[:,hand,None]-exclude)|(segment[None]>nn[:,hand,None]+exclude-1)
            far&=planar[:,0]>=clearance
            ok[lo:lo+chunk]&=~((planar<clearance)&below&far[:,None,:]).any(axis=(1,2))
    return ok


def grasp_bounds(count,fixed_first,grasp_ends=False):
    """Lowest and highest graspable station. Ends are graspable only when declared;
    a clamped first capsule is never graspable."""
    return (1 if fixed_first or not grasp_ends else 0),(count-1 if grasp_ends else count-2)


def feasible_batch(actions,cable,pegs,radius,floor,fixed_first,*,pair_tautness=.98,fixture_tautness=1.,
                   hose_keepout=None,grasp_ends=False):
    if not 0<fixture_tautness<=1:raise ValueError('Fixture tautness must lie in (0,1]')
    shape=np.shape(actions);a=np.asarray(actions,np.float32).reshape(-1,20).copy()
    cable=np.asarray(cable);lo,hi=grasp_bounds(len(cable),fixed_first,grasp_ends)
    nodes=np.clip(np.rint(a[:,:2]*(len(cable)-1)).astype(int),lo,hi)
    valid=np.abs(nodes[:,0]-nodes[:,1])>=4
    d=a[:,2:].reshape(-1,2,3,3)*DELTA_SCALE
    z=cable[nodes,2].copy()
    for j in range(3):
        d[:,:,j,2]=np.clip(z+d[:,:,j,2],floor,1.)-z
        z+=d[:,:,j,2]
    d=project_pairs(cable,nodes,d,tautness=pair_tautness)
    if fixed_first:
        arcs=np.r_[0.,np.linalg.norm(np.diff(cable,axis=0),axis=-1).cumsum()]
        limit=(arcs[nodes] if fixture_tautness==1. else
               np.maximum(arcs[nodes]*fixture_tautness,np.linalg.norm(cable[nodes]-cable[0],axis=-1)))
        for _ in range(12):
            cumulative=d.cumsum(axis=2)
            offset=cable[nodes][:,:,None]+cumulative-cable[0]
            distance=np.linalg.norm(offset,axis=-1)
            cumulative=(cable[0]+offset*np.minimum(1.,limit[:,:,None]/np.maximum(distance,1e-12))[...,None]-cable[nodes][:,:,None]).astype(cumulative.dtype)
            d=np.diff(np.concatenate([np.zeros((*cumulative.shape[:2],1,3)),cumulative],axis=2),axis=2)
            d=project_pairs(cable,nodes,d,tautness=pair_tautness).astype(np.float64)
        cumulative=d.cumsum(axis=2)
        valid&=(np.linalg.norm(cable[nodes][:,:,None]+cumulative-cable[0],axis=-1)<=limit[:,:,None]+1e-6).all(axis=(1,2))
    heights=cable[nodes,2][:,:,None]+d[:,:,:,2].cumsum(axis=2)
    valid&=(heights.min(axis=(1,2))>=floor-1e-6)&(heights.max(axis=(1,2))<=1.+1e-6)
    valid&=np.linalg.norm(d,axis=-1).max(axis=(1,2))<=.09+1e-6
    previous=np.concatenate([np.zeros((len(a),2,1,3)),d.cumsum(axis=2)[:,:,:-1]],axis=2)
    trace=cable[nodes][:,:,None,None]+previous[:,:,:,None]+np.linspace(0,1,16)[None,None,None,:,None]*d[:,:,:,None]
    for x,y,r,h in pegs:
        bad=(np.linalg.norm(trace[...,:2]-[x,y],axis=-1)<r+radius-.0005)&(trace[...,2]<.75+h+radius)
        valid&=~bad.any(axis=(1,2,3))
    if hose_keepout:
        rows=np.flatnonzero(valid)
        if len(rows):
            valid[rows]=hose_sweep_clear(cable,nodes[rows],d[rows],radius,clearance=hose_keepout.get('clearance_m'),
                                         exclude=hose_keepout.get('exclude_capsules',4))
    a[:,:2]=nodes/(len(cable)-1);a[:,2:]=d.reshape(-1,18)/DELTA_SCALE
    return a.reshape(shape),valid.reshape(shape[:-1])


def shape_proposals(rng,cable,evaluator,count,horizon,project,*,adaptive_corrections=False,structured_transports=False,
                    grasp_ends=False,fixed_first=True):
    """Shared mixtures: direct shape transport, peg wraps, and random exploration.

    Grasp points are discrete. Both hands can move toward their own material
    targets; neither observes an unexecuted simulator outcome.
    """
    n=len(cable);target=evaluator.target
    lo,hi=grasp_bounds(n,fixed_first,grasp_ends)
    errors=np.linalg.norm(cable-target,axis=-1);weights=errors[lo:hi+1]+.01;weights/=weights.sum()
    output=[];attempts=0
    hint=evaluator.guidance(cable)
    while sum(len(a) for a in output)<count and attempts<32*count:
        batch=min(max(count,64),32*count-attempts);attempts+=batch
        if getattr(evaluator,'stages',None) is not None:
            indices=np.arange(lo,hi+1)
            nodes=np.stack([rng.choice(indices,size=(batch,horizon),
                p=evaluator.stages.grasp_probabilities(indices,anchor=anchor)) for anchor in [False,True]],axis=-1)
        else:nodes=rng.choice(np.arange(lo,hi+1),size=(batch,horizon,2),p=weights)
        raw=np.zeros((batch,horizon,20),np.float32);raw[...,:2]=nodes/(n-1)
        move=target[nodes]-cable[nodes]
        step=move/3
        step*=np.minimum(1.,.075/np.maximum(np.linalg.norm(step,axis=-1),1e-12))[...,None]
        step*=rng.uniform(.4,1.2,(batch,horizon,2,1))
        d=np.repeat(step[...,None,:],3,axis=-2)
        # Mostly coordinated goal-directed moves, including small corrections.
        d+=rng.normal(0,.012,d.shape)*rng.uniform(.1,1.,(batch,1,1,1,1))
        anchor=rng.random((batch,horizon))<.4;d[:,:,1][anchor]=0.
        kind=rng.random(batch)
        random=kind<.2
        d[random]=rng.normal(0,.025,d[random].shape)
        if hint and hint.get('kind')=='wrap':
            rows=np.flatnonzero((kind>=.2)&(kind<.5))
            node=int(np.clip(round(hint['cable_arc']*(n-1)),1,n-2))
            raw[rows,:,0]=node/(n-1)
            center=np.asarray(hint['peg_xy']);v=cable[node,:2]-center
            theta=np.arctan2(v[1],v[0]);end=np.asarray(hint['target_xy'])-center
            sweep=(np.arctan2(end[1],end[0])-theta+np.pi)%(2*np.pi)-np.pi
            sweeps=np.full((len(rows),horizon),sweep)
            longer=rng.random(sweeps.shape)<.3
            sweeps[longer]-=np.sign(sweep or 1.)*2*np.pi
            previous=np.broadcast_to(cable[node],(len(rows),horizon,3)).copy()
            for j in range(3):
                f=(j+1)/3;angle=theta+sweeps*f
                r=(1-f)*np.linalg.norm(v)+f*(hint['radius']+.018)
                next_=previous.copy();next_[...,:2]=center+r[...,None]*np.stack([np.cos(angle),np.sin(angle)],axis=-1)
                delta=next_-previous
                delta*=np.minimum(1.,.085/np.maximum(np.linalg.norm(delta,axis=-1),1e-12))[...,None]
                d[rows,:,0,j]=delta;previous+=delta
        # Some lift-carry-lower profiles allow crossing over a peg; many remain
        # planar to preserve frictional support after release.
        lift=np.where(rng.random((batch,horizon,2))<.25,rng.uniform(.025,.07,(batch,horizon,2)),0.)
        d[...,0,2]+=lift;d[...,2,2]-=lift
        if structured_transports:
            # Lift-carry-lower and planar bow proposals. Their paths are
            # projected and checked before learned rollout scoring.
            rows=np.flatnonzero(np.arange(batch)%4==1)
            net=d[rows,:,0].sum(axis=-2)
            lift_height=max((p['height'] for p in evaluator.contract.pegs),default=.02)+.015
            d[rows,:,0]=0.
            d[rows,:,0,0,2]=lift_height
            d[rows,:,0,1,:2]=net[...,:2]
            d[rows,:,0,2,2]=net[...,2]-lift_height
            rows=np.flatnonzero(np.arange(batch)%4==2)
            net=d[rows,:,0].sum(axis=-2)
            tangent=np.stack([-net[...,1],net[...,0],np.zeros_like(net[...,0])],axis=-1)
            tangent/=np.maximum(np.linalg.norm(tangent,axis=-1,keepdims=True),1e-12)
            bow=tangent*rng.uniform(-.04,.04,(*tangent.shape[:-1],1))
            d[rows,:,0,0]+=bow;d[rows,:,0,2]-=bow
        if adaptive_corrections:
            # Reserve half for small coordinated corrections, including grasps
            # bracketing the largest error. The other half retains peg exploration.
            rows=np.arange(batch//2)
            worst=np.argsort(errors)[-min(8,n):]
            focus=rng.choice(worst,len(rows))
            left=np.clip(focus-2,lo,hi-5);right=np.clip(focus+2,left+4,hi)
            bracket=np.stack([left,right],axis=-1)
            # Include the last graspable station for correcting the passive tip.
            bracket[::4]=[hi-4,hi]
            if getattr(evaluator,'free_first',False):bracket[1::4]=[lo,lo+4]
            nodes[rows]=bracket[:,None]
            raw[rows,:,:2]=nodes[rows]/(n-1)
            displacement=target[nodes[rows]]-cable[nodes[rows]]
            gain=rng.choice([.2,.4,.7,1.,1.3],size=(len(rows),1,1,1))
            correction=np.repeat((displacement*gain/3)[...,None,:],3,axis=-2)
            sigma=float(np.clip(errors.max()*.04,.00025,.004))
            correction+=rng.normal(0,sigma,correction.shape)
            # Correlated directions retain a smooth three-waypoint transport.
            correction[::5]=np.repeat((displacement[::5]/3)[...,None,:],3,axis=-2)
            d[rows]=correction
            if horizon>1:
                # Subsequent actions cannot reuse the original displacement in
                # full. Include settle-only lookahead and reduced corrections.
                d[rows,1:]*=.25
                d[rows[::2],1:]=0.
        repair=getattr(evaluator,'repair',None)
        if repair is not None and repair.mode in ('clear','cross'):
            rows=np.arange(3*batch//4,batch)
            repair_nodes,repair_d=repair.proposals(cable,len(rows),horizon,rng)
            raw[rows,:,:2]=repair_nodes/(n-1)
            d[rows]=repair_d
        d*=np.minimum(1.,.09/np.maximum(np.linalg.norm(d,axis=-1),1e-12))[...,None]
        raw[...,2:]=d.reshape(batch,horizon,18)/DELTA_SCALE
        projected,valid=project(raw,cable)
        output.append(projected[valid.all(axis=1)])
    output=np.concatenate(output) if output else np.empty((0,horizon,20),np.float32)
    if len(output)<count:raise RuntimeError(f'Only {len(output)}/{count} feasible shape proposals in {attempts} draws')
    return output[:count],attempts


def weighted_grasp_mode(candidates,objective,current_count,temperature):
    best=int(np.argmin(objective))
    nodes=np.rint(candidates[...,:2]*(current_count-1)).astype(int)
    same=(nodes==nodes[best]).all(axis=(1,2))
    weights=np.exp(-(objective[same]-objective[best])/temperature);weights/=weights.sum()
    return np.einsum('k,kha->ha',weights,candidates[same]),int(same.sum())


def grasp_pairs(actions,count,*,bounds=None):
    """Sorted discrete grasp stations of each action, shape (..., 2)."""
    lo,hi=bounds or (1,count-2)
    nodes=np.clip(np.rint(np.asarray(actions)[...,:2]*(count-1)).astype(int),lo,hi)
    return np.sort(nodes,axis=-1)


class IneffectiveGrasps:
    """Temporarily bar grasp pairs whose executed action under-delivered its prediction.

    After each executed action, the realized reduction of the reported routing cost is
    compared with the reduction the forward model predicted for that action. When the
    prediction promised a meaningful gain and less than ``ratio`` of it was realized, the
    grasp pair (and pairs within ``radius`` stations of both grasps) is excluded from the
    next ``memory`` replanning steps. Zero-motion holds are never excluded, and nothing is
    excluded if every candidate would be. Uses only completed observations.
    """
    def __init__(self,memory=2,ratio=.25,radius=1,minimum_gain=.02,minimum_motion_m=.001):
        if memory<1 or not 0<=ratio<1 or radius<0 or minimum_gain<0:raise ValueError('Invalid ineffective-grasp settings')
        self.memory=int(memory);self.ratio=ratio;self.radius=int(radius);self.minimum_gain=minimum_gain
        self.minimum_motion=minimum_motion_m;self.blocked=[]

    def _motion(self,actions):
        a=np.asarray(actions)
        return np.linalg.norm(a[...,2:].reshape(*a.shape[:-1],2,3,3).sum(-2),axis=-1).max(-1)*DELTA_SCALE

    def mask(self,actions,count):
        if not self.blocked:return np.zeros(np.shape(actions)[:-1],bool)
        pairs=grasp_pairs(actions,count);out=np.zeros(pairs.shape[:-1],bool)
        for pair,_ in self.blocked:
            out|=(np.abs(pairs-np.asarray(pair)).max(-1)<=self.radius)
        return out&(self._motion(actions)>self.minimum_motion)

    def update(self,action,count,pre_cost,predicted_cost,realized_cost):
        self.blocked=[(pair,left-1) for pair,left in self.blocked if left>1]
        predicted=pre_cost-predicted_cost;realized=pre_cost-realized_cost
        pair=tuple(int(x) for x in grasp_pairs(action,count))
        flagged=bool(predicted>self.minimum_gain and realized<self.ratio*predicted and self._motion(action)>self.minimum_motion)
        if flagged:self.blocked.append((pair,self.memory))
        return dict(pair=list(pair),predicted_gain=float(predicted),realized_gain=float(realized),flagged=flagged,
                    blocked=[[list(q),left] for q,left in self.blocked])
