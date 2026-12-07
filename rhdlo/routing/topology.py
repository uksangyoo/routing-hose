"""Protected over-under and loop proposal families for learned routing MPPI.

Pure numpy. Every quantity is precomputed from the declared target, or computed
from the current released observation only: ``observe`` is stateless, so a
continuation needs no hidden memory beyond the warm-start phase label. The rows
are ordinary candidates; the same learned predictor and objective score them.
Every leg is at most 8.8 cm and every action ends lowered, never released in air.
"""
import numpy as np

from rhdlo.data import DELTA_SCALE
from rhdlo.routing.objective import target_crossing_stations
from rhdlo.routing.task_geometry import self_crossing_geometry

PHASES=('done','clear','lay','loop','idle')
FAMILY_PHASE={'crossing_lay':'lay','crossing_clear':'clear','loop_wrap':'loop','loop_over_peg':'loop'}
FAMILY_DEFAULTS={
    'crossing_lay':dict(weight=1.,lift_m=[.03,.05],over_offsets=[0,3],pin_offsets=[-1,1],nudge_fraction=.3,
                        under_first_fraction=.5,seat_clearance_m=.003,lead_m=.02,goal_sigma_m=.004,
                        goal_noise_cap_m=.008,carry_fraction=.3),
    'crossing_clear':dict(weight=1.,clearance_m=.06,compact_fraction=.3),
    'loop_wrap':dict(weight=.65,lead_tol_deg=40.,sweep_fraction=[.5,1.1],radius_margin_m=.008,
                     axis_clearance_m=.005,continue_fraction=.5),
    'loop_over_peg':dict(weight=.35,lift_margin_m=[.012,.03],min_deficit_deg=110.,goal_jitter_m=.006)}
GATING_DEFAULTS=dict(loop_activation_radius_m=.15,under_tol_m=.025,pegs_done_slack=1,lay_reach_m=.18,
                     reversed_margin_m=.004,loop_turns=.75,loop_station_radius_m=.09)
LEG=.088


def swept_turns(line,center,densify=3):
    """Open-curve swept angle about ``center`` in turns, segments subdivided."""
    line=np.asarray(line,float)[:,:2]
    f=np.linspace(0,1,densify,endpoint=False)
    dense=np.concatenate([(line[:-1,None]*(1-f[:,None])+line[1:,None]*f[:,None]).reshape(-1,2),line[-1:]])
    v=dense-center;angle=np.unwrap(np.arctan2(v[:,1],v[:,0]))
    return float((angle[-1]-angle[0])/(2*np.pi))


def cap_legs(d,limit=LEG):
    d=np.asarray(d,float)
    return d*np.minimum(1.,limit/np.maximum(np.linalg.norm(d,axis=-1),1e-12))[...,None]


class TopologyProposer:
    def __init__(self,contract,spec,pegs,radius,floor,fixed_first,grasp_ends=False,*,quota=.25,
                 refill_draw_factor=8,family_elites=1,families=None,gating=None):
        if not spec:raise ValueError('Topology proposals require a declared self-crossing')
        if not 0<quota<1 or refill_draw_factor<1 or family_elites<0:raise ValueError('Invalid topology quota settings')
        families=({name:{} for name in FAMILY_DEFAULTS} if families is None else families)
        unknown=set(families)-set(FAMILY_DEFAULTS)
        if unknown:raise ValueError(f'Unknown topology families: {sorted(unknown)}')
        self.families={}
        for name,options in families.items():
            bad=set(options)-set(FAMILY_DEFAULTS[name])
            if bad:raise ValueError(f'Unknown {name} settings: {sorted(bad)}')
            self.families[name]=dict(FAMILY_DEFAULTS[name],**options)
            if self.families[name]['weight']<0:raise ValueError('Family weights must be nonnegative')
        gating=dict(gating or {});bad=set(gating)-set(GATING_DEFAULTS)
        if bad:raise ValueError(f'Unknown topology gating settings: {sorted(bad)}')
        self.gating=dict(GATING_DEFAULTS,**gating)
        self.quota=float(quota);self.refill=int(refill_draw_factor);self.family_elites=int(family_elites)
        self.contract=contract;self.spec=spec;self.target=np.asarray(contract.target,float)
        self.pegs=np.asarray(pegs,float).reshape(-1,4);self.radius=float(radius);self.floor=float(floor)
        self.fixed_first=bool(fixed_first);n=self.n=len(self.target)
        from rhdlo.routing.mppi import grasp_bounds
        self.lo,self.hi=grasp_bounds(n,self.fixed_first,grasp_ends)
        self.i,self.s,self.j,self.t=target_crossing_stations(self.target,spec)
        self.late=spec['over_branch_arc_range'][0]>spec['under_branch_arc_range'][0]
        self.k_over=int(np.clip(self.i+round(self.s),0,n-1))
        self.cross_xy=((1-self.s)*self.target[self.i]+self.s*self.target[self.i+1])[:2]
        window=lambda r:(max(0,int(np.floor(r[0]*(n-1)))),min(n-1,int(np.ceil(r[1]*(n-1)))))
        self.under_window=window(spec['under_branch_arc_range']);self.over_window=window(spec['over_branch_arc_range'])
        # Loop entry: the end of the earlier branch facing the loop material.
        self.loop_entry=int(np.clip(self.under_window[1]+2 if self.late else self.under_window[0]-2,self.lo,self.hi))
        turns=[swept_turns(self.target,p[:2]) for p in self.pegs]
        loops=[k for k,v in enumerate(turns) if abs(v)>self.gating['loop_turns']]
        self.loop_peg=max(loops,key=lambda k:abs(turns[k])) if loops else None
        self.anchor=0 if self.fixed_first else self.j
        if self.loop_peg is not None:
            center=self.pegs[self.loop_peg,:2]
            rho=np.linalg.norm(self.target[:,:2]-center,axis=-1)
            self.loop_stations=np.flatnonzero(rho<self.gating['loop_station_radius_m'])
            self.target_angle=self._relative_angle(self.target)
            self.target_rho=rho
        else:self.loop_stations=np.zeros(0,int)

    # Released-observation phase -------------------------------------------------
    def _relative_angle(self,state):
        """Material-unwrapped polar angle about the loop peg, zero at the anchor."""
        v=np.asarray(state,float)[:,:2]-self.pegs[self.loop_peg,:2]
        angle=np.unwrap(np.arctan2(v[:,1],v[:,0]))
        return angle-angle[self.anchor]

    def deficits(self,state):
        return self.target_angle-self._relative_angle(state)

    def nominal_quota(self,count):return int(round(self.quota*count))

    def clear_frame(self,state):
        from rhdlo.routing.crossing import CrossingRepair
        scratch=CrossingRepair(self.contract,self.spec,clearance_m=self.families.get('crossing_clear',FAMILY_DEFAULTS['crossing_clear'])['clearance_m'])
        scratch._enter_clear(np.asarray(state,float))
        return scratch.origin,scratch.normal

    def observe(self,state,stage_info=None):
        state=np.asarray(state,float)
        if not np.isfinite(state).all():raise ValueError('Topology phase needs a finite observation')
        g=self.gating;crossing=self_crossing_geometry(state,self.spec)
        present=bool(crossing['present'][0]);gap=float(crossing['vertical_separation_m'][0])
        winding=int(self.contract.geometry(state)['winding'][0][self.loop_peg]) if self.loop_peg is not None else 0
        loop_distance=(float(np.median(np.linalg.norm(state[self.loop_stations,:2]-self.pegs[self.loop_peg,:2],axis=-1)))
                       if len(self.loop_stations) else float('inf'))
        reach=float(np.linalg.norm(state[self.k_over,:2]-self.target[self.k_over,:2]))
        pegs_done=bool(stage_info is not None and stage_info['active']>=stage_info['count']-g['pegs_done_slack'])
        if crossing['valid'][0]:phase='done'
        elif present and gap<-g['reversed_margin_m']:phase='clear'
        elif (winding==0 or pegs_done) and reach<=g['lay_reach_m']:phase='lay'
        elif self.loop_peg is not None and winding!=0 and loop_distance<g['loop_activation_radius_m']:phase='loop'
        else:phase='idle'
        info=dict(phase=phase,crossing_present=present,vertical_separation_m=gap,loop_peg=self.loop_peg,
                  loop_winding=winding,loop_median_distance_m=loop_distance,over_reach_m=reach,pegs_done=pegs_done)
        if phase=='clear':
            origin,normal=self.clear_frame(state);info.update(clear_origin=origin.tolist(),clear_normal=normal.tolist())
        return info

    def quotas(self,count,phase):
        names=[f for f in self.families if FAMILY_PHASE[f]==phase and self.families[f]['weight']>0]
        total=self.nominal_quota(count) if names else 0
        if not total:return {}
        w=np.array([self.families[f]['weight'] for f in names]);share=total*w/w.sum()
        q=np.floor(share).astype(int)
        for k in np.argsort(-(share-q),kind='stable')[:total-q.sum()]:q[k]+=1
        return {f:int(v) for f,v in zip(names,q)}

    # Proposals ------------------------------------------------------------------
    def proposals(self,state,quotas,horizon,rng,project):
        """Projected rows valid at every horizon step; a shortfall never raises."""
        state=np.asarray(state,float);rows=[];ids=[];shortfall={};valid_rows={}
        for name,q in quotas.items():
            got=[];have=0;made=0
            for _ in range(self.refill):
                if have>=q:break
                nodes,d=getattr(self,'_'+name)(state,int(np.ceil(1.5*q)),horizon,rng)
                made+=len(nodes)
                if not len(nodes):continue
                raw=np.zeros((len(nodes),horizon,20),np.float32)
                raw[...,:2]=nodes/(self.n-1);raw[...,2:]=(cap_legs(d).reshape(len(nodes),horizon,18)/DELTA_SCALE)
                projected,okay=project(raw,state)
                keep=projected[np.asarray(okay).all(axis=1)];got.append(keep);have+=len(keep)
            keep=np.concatenate(got)[:q] if got else np.zeros((0,horizon,20),np.float32)
            rows.append(keep);ids+= [name]*len(keep);shortfall[name]=q-len(keep);valid_rows[name]=dict(kept=len(keep),drawn=made)
        rows=np.concatenate(rows) if rows else np.zeros((0,horizon,20),np.float32)
        return rows.astype(np.float32),np.array(ids,dtype=object),shortfall,valid_rows

    # Shared geometry -----------------------------------------------------------
    def _strands(self,state,k):
        """Other-strand stations of the hose more than four capsules from ``k``."""
        idx=np.arange(self.n);return idx[np.abs(idx-k)>4]

    def _path_top(self,state,k,start,goal):
        a=np.asarray(start,float)[:2];b=np.asarray(goal,float)[:2];v=b-a
        def distance(points):
            u=np.clip(((points-a)@v)/max(v@v,1e-12),0,1)
            return np.linalg.norm(points-a-u[:,None]*v,axis=-1)
        other=self._strands(state,k);top=-np.inf
        near=distance(state[other,:2])<2*self.radius+.01
        if near.any():top=float(state[other[near],2].max())
        for x,y,r,h in self.pegs:
            if distance(np.array([[x,y]]))[0]<r+self.radius:top=max(top,.75+h+self.radius+.015)
        return top

    def _support(self,state,k,xy):
        """Height of the highest other strand under ``xy`` (None if none within 2r)."""
        other=self._strands(state,k);segments=other[other<self.n-1]
        segments=segments[np.isin(segments+1,other)]
        if not len(segments):return None
        a=state[segments];v=state[segments+1]-a
        u=np.clip(((xy-a[:,:2])*v[:,:2]).sum(-1)/np.maximum((v[:,:2]**2).sum(-1),1e-12),0,1)
        closest=a+u[:,None]*v;near=np.linalg.norm(closest[:,:2]-xy,axis=-1)<2*self.radius
        return float(closest[near,2].max()) if near.any() else None

    def _lay(self,state,k,rng,o,goal_xy=None):
        """Lift over every other strand on the path, carry, lower onto the seat."""
        r=self.radius;start=state[k]
        if goal_xy is None:
            noise=rng.normal(0,o['goal_sigma_m'],2);norm=np.linalg.norm(noise)
            noise*=min(1.,o['goal_noise_cap_m']/max(norm,1e-12))
            goal_xy=self.target[k,:2]+noise
        top=self._path_top(state,k,start,goal_xy)
        rise=max(top+2*r-start[2],0.)+rng.uniform(*o['lift_m'])
        rise=min(rise,LEG)
        planar=goal_xy-start[:2];distance=np.linalg.norm(planar)
        direction=planar/max(distance,1e-12)
        # Lead only from a start already clear of every other strand.
        others=state[self._strands(state,k),:2]
        clear=len(others)==0 or np.linalg.norm(others-start[:2],axis=-1).min()>2*r+.03
        lead=min(o['lead_m'],distance,np.sqrt(max(LEG**2-rise**2,0)))*rng.uniform(0,1)*clear
        leg0=np.r_[lead*direction,rise]
        carry=planar-lead*direction;length=np.linalg.norm(carry)
        carry=carry*min(1.,LEG/max(length,1e-12))
        if length>LEG:
            # A truncated carry must not lower onto a peg; back off along the path.
            for _ in range(20):
                landing=start[:2]+lead*direction+carry
                if all(np.linalg.norm(landing-[x,y])>=r_peg+r+.005 for x,y,r_peg,_ in self.pegs):break
                carry=carry*max(0.,1-.005/max(np.linalg.norm(carry),1e-12))
        leg1=np.r_[carry,0.]
        landing=start[:2]+lead*direction+carry
        support=self._support(state,k,landing)
        land=max(self.target[k,2],self.floor) if support is None else max(self.target[k,2],support+2*r+o['seat_clearance_m'])
        leg2=np.r_[0.,0.,land-(start[2]+rise)]
        if abs(leg2[2])>LEG:leg2[2]=-LEG
        return np.stack([leg0,leg1,leg2]),goal_xy

    def _pin(self,state,pin,rng,o):
        d=np.zeros((3,3))
        if rng.random()<o['nudge_fraction']:
            d[:,:2]=(self.target[pin,:2]-state[pin,:2])/3
        return cap_legs(d)

    @staticmethod
    def _follow(pin_start,grasp_start,grasp_legs):
        """Planar anchor legs that never let the hand separation grow (lift over a peg
        from a taut strand would otherwise be pulled back into the peg)."""
        separation=np.linalg.norm(grasp_start-pin_start);p0=np.array(grasp_start,float);p1=np.array(pin_start,float)
        legs=np.zeros((3,3))
        for w,leg in enumerate(grasp_legs):
            p0=p0+leg;offset=p0-p1;excess=np.linalg.norm(offset)-separation
            if excess>0:
                step=np.r_[offset[:2],0.];step*=excess/max(np.linalg.norm(offset[:2]),1e-12)
                legs[w]=cap_legs(step[None])[0];p1=p1+legs[w]
        return legs

    def _tail_toward(self,offset):
        """Over-branch stations toward its free tail."""
        return offset if self.late else -offset

    # Families -------------------------------------------------------------------
    def _crossing_lay(self,state,count,horizon,rng):
        o=self.families['crossing_lay'];nodes=[];legs=[]
        cross_under=(1-self.t)*state[self.j,:2]+self.t*state[self.j+1,:2]
        under_off=np.linalg.norm(cross_under-self.cross_xy)>self.gating['under_tol_m']
        for _ in range(count):
            k=int(np.clip(self.k_over+self._tail_toward(rng.integers(o['over_offsets'][0],o['over_offsets'][1]+1)),self.lo,self.hi))
            pin=int(np.clip(self.j+rng.integers(o['pin_offsets'][0],o['pin_offsets'][1]+1),self.lo,self.hi))
            if abs(k-pin)<4:continue
            n=np.tile([k,pin],(horizon,1));d=np.zeros((horizon,2,3,3))
            if horizon>1 and under_off and rng.random()<o['under_first_fraction']:
                # Under strand first: planar toward its target while pinning the loop entry.
                entry=self.loop_entry
                if abs(entry-self.j)<4:continue
                move=self.target[self.j,:2]-state[self.j,:2]
                n[0]=[self.j,entry];d[0,0,:,:2]=move/3;d[0]=cap_legs(d[0])
                estimate=state.copy();estimate[self.j]+=d[0,0].sum(0)
                d[1,0],_=self._lay(estimate,k,rng,o);d[1,1]=self._pin(estimate,pin,rng,o)
            else:
                d[0,0],goal=self._lay(state,k,rng,o);d[0,1]=self._pin(state,pin,rng,o)
                if horizon>1 and rng.random()<o['carry_fraction']:
                    estimate=state.copy();estimate[k]+=d[0,0].sum(0)
                    if np.linalg.norm(goal-estimate[k,:2])>.002:
                        d[1,0],_=self._lay(estimate,k,rng,o,goal_xy=goal)
            nodes.append(n);legs.append(d)
        return self._stack(nodes,legs,horizon)

    def _crossing_clear(self,state,count,horizon,rng):
        o=self.families['crossing_clear'];lay=dict(FAMILY_DEFAULTS['crossing_lay'],**self.families.get('crossing_lay',{}))
        origin,normal=self.clear_frame(state);goal=origin+o['clearance_m']*normal
        nodes=[];legs=[]
        for _ in range(count):
            k=int(self.hi-rng.integers(0,3) if self.late else self.lo+rng.integers(0,3))
            pin=int(np.clip(self.j,self.lo,self.hi))
            if abs(k-pin)<4:continue
            n=np.tile([k,pin],(horizon,1));d=np.zeros((horizon,2,3,3))
            retract=goal-state[k,:2]
            if rng.random()<o['compact_fraction']:
                leg0=np.r_[cap_legs(retract[None])[0],0.]
                after=state[k]+leg0;rise=min(max(self._path_top(state,k,after,self.target[k])+2*self.radius-after[2],0.)+rng.uniform(*lay['lift_m']),.07)
                carry=self.target[k,:2]-after[:2];room=np.sqrt(max(LEG**2-rise**2,0))
                carry=carry*min(1.,room/max(np.linalg.norm(carry),1e-12))
                leg1=np.r_[carry,rise];landing=after[:2]+carry
                support=self._support(state,k,landing)
                land=max(self.target[k,2],self.floor if support is None else support+2*self.radius+lay['seat_clearance_m'])
                d[0,0]=[leg0,leg1,[0.,0.,land-(after[2]+rise)]]
            else:
                d[0,0,:,:2]=retract/3;d[0,0]=cap_legs(d[0,0])
                if horizon>1:
                    estimate=state.copy();estimate[k]+=d[0,0].sum(0)
                    d[1,0],_=self._lay(estimate,k,rng,lay)
            nodes.append(n);legs.append(d)
        return self._stack(nodes,legs,horizon)

    def _wrap_legs(self,start,center,target_rho,sweep,o,target_z):
        """Three polar chords toward the swept angle; shrink until clear of the axis."""
        v=start[:2]-center;rho0=np.linalg.norm(v);theta=np.arctan2(v[1],v[0])
        peg_r=self.pegs[self.loop_peg,2];safe=peg_r+self.radius+o['axis_clearance_m']
        end_rho=max(target_rho,peg_r+self.radius+o['radius_margin_m'])
        for _ in range(16):
            f=np.array([1/3,2/3,1.])
            rho=(1-f)*rho0+f*end_rho;angle=theta+f*sweep
            points=np.vstack([start[:2],center+rho[:,None]*np.stack([np.cos(angle),np.sin(angle)],-1)])
            chords=np.diff(points,axis=0)
            a=points[:-1]-center;u=np.clip(-(a*chords).sum(-1)/np.maximum((chords*chords).sum(-1),1e-12),0,1)
            closest=np.linalg.norm(a+u[:,None]*chords,axis=-1)
            if np.linalg.norm(chords,axis=-1).max()<=.085 and closest.min()>=safe:
                legs=np.zeros((3,3));legs[:,:2]=chords;legs[2,2]=target_z-start[2]
                return legs,sweep
            sweep*=.8
        return None,0.

    def _loop_wrap(self,state,count,horizon,rng):
        o=self.families['loop_wrap'];center=self.pegs[self.loop_peg,:2]
        deficit=self.deficits(state);order=self.loop_stations if self.anchor<=self.loop_stations.min() else self.loop_stations[::-1]
        late=np.flatnonzero(np.abs(deficit[order])>np.radians(o['lead_tol_deg']))
        if not len(late):return self._stack([],[],horizon)
        lead=int(order[late[0]]);away=1 if self.anchor<=lead else -1
        nodes=[];legs=[]
        for _ in range(count):
            g=int(np.clip(lead+away*rng.integers(0,3),self.lo,self.hi))
            pin=lead-away*int(rng.integers(3,6));pin=max(self.anchor,pin) if away>0 else min(self.anchor,pin)
            pin=int(np.clip(pin,self.lo,self.hi))
            if abs(g-pin)<4:pin=int(np.clip(g-4*away,self.lo,self.hi))
            if abs(g-pin)<4:continue
            sweep=rng.uniform(*o['sweep_fraction'])*deficit[g]
            first,done=self._wrap_legs(state[g],center,self.target_rho[g],sweep,o,self.target[g,2])
            if first is None:continue
            n=np.tile([g,pin],(horizon,1));d=np.zeros((horizon,2,3,3));d[0,0]=first
            if horizon>1 and rng.random()<o['continue_fraction'] and abs(deficit[g]-done)>np.radians(o['lead_tol_deg']):
                after=state[g]+first.sum(0)
                more,_=self._wrap_legs(after,center,self.target_rho[g],deficit[g]-done,o,self.target[g,2])
                if more is not None:d[1,0]=more
            nodes.append(n);legs.append(d)
        return self._stack(nodes,legs,horizon)

    def _loop_over_peg(self,state,count,horizon,rng):
        o=self.families['loop_over_peg'];x,y,peg_r,h=self.pegs[self.loop_peg]
        deficit=self.deficits(state)
        choices=self.loop_stations[np.abs(deficit[self.loop_stations])>np.radians(o['min_deficit_deg'])]
        choices=choices[(choices>=self.lo)&(choices<=self.hi)]
        nodes=[];legs=[]
        if not len(choices):return self._stack(nodes,legs,horizon)
        for _ in range(count):
            g=int(rng.choice(choices));away=1 if self.anchor<=g else -1
            pin=int(np.clip(g-away*rng.integers(4,8),self.lo,self.hi))
            if abs(g-pin)<4:continue
            top=.75+h+self.radius+rng.uniform(*o['lift_margin_m'])
            leg0=np.r_[0.,0.,max(top-state[g,2],0.)]
            carry=self.target[g,:2]+rng.uniform(-o['goal_jitter_m'],o['goal_jitter_m'],2)-state[g,:2]
            carry=carry*min(1.,LEG/max(np.linalg.norm(carry),1e-12))
            leg1=np.r_[carry,0.];leg2=np.r_[0.,0.,self.target[g,2]-(state[g,2]+leg0[2])]
            if abs(leg2[2])>LEG:continue
            n=np.tile([g,pin],(horizon,1));d=np.zeros((horizon,2,3,3));d[0,0]=[leg0,leg1,leg2]
            d[0,1]=self._follow(state[pin],state[g],d[0,0])
            nodes.append(n);legs.append(d)
        return self._stack(nodes,legs,horizon)

    @staticmethod
    def _stack(nodes,legs,horizon):
        if not nodes:return np.zeros((0,horizon,2),int),np.zeros((0,horizon,2,3,3))
        return np.asarray(nodes,int),np.asarray(legs,float)
