"""Pure geometry contract for a captured routing target.

Scores observed or predicted hose states against the target shape and the side on
which it passes each peg; contains no simulator calls.
"""
import numpy as np


def reference_landmarks(target, pegs, table_z=.75, near_m=.055):
    target=np.asarray(target,float);start=target[:-1,:2];direction=np.diff(target[:,:2],axis=0)
    den=np.maximum((direction*direction).sum(-1),1e-12);landmarks=[]
    for peg_id,peg in enumerate(pegs):
        xy=np.array([peg['x'],peg['y']]);u=np.clip(((xy-start)*direction).sum(-1)/den,0,1)
        projections=start+u[:,None]*direction;distance=np.linalg.norm(projections-xy,axis=-1)
        j=int(distance.argmin());point=target[j]*(1-u[j])+target[j+1]*u[j]
        if distance[j]>near_m or point[2]>table_z+peg['height']:continue
        if distance[j]<=peg['radius']:raise ValueError('Goal intersects a peg')
        normal=(point[:2]-xy)/distance[j]
        landmarks.append(dict(peg_id=peg_id,segment=j,arc=float((j+u[j])/(len(target)-1)),
            point=point.tolist(),normal=normal.tolist(),side_margin_m=min(.006,.5*float(distance[j])),
            top_z=table_z+peg['height']))
    return sorted(landmarks,key=lambda item:item['arc'])


class CapturedShapeContract:
    def __init__(self, target, pegs, table_z=.75, *, mean_tol=.010,
                 max_tol=.020, tip_tol=.015):
        self.target = np.asarray(target,float).copy()
        self.pegs = list(pegs)
        self.table_z = float(table_z)
        self.mean_tol, self.max_tol, self.tip_tol = map(float,(mean_tol,max_tol,tip_tol))
        self.landmarks = reference_landmarks(target,pegs,table_z)
        n = len(target)
        for landmark in self.landmarks:
            j = landmark['segment']
            landmark['window'] = [max(0,j-3),min(n-1,j+4)]
            normal = np.asarray(landmark['normal'])
            tangent = np.array([-normal[1],normal[0]])
            peg = self.pegs[landmark['peg_id']]
            lo,hi = landmark['window']
            signed = (self.target[lo:hi+1,:2]-[peg['x'],peg['y']])@tangent
            landmark['crossing_direction'] = float(np.sign((self.target[j+1,:2]-self.target[j,:2])@tangent))
            landmark['crossing_span_m'] = float(min(.004,.5*max(0.,min(signed.max(),-signed.min()))))

    def geometry(self, batch):
        batch = np.asarray(batch,float)
        if batch.ndim == 2: batch = batch[None]
        if batch.shape[1:] != self.target.shape:
            raise ValueError('Captured shape and observation must use the same material points')
        finite = np.isfinite(batch).all(axis=(1,2))
        batch = np.where(finite[:,None,None],batch,self.target)
        errors = np.linalg.norm(batch-self.target,axis=-1)
        sides, gaps, crossings, closest_sides, crossing_sides = [], [], [], [], []
        for landmark in self.landmarks:
            peg = self.pegs[landmark['peg_id']]
            lo,hi = landmark['window']
            points = batch[:,lo:hi+1]
            normal = np.asarray(landmark['normal'])
            tangent = np.array([-normal[1],normal[0]])
            relative = points[:,:,:2]-[peg['x'],peg['y']]
            station = relative@tangent
            den = np.diff(station,axis=1)
            t = -station[:,:-1]/np.where(np.abs(den)>1e-10,den,1.)
            crossed = (np.abs(den)>1e-10)&(t>=-1e-8)&(t<=1+1e-8)
            crossed &= den*landmark['crossing_direction'] > 0
            arc = (lo+np.arange(hi-lo)[None]+t)/(len(self.target)-1)
            nearest = np.where(crossed,np.abs(arc-landmark['arc']),np.inf).argmin(axis=1)
            pick = lambda value: np.take_along_axis(value,nearest[:,None],axis=1)[:,0]
            cross_points = points[:,:-1]+np.clip(t,0,1)[:,:,None]*np.diff(points,axis=1)
            signed = pick((cross_points[:,:,:2]-[peg['x'],peg['y']])@normal)
            height = pick(cross_points[:,:,2])
            span = landmark['crossing_span_m']
            present = crossed.any(axis=1)&(station.min(axis=1)<=-span+1e-8)&(station.max(axis=1)>=span-1e-8)
            # Check the actual local closest approach too. A correctly placed
            # material point cannot excuse its neighbouring segment passing wrong.
            delta = np.diff(relative,axis=1)
            u = np.clip(-(relative[:,:-1]*delta).sum(-1)/np.maximum((delta*delta).sum(-1),1e-12),0,1)
            projected = relative[:,:-1]+u[:,:,None]*delta
            closest = np.linalg.norm(projected,axis=-1).argmin(axis=1)
            near_signed = np.take_along_axis(projected@normal,closest[:,None],axis=1)[:,0]
            margin = landmark['side_margin_m']
            correct = present&(signed>=margin)&(near_signed>=margin)&(height<=landmark['top_z']+.001)
            gap = np.maximum(margin-signed,0)+np.maximum(margin-near_signed,0)
            gap += np.maximum(station.min(axis=1)+span,0)+np.maximum(span-station.max(axis=1),0)
            gap += np.maximum(height-landmark['top_z'],0)
            sides.append(correct&finite);gaps.append(gap);crossings.append(present&finite);closest_sides.append(near_signed)
            crossing_sides.append(signed)
        stack = lambda rows: np.stack(rows,axis=1) if rows else np.zeros((len(batch),0))
        # Close the difference between observed and target curves using their tip
        # connectors. An opposite-side route changes winding even if it is close
        # enough to pass a distance-only metric. Success also requires close tips.
        loop = np.concatenate([batch,np.broadcast_to(self.target[::-1],batch.shape)],axis=1)
        winding = []
        for peg in self.pegs:
            v = loop[:,:,:2]-[peg['x'],peg['y']]
            w = np.roll(v,-1,axis=1)
            angles = np.arctan2(v[:,:,0]*w[:,:,1]-v[:,:,1]*w[:,:,0],(v*w).sum(-1))
            winding.append(np.rint(angles.sum(axis=1)/(2*np.pi)).astype(int))
        return dict(mean=errors.mean(axis=1),maximum=errors.max(axis=1),tip=errors[:,-1],
                    sides=stack(sides).astype(bool),side_gap=stack(gaps),
                    crossings=stack(crossings).astype(bool),closest_signed=stack(closest_sides),
                    crossing_signed=stack(crossing_sides),
                    winding=stack(winding).astype(int),finite=finite)

    def valid(self, batch):
        g = self.geometry(batch)
        return (g['finite']&(g['mean']<=self.mean_tol)&(g['maximum']<=self.max_tol)
                &(g['tip']<=self.tip_tol)&g['sides'].all(axis=1)&(g['winding']==0).all(axis=1))

    def extra_cost(self, batch):
        g = self.geometry(batch)
        side = g['side_gap'].mean(axis=1) if len(self.landmarks) else np.zeros(len(g['mean']))
        topology = (np.abs(g['winding']).mean(axis=1) if self.pegs else np.zeros(len(g['mean'])))
        near = (g['mean']<.08)&(g['tip']<.08)
        # Full mean-shape error is already in the parent goal at full strength.
        return np.where(g['finite'],.35*g['maximum']+.25*g['tip']+2*side+.04*near*topology,1e3)

    def report(self, state):
        g = self.geometry(state)
        return dict(mean_error_mm=float(g['mean'][0]*1000),max_error_mm=float(g['maximum'][0]*1000),
                    tip_error_mm=float(g['tip'][0]*1000),
                    shape_pass=bool(g['finite'][0] and g['mean'][0]<=self.mean_tol and g['maximum'][0]<=self.max_tol and g['tip'][0]<=self.tip_tol),
                    peg_ids=[p['peg_id'] for p in self.landmarks],side_matches=g['sides'][0].tolist(),
                    crossings_present=g['crossings'][0].tolist(),winding_difference=g['winding'][0].tolist(),
                    contract_pass=bool(self.valid(state)[0]))

    def schema(self):
        return dict(method='full-shape-and-actual-peg-crossings',mean_tol_m=self.mean_tol,
                    max_tol_m=self.max_tol,tip_tol_m=self.tip_tol,landmarks=self.landmarks,
                    winding_reference='Closed difference between observed and captured target curves')
