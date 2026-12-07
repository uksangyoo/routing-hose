"""Static task geometry, independent of any simulation backend."""
from __future__ import annotations

import numpy as np


def at_arc(line, fractions):
    line = np.asarray(line, dtype=float)
    lengths = np.r_[0., np.linalg.norm(np.diff(line, axis=0), axis=-1).cumsum()]
    return np.stack([np.interp(np.asarray(fractions)*lengths[-1], lengths, line[:, j])
                     for j in range(3)], axis=-1)


def self_crossing_geometry(points,spec):
    """Directed over-under crossing between two declared material intervals."""
    p=np.asarray(points,float)
    if p.ndim==2:p=p[None]
    n=p.shape[-2]
    def segments(interval):
        lo=max(0,int(np.floor(interval[0]*(n-1))))
        hi=min(n-1,int(np.ceil(interval[1]*(n-1))))
        return p[:,lo:hi],np.diff(p[:,lo:hi+1],axis=1)
    a,u=segments(spec['over_branch_arc_range']);b,v=segments(spec['under_branch_arc_range'])
    a=a[:,:,None];u=u[:,:,None];b=b[:,None];v=v[:,None]
    cross=lambda x,y:x[...,0]*y[...,1]-x[...,1]*y[...,0]
    den=cross(u,v);delta=b-a
    s=cross(delta,v)/np.where(np.abs(den)>1e-12,den,1.)
    t=cross(delta,u)/np.where(np.abs(den)>1e-12,den,1.)
    present=(np.abs(den)>1e-12)&(s>=0)&(s<=1)&(t>=0)&(t<=1)
    gaps=(a+s[...,None]*u-b-t[...,None]*v)[...,2]
    # If more than one crossing appears, all crossings in the two material
    # windows must have the declared over-under order.
    gap=np.where(present,gaps,np.inf).min(axis=(1,2))
    exists=present.any(axis=(1,2));gap=np.where(exists,gap,0.)
    valid=exists&(gap>=spec['minimum_vertical_separation_m'])
    return dict(present=exists,vertical_separation_m=gap,valid=valid,
                extra_cost_m=.04*(~exists)+np.maximum(spec['minimum_vertical_separation_m']-gap,0.))


def rest_centers(task):
    count = int(np.ceil(task['length_m']/task.get('physical_spacing_max_m', .03)))
    spacing = task['length_m']/count
    initial = task.get('initial_condition', {})
    if initial.get('type') == 'free_straight':
        start = np.array(initial['start_endpoint'], dtype=float)
        direction = np.array(initial['direction'], dtype=float)
        direction /= np.linalg.norm(direction)
    else:
        first = at_arc(task['target_line'], [0., 1/count])
        start = first[0]
        direction = first[1]-first[0]
        direction /= np.linalg.norm(direction)
    return start+(np.arange(count)+.5)[:, None]*spacing*direction


def starting_centers(task, seed):
    points = rest_centers(task)
    rng = np.random.default_rng(seed)
    initial = task.get('initial_condition', {})
    spacing = task['length_m']/len(points)
    if initial.get('type') == 'free_straight':
        amplitude = initial.get('lateral_wave_m', .008)
        phase = rng.uniform(-np.pi, np.pi)
        offset = amplitude*np.sin(np.linspace(0., 2*np.pi, len(points))+phase)
        direction=np.asarray(initial['direction'],float)[:2]
        direction/=np.linalg.norm(direction)
        normal=np.array([-direction[1],direction[0]])
        points[0,:2]+=offset[0]*normal+rng.uniform(-.015,.015,size=2)
        for j in range(1, len(points)):
            lateral=offset[j]-offset[j-1]
            points[j,:2]=points[j-1,:2]+np.sqrt(spacing**2-lateral**2)*direction+lateral*normal
    else:
        heading = np.arctan2(points[1, 1]-points[0, 1], points[1, 0]-points[0, 0])
        turn = rng.uniform(*initial.get('turn_range_rad', [.17, .21]))
        for j in range(1, len(points)):
            angle = heading+min(j-1, initial.get('turn_steps', 12))*turn
            points[j] = points[j-1]+spacing*np.array([np.cos(angle), np.sin(angle), 0.])
    return points
