"""Common centerline clearance against the finite cylindrical routing pegs."""
import numpy as np


def minimum_self_clearance(points,cable_radius):
    """Exact segment distances for nonadjacent centerline segments in 3D."""
    p=np.asarray(points,float);count=p.shape[-2]-1
    i,j=np.triu_indices(count,k=2)
    if not len(i):return np.full(p.shape[:-2],np.inf)
    a=p[...,i,:];b=p[...,j,:];u=p[...,i+1,:]-a;v=p[...,j+1,:]-b
    w=a-b
    aa=(u*u).sum(-1);bb=(u*v).sum(-1);cc=(v*v).sum(-1)
    dd=(u*w).sum(-1);ee=(v*w).sum(-1);den=aa*cc-bb*bb
    s=(bb*ee-cc*dd)/np.where(den>1e-20,den,1.)
    t=(aa*ee-bb*dd)/np.where(den>1e-20,den,1.)
    interior=(den>1e-20)&(s>=0)&(s<=1)&(t>=0)&(t<=1)
    distance=np.where(interior,np.linalg.norm(w+s[...,None]*u-t[...,None]*v,axis=-1),np.inf)
    def endpoint_distance(point,origin,direction):
        fraction=np.clip(((point-origin)*direction).sum(-1)/np.maximum((direction*direction).sum(-1),1e-30),0,1)
        return np.linalg.norm(point-origin-fraction[...,None]*direction,axis=-1)
    for value in (endpoint_distance(a,b,v),endpoint_distance(a+u,b,v),
                  endpoint_distance(b,a,u),endpoint_distance(b+v,a,u)):
        distance=np.minimum(distance,value)
    return distance.min(axis=-1)-2*float(cable_radius)


def minimum_peg_clearance(points,pegs,cable_radius,*,table_z=.75,iterations=24):
    """Minimum segment-to-solid-cylinder distance minus the cable radius.

    Distance to a convex solid along a line is convex. Ternary subdivision bounds
    the minimizing interval, including contacts between observation stations and
    the rounded clearance region above a peg's top. Endpoints are checked too.
    With 3 cm stations, 24 iterations leave less than 2 micrometers of positional
    uncertainty, well below the declared 1 mm compliance allowance.
    """
    p=np.asarray(points,float);pegs=np.asarray(pegs,float).reshape(-1,4)
    if p.ndim<2 or p.shape[-1]!=3 or p.shape[-2]<2:raise ValueError('Ordered 3D centerlines required')
    if cable_radius<=0:raise ValueError('Positive cable radius required')
    if not len(pegs):return np.full(p.shape[:-2],np.inf)
    a=p[...,:-1,None,:];v=p[...,1:,None,:]-a
    x,y,r,h=np.moveaxis(pegs,-1,0)
    def distance(t):
        q=a+t[...,None]*v
        radial=np.maximum(np.sqrt((q[...,0]-x)**2+(q[...,1]-y)**2)-r,0)
        vertical=np.maximum(np.abs(q[...,2]-(table_z+h/2))-h/2,0)
        return np.sqrt(radial**2+vertical**2)
    shape=(*p.shape[:-2],p.shape[-2]-1,len(pegs))
    low=np.zeros(shape);high=np.ones(shape)
    edges=np.minimum(distance(low),distance(high))
    for _ in range(iterations):
        left=(2*low+high)/3;right=(low+2*high)/3
        choose_left=distance(left)<=distance(right)
        low=np.where(choose_left,low,left);high=np.where(choose_left,right,high)
    result=np.minimum(edges,distance((low+high)/2))
    return result.min(axis=(-1,-2))-float(cable_radius)


def peg_clearance_ok(points,pegs,cable_radius,tolerance,*,table_z=.75):
    """Exactly ``(minimum_peg_clearance(points, ...) >= -tolerance)`` per centerline.

    A segment's distance to a finite cylinder is at least its planar distance to
    the peg axis minus the peg radius. Segments already farther than the allowed
    clearance cannot change the decision, so only nearby segments use the exact
    ternary search.
    """
    p=np.asarray(points,float);pegs=np.asarray(pegs,float).reshape(-1,4)
    lead=p.shape[:-2]
    if not len(pegs):return np.ones(lead,bool)
    flat=p.reshape(-1,p.shape[-2],3)
    a=flat[:,:-1,None,:2];v=flat[:,1:,None,:2]-a
    center=pegs[None,None,:,:2]
    u=np.clip(((center-a)*v).sum(-1)/np.maximum((v*v).sum(-1),1e-30),0,1)
    planar=np.linalg.norm(a+u[...,None]*v-center,axis=-1)-pegs[None,None,:,2]
    near=(planar-cable_radius<-tolerance+1e-9).any(axis=(1,2))
    ok=np.ones(len(flat),bool)
    if near.any():
        ok[near]=minimum_peg_clearance(flat[near],pegs,cable_radius,table_z=table_z)>=-tolerance
    return ok.reshape(lead)


def self_clearance_ok(points,cable_radius,tolerance):
    """Exactly ``(minimum_self_clearance(points, r) >= -tolerance)`` per centerline.

    Nonadjacent segment pairs whose axis-aligned boxes are separated by at least
    the required distance cannot violate it; exact distances are computed only
    for centerlines with some close pair.
    """
    p=np.asarray(points,float);lead=p.shape[:-2]
    flat=p.reshape(-1,p.shape[-2],3);count=flat.shape[1]-1
    i,j=np.triu_indices(count,k=2)
    if not len(i):return np.ones(lead,bool)
    lo=np.minimum(flat[:,:-1],flat[:,1:]);hi=np.maximum(flat[:,:-1],flat[:,1:])
    gap=np.maximum(0,np.maximum(lo[:,i]-hi[:,j],lo[:,j]-hi[:,i]))
    separated=np.sqrt((gap*gap).sum(-1))>=2*float(cable_radius)-tolerance+1e-9
    near=~separated.all(axis=1)
    ok=np.ones(len(flat),bool)
    if near.any():
        ok[near]=minimum_self_clearance(flat[near],cable_radius)>=-tolerance
    return ok.reshape(lead)


def crossing_window_pairs(n_points,spec):
    """Mask over ``np.triu_indices(n_points-1, k=2)``: one segment in each declared branch.

    Segment windows use exactly the indexing of ``self_crossing_geometry``.
    """
    count=n_points-1;i,j=np.triu_indices(count,k=2)
    if spec is None or not len(i):return np.zeros(len(i),bool)
    def window(interval):
        lo=max(0,int(np.floor(interval[0]*(n_points-1))));hi=min(n_points-1,int(np.ceil(interval[1]*(n_points-1))))
        return np.isin(np.arange(count),np.arange(lo,hi))
    over,under=window(spec['over_branch_arc_range']),window(spec['under_branch_arc_range'])
    return (over[i]&under[j])|(under[i]&over[j])


def _segment_pairs(p,i,j):
    """Per-pair distances and closest-point parameters; same math as minimum_self_clearance."""
    a=p[...,i,:];b=p[...,j,:];u=p[...,i+1,:]-a;v=p[...,j+1,:]-b
    w=a-b
    aa=(u*u).sum(-1);bb=(u*v).sum(-1);cc=(v*v).sum(-1)
    dd=(u*w).sum(-1);ee=(v*w).sum(-1);den=aa*cc-bb*bb
    s=(bb*ee-cc*dd)/np.where(den>1e-20,den,1.)
    t=(aa*ee-bb*dd)/np.where(den>1e-20,den,1.)
    interior=(den>1e-20)&(s>=0)&(s<=1)&(t>=0)&(t<=1)
    distance=np.where(interior,np.linalg.norm(w+s[...,None]*u-t[...,None]*v,axis=-1),np.inf)
    s=np.where(interior,s,0.);t=np.where(interior,t,0.)
    def endpoint(point,origin,direction):
        fraction=np.clip(((point-origin)*direction).sum(-1)/np.maximum((direction*direction).sum(-1),1e-30),0,1)
        return np.linalg.norm(point-origin-fraction[...,None]*direction,axis=-1),fraction
    zero=np.zeros_like(aa);one=np.ones_like(aa)
    for (value,f),(fs,ft) in ((endpoint(a,b,v),(zero,None)),(endpoint(a+u,b,v),(one,None)),
                              (endpoint(b,a,u),(None,zero)),(endpoint(b+v,a,u),(None,one))):
        better=value<distance;distance=np.minimum(distance,value)
        s=np.where(better,f if fs is None else fs,s);t=np.where(better,f if ft is None else ft,t)
    return distance,a+s[...,None]*u,b+t[...,None]*v


def self_clearance_split(points,cable_radius,window_mask,spec):
    """Self-clearance split into declared crossing-window pairs and all other pairs.

    Returns ``(clear_other, clear_window, over_above)`` with shape ``points.shape[:-2]``.
    ``min(clear_other, clear_window)`` equals ``minimum_self_clearance`` wherever any
    nonadjacent pair's bounding boxes are closer than one hose diameter (the
    ``self_clearance_ok`` prefilter); otherwise both are box-separation lower bounds
    that are nonnegative, so every forecast tolerance decision is unchanged.
    ``over_above``: at the closest approach of the worst window pair, the point on the
    declared over-branch segment lies above the point on the under-branch segment.
    With no window pairs, ``clear_window`` is +inf and ``over_above`` is True.
    """
    p=np.asarray(points,float);lead=p.shape[:-2]
    flat=p.reshape(-1,p.shape[-2],3);n=flat.shape[1];count=n-1
    i,j=np.triu_indices(count,k=2);mask=np.asarray(window_mask,bool)
    other=np.full(len(flat),np.inf);window=np.full(len(flat),np.inf);above=np.ones(len(flat),bool)
    if not len(i):return other.reshape(lead),window.reshape(lead),above.reshape(lead)
    if mask.shape!=i.shape:raise ValueError('Window mask must index np.triu_indices(n-1, k=2)')
    lo=np.minimum(flat[:,:-1],flat[:,1:]);hi=np.maximum(flat[:,:-1],flat[:,1:])
    gap=np.maximum(0,np.maximum(lo[:,i]-hi[:,j],lo[:,j]-hi[:,i]))
    bound=np.sqrt((gap*gap).sum(-1))-2*float(cable_radius)
    near=(bound<1e-9).any(axis=1)
    rest=~mask
    if rest.any():other=bound[:,rest].min(axis=1)
    if mask.any():window=bound[:,mask].min(axis=1)
    if near.any():
        distance,on_i,on_j=_segment_pairs(flat[near],i,j)
        distance=distance-2*float(cable_radius)
        if rest.any():other[near]=distance[:,rest].min(axis=1)
        if mask.any():
            wd=distance[:,mask];worst=wd.argmin(axis=1);rows=np.arange(len(wd))
            window[near]=wd[rows,worst]
            n_over=lambda k:(k>=max(0,int(np.floor(spec['over_branch_arc_range'][0]*(n-1)))))&(k<min(n-1,int(np.ceil(spec['over_branch_arc_range'][1]*(n-1)))))
            wi=i[mask][worst];zi=on_i[:,mask][rows,worst,2];zj=on_j[:,mask][rows,worst,2]
            above[near]=np.where(n_over(wi),zi>zj,zj>zi)
    return other.reshape(lead),window.reshape(lead),above.reshape(lead)
