"""Common bimanual path constraints for simulation routing."""
import numpy as np

def project_waypoint_pair(centerline,node0,node1,d0,d1):
    """Project every cumulative waypoint, then recover incremental commands.

    The separation constraint is convex in the pair of gripper positions, so
    linear interpolation between feasible waypoint endpoints also respects it.
    Checking only the final displacement leaves earlier overextension unchecked.
    """
    d0=np.asarray(d0,dtype=np.float64).reshape(-1,3)
    d1=np.asarray(d1,dtype=np.float64).reshape(-1,3)
    if d0.shape!=d1.shape:raise ValueError('Gripper waypoint shapes differ')
    cumulative0=d0.cumsum(axis=0);cumulative1=d1.cumsum(axis=0)
    cable=np.asarray(centerline,np.float64)
    arcs=np.r_[0,np.linalg.norm(np.diff(cable,axis=0),axis=-1).cumsum()]
    available=abs(arcs[node0]-arcs[node1])*.98
    separation=cable[node0]-cable[node1]
    distance=float(np.linalg.norm(separation));limit=max(available,distance)
    if available<=1e-9:return np.zeros_like(d0,np.float32),np.zeros_like(d1,np.float32)
    for i in range(len(d0)):
        p0,p1=cumulative0[i],cumulative1[i]
        if np.linalg.norm(separation+p0-p1)>limit:
            magnitude_in=max(float(np.linalg.norm(p0)),float(np.linalg.norm(p1)))
            common=.5*(p0+p1);half=.5*(p0-p1)
            if distance>1e-9:
                direction=separation/distance
                if half@direction>0:half=half-2*(half@direction)*direction
            # Solve the separation quadratic analytically and round the root down
            # to a multiple of 2**-24, so the projected pair stays on the feasible
            # side (the result of a 24-step bisection).
            delta=2*half;a=float(delta@delta);b=float(2*(separation@delta))
            c=float(separation@separation-limit*limit)
            if a<=1e-30:root=1.
            else:
                discriminant=np.sqrt(max(0.,b*b-4*a*c))
                root=(-2*c/(b+discriminant) if b>0 and b+discriminant>0
                      else (-b+discriminant)/(2*a))
            scale=max(0.,min(2**24-1,np.floor(root*2**24)))/(2**24)
            p0,p1=common+scale*half,common-scale*half
            magnitude_out=max(float(np.linalg.norm(p0)),float(np.linalg.norm(p1)))
            if magnitude_out>magnitude_in>0:
                p0,p1=p0*(magnitude_in/magnitude_out),p1*(magnitude_in/magnitude_out)
        # Store each projected endpoint in float32.
        cumulative0[i]=np.asarray(p0,np.float32);cumulative1[i]=np.asarray(p1,np.float32)
    return (np.diff(np.vstack([np.zeros(3),cumulative0]),axis=0).astype(np.float32),
            np.diff(np.vstack([np.zeros(3),cumulative1]),axis=0).astype(np.float32))
