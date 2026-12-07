"""Analytic TE/TM plane pulse, frozen surface geometry and early-window bounds."""
import math
import numpy as np

from common import GPU_RUNTIME_RESERVE_GIB, GPU_SCRATCH_GIB, HERE, QualityFailure
from native_replay import cartesian


class PlanePulse:
    def __init__(self,cfg):
        bounds = np.array(cfg['source5_spec']['physical_surface_bounds']).reshape(3,2)
        self.lo,self.hi = bounds.T
        self.origin = (self.lo+self.hi)/2
        self.origin[0] = self.lo[0]
        theta = math.radians(cfg['oblique_deg'])
        self.ki = np.array([math.cos(theta),math.sin(theta),0.])
        self.kr = self.ki*np.array([-1.,1.,1.])
        te,tm = np.array([0.,0.,1.]),np.array([-self.ki[1],self.ki[0],0.])
        self.Ei = np.asarray(cfg['E_weights_TE_TM'])@np.stack((te,tm))
        self.Er = self.Ei*np.array([1.,-1.,-1.])
        self.Bi,self.Br = np.cross(self.ki,self.Ei),np.cross(self.kr,self.Er)
        self.onset,self.duration = cfg['pulse_center_front_onset'],cfg['duration']

    def first_hit(self,points,reflected=False):
        direction = self.kr if reflected else self.ki
        return self.onset+np.einsum('...i,i->...',points-self.origin,direction)

    def fields(self,points,time,reflected=False):
        u = (np.asarray(time)[...,None]-self.first_hit(points,reflected))/self.duration
        envelope = np.sin(np.pi*np.clip(u,0.,1.))**4
        envelope[(u<=0)|(u>=1)] = 0.
        E,B = (self.Er,self.Br) if reflected else (self.Ei,self.Bi)
        return envelope[...,None]*np.r_[E,B]

    def exact_surface(self,points,normals,time):
        total = self.fields(points,time)+self.fields(points,time,True)
        sigma = np.sum(total[...,:3]*normals,axis=-1)
        K = np.cross(normals,total[...,3:])
        return np.concatenate((sigma[...,None],K),axis=-1)


def archived_geometry(cfg):
    with np.load(HERE/'evidence/BB_GEOMETRY.npz',allow_pickle=False) as a:
        data = {k:a[k] for k in ('xyz','normal','area','face_shapes','face_offsets','patch')}
    points = np.load(HERE/'evidence/BD_NEAR_POINTS.npy',allow_pickle=False)
    spacing = .02
    obs = {'shape':[1,3,3],'spacing':[spacing]*3,'left_boundary':(points.min(0)-spacing/2).tolist()}
    np.testing.assert_allclose(cartesian(obs),points,rtol=0,atol=2e-14)
    bounds = np.asarray(cfg['source5_spec']['physical_surface_bounds']).reshape(3,2)
    np.testing.assert_allclose(np.stack((data['xyz'].min(0),data['xyz'].max(0)),axis=1),
                               bounds,rtol=0,atol=2e-14)
    if (data['xyz'].shape != (169510,3) or points.shape != (9,3) or
            data['patch'].shape != (9,) or np.any(data['patch']>=data['face_offsets'][1])):
        raise QualityFailure('Unexpected archived B2 geometry/observation layout')
    return data,points,obs


def earliest_from_nodes(coords,launch_times,targets):
    return np.array([np.min(launch_times+np.linalg.norm(coords-p,axis=1)) for p in targets])


def mirrored_history_lower_bound(pulse,coords,axis,interface):
    """Bound launch from every point of the solid box to q via a CPML interface.

    Unfold reflection into |q_mirror-p|. For every unit u,
    |q_mirror-p| >= u·(q_mirror-p); minimize the resulting linear form in p.
    Each direction is valid on its own, so the maximum is a valid lower bound.
    """
    mirrored = coords.copy()
    mirrored[:,axis] = 2*interface-coords[:,axis]

    def bound(u):
        v = pulse.ki-u
        corner = np.where(v>=0,pulse.lo,pulse.hi)
        return (pulse.onset+np.einsum('...i,...i->...',u,mirrored-pulse.origin)
                +np.einsum('...i,...i->...',v,corner-pulse.origin))

    direction = pulse.ki.copy()
    direction[axis] *= -1.
    lower = bound(direction)
    for distance in (0.,.09,.16,.3,.5,.8,1.2,2.):
        p = np.clip(mirrored-distance*pulse.ki,pulse.lo,pulse.hi)
        u = mirrored-p
        u /= np.linalg.norm(u,axis=1,keepdims=True)
        lower = np.maximum(lower,bound(u))
    return lower


def bracket_window(onsets,duration,dt):
    return (math.floor(float(min(onsets))/dt)-2,
            math.ceil(float(max(onsets)+duration)/dt)+1)


def plan(cfg,geometry,points):
    pulse = PlanePulse(cfg)
    xyz,patch = geometry['xyz'],geometry['xyz'][geometry['patch']]
    dt,h = cfg['local_dt'],cfg['h']
    tf = cfg['TF']
    surface = bracket_window(pulse.first_hit(patch,True),pulse.duration,dt)
    scatter = bracket_window(pulse.first_hit(points,True),pulse.duration,dt)
    early = pulse.first_hit(xyz)
    if early.min() <= dt or tf!=4 or not math.isclose(dt,cfg['cfl']*h/math.sqrt(3),abs_tol=2e-15,rel_tol=0):
        raise QualityFailure('Invalid initial support, local dt or TF4')
    # Convex arrival time on the infinite front face. An interior specular first
    # arrival makes the front perimeter bound the omitted exterior part of the plane.
    targets = np.vstack((patch,points))
    specular = targets[:,1:].copy()
    specular[:,0] -= (pulse.lo[0]-targets[:,0])*pulse.ki[1]/pulse.ki[0]
    if np.any(specular<=pulse.lo[1:]) or np.any(specular>=pulse.hi[1:]):
        raise QualityFailure('Specular precursor ray meets the front face outside its perimeter')
    # The arrival function is 2-Lipschitz on each face. The nearest-node
    # covering radius on a face is h/sqrt(2), giving sqrt(2)*h allowance.
    mesh_bound = math.sqrt(2)*h
    numerical_guard = 2*math.sqrt(3)*h
    margin = mesh_bound+numerical_guard
    offset = int(geometry['face_offsets'][1])
    nonfront = earliest_from_nodes(xyz[offset:],early[offset:],targets)-margin

    # Take inner-most staggered interface (half-cell toward the PEC).
    guard_distance = (cfg['guard_cells']-.5)*h
    cpml = []
    for face in range(6):
        axis = face//2
        interface = (pulse.hi[axis]+guard_distance if face%2
                     else pulse.lo[axis]-guard_distance)
        bound = mirrored_history_lower_bound(pulse,xyz,axis,interface)
        # For a patch point use the same q=p_surface directly. For Jefimenko
        # observer, add distance from any affected surface q to the observer.
        cpml.append(np.r_[bound[geometry['patch']],earliest_from_nodes(xyz,bound,points)]-margin)
    cpml = np.asarray(cpml)
    cap = np.minimum(nonfront,cpml.min(axis=0))
    stops = np.repeat([surface[1]*dt,scatter[1]*dt],[len(patch),len(points)])
    if np.any(stops>=cap):
        raise QualityFailure('At least one point has no full pulse before the geometric bound')
    # Mapper boundary nodes lie on or behind the physical front plane.
    dmin = pulse.lo[0]-float(np.max(points[:,0]))
    fine_dt = dt/tf
    upper = math.floor((scatter[1]*dt-dmin+2e-14)/fine_dt)+1
    final = max(surface[1],(upper+tf-1)//tf)
    slots = final*tf+1
    intended_shape = np.asarray(cfg['source5_spec']['shape'])
    local_shape = intended_shape+2*(cfg['pml_cells']+cfg['guard_cells'])
    history_gib = int(np.prod(intended_shape))*4*8*slots/2**30
    return {'surface_steps':list(surface),'scatter_steps':list(scatter),
            'surface_window':(np.asarray(surface)*dt).tolist(),
            'scatter_window':(np.asarray(scatter)*dt).tolist(),'local_advances':final+2,
            'last_finalized_index':final,'fine_history_slots':slots,'max_native_read_slot':upper,
            'observer_to_front_min':dmin,'first_incident_surface_hit':early.min(),
            'surface_sites':len(xyz),'local_shape':local_shape.tolist(),
            'surface_front_patch_count':len(patch),'observers':len(points),
            'per_target_last_time':stops,'geometric_safe_limit_per_target':cap,
            'nonfront_or_omitted_plane_lower_bound_per_target':nonfront,
            'via_CPML_lower_bound_by_interface_then_target':cpml,
            'absolute_min_clearance':float(np.min(cap-stops)),
            'nearest_node_Lipschitz_allowance':mesh_bound,'discrete_guard_allowance':numerical_guard,
            'CPML_interface_distance_used':guard_distance,
            'history_GiB':history_gib,
            'startup_GPU_free_GiB':max(32.,history_gib+GPU_SCRATCH_GIB+GPU_RUNTIME_RESERVE_GIB),
            'startup_host_available_GiB':32.,'startup_disk_free_GiB':2.,
            'scope':'continuous travel-time bounds and declared guard; no theorem of discrete zero'}


def analytic_controls(cfg,geometry,points,study):
    pulse = PlanePulse(cfg)
    patch = geometry['xyz'][geometry['patch']]
    normals = geometry['normal'][geometry['patch']]
    exact_time = pulse.onset+pulse.duration/2
    both = pulse.fields(patch,exact_time)+pulse.fields(patch,exact_time,True)
    E = both[...,:3]
    B = both[...,3:]
    tangent_E = E-np.sum(E*normals,axis=-1,keepdims=True)*normals
    max_bc = max(np.max(abs(tangent_E)),np.max(abs(np.sum(B*normals,axis=-1))))
    lo,hi = study['scatter_steps']
    times = np.arange(lo,hi+1)*cfg['local_dt']
    amplitudes = np.linalg.norm(pulse.fields(points,times,True),axis=(0,1))
    if max_bc>1e-13 or np.any(amplitudes<=1e-8) or not np.any(abs(np.sum(E*normals,axis=-1))>1e-3):
        raise QualityFailure('Analytic reference PEC trace or excitation checks failed')
    return {'ideal_PEC_E_tangent_B_normal_abs_max':float(max_bc),
            'six_reflected_reference_L2':amplitudes,'incident_direction':pulse.ki,
            'reflected_direction':pulse.kr,'incident_E_peak':pulse.Ei,'reflected_E_peak':pulse.Er}
