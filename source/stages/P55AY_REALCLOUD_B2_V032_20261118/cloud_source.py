"""V032 source branch with the measured P55AA native-clock query."""
import importlib.util
import sys

from common import *
from clock_model import direct_fields, values_from_raw
from query_model import reduce_values
from native_geometry import native_positions, outside_zero, shapes, slices
from geometry import distance_box, source_box


def checked_cc(cfg):
    path = Path(cfg['paths']['CC']).resolve()
    spec = importlib.util.spec_from_file_location('p55ay_frozen_v032_cc', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if sha(path) != cfg['locked_files'][str(path)]:
        raise ExistingEvidence('Actual V032 deposition source differs')
    return module


def query(cp, kernel, hist, coords, points, tick, dt, h, last_slot=None):
    answer = cp.zeros((21, len(points)), cp.float64)
    counts = cp.zeros((4, 2), cp.int64)
    obs = cp.asarray(points)
    last = tick if last_slot is None else last_slot
    for layout, xyz in enumerate(coords):
        kernel.evaluate[(len(points)*len(xyz)+127)//128, 128](
            hist[layout], xyz, obs, layout, dt, tick*dt, last, tick, h, 3, answer, counts)
    bad = cp.asnumpy(counts)
    if bad.any():
        raise QualityFailure('Unavailable/future native-clock stencil: '+str(bad.tolist()))
    a = cp.asnumpy(answer).T
    summed = np.column_stack((a[:,6:9]+a[:,9:12]+a[:,12:15], a[:,15:18]+a[:,18:21]))
    if not np.isfinite(a).all() or not np.allclose(a[:,:6], summed, rtol=1e-8, atol=1e-10):
        raise QualityFailure('Incoming fields/five-term sum failed')
    return a


def tiny_control(cp, kernel):
    dt, h = .01, .004
    rng = np.random.default_rng(554021)
    xyz = [np.array([[.012,.024,.031],[.025,.029,.043]]) + i*.001 for i in range(4)]
    points = np.array([[.111,.085,.069],[.105,.074,.083]])
    hist = [rng.normal(size=(48,2)) for _ in range(4)]
    for a in hist:
        a[0] = a[-1] = 0.
    errors = []
    for tick in (6, 12, 24, 40):
        actual = query(cp,kernel,[cp.asarray(a) for a in hist],[cp.asarray(x) for x in xyz],points,tick,dt,h)
        expected = direct_fields(hist,xyz,points,dt,tick*dt,h,3,last_slot=tick)
        errors.append(float(np.max(abs(actual-expected))))
        if not np.allclose(actual,expected,rtol=1e-10,atol=1e-12):
            raise QualityFailure('Native-clock CUDA tiny reference mismatch')
    return errors


class CloudSource:
    def __init__(self,cp,cfg,x,v,q,out,resource):
        import clock_kernels
        self.cp, self.cfg, self.kernel, self.out = cp,cfg,clock_kernels,Path(out)
        self.x, self.v, self.q, self.resource = x,v,q,resource
        self.p = cfg['physics']
        self.h, self.dt = self.p['source_h'],self.p['dt']
        self.shift = np.array(self.p['native_embedded_shift'])
        self.grid = {'shape':(280,)*3,'spacing':(self.h,)*3,'left_boundary':(0.,)*3}
        self.last = -1
        self.stream = (self.out/'ALL625_SOURCE_AUDIT.jsonl').open('w',encoding='utf8')
        try:
            self.cc = checked_cc(cfg)
            audit_ns = {'np':np}
            extract(cfg['paths']['AUDIT'],['ContinuityAudit'],audit_ns)
            self.audit = audit_ns['ContinuityAudit'](5e-10,1e-10,64.)
            self.motion = {'np':np}
            self.motion_hash = extract(cfg['paths']['W'],['smoothstep5','smoothstep5_integral',
                'velocity_factor','displacement_factor','prescribed_electron_state'],self.motion)
            self.cols = [slices(cfg)] + [slices(cfg,k) for k in range(3)]
            self.xyz = [cp.asarray(a) for a in native_positions(cfg)]
            self.ions = cp.asarray(x+self.shift)
            self.hist = [cp.zeros((self.p['history_len'],int(np.prod(s))),cp.float64) for s in shapes(cfg)]
            self.base = bank()
            self.saved = []
            self.anchor_checks = []
            self.strict_failed = []
            dump(self.out/'ACTUAL_QUERY_CONTROL.json',{'CUDA_vs_independent_CPU_all21_max_abs':tiny_control(cp,self.kernel)})
        except BaseException:
            self.stream.close()
            raise

    def store(self,k):
        if k != self.last+1 or k>=625:
            raise QualityFailure('Source slot skipped or out of bounds')
        self.resource()
        p,cp = self.p,self.cp
        x,vel,_ = self.motion['prescribed_electron_state'](self.x,self.v,k*self.dt,p['tau'])
        old = self.base['source_rows'][k]
        px,vx = array_sha(x),array_sha(vel)
        if px != old['moving_position_SHA256'] or vx != old['instant_velocity_SHA256']:
            raise ExistingEvidence('Prescribed all-particle position or velocity hash changed')
        cur = cp.asarray(x+self.shift)
        charge = [self.q,-self.q]
        if k == 0:
            arrays = self.cc.deposit_initial_rho_gpu(cp,[cur,self.ions],charge,self.grid,self.dt)
            expected = np.zeros(3)
            diag = None
        else:
            *arrays,diag = self.cc.deposit_step_gpu(cp,[self.previous_pos,self.ions],[cur,self.ions],
                charge,self.grid,self.dt,continuity_prev_rho=self.previous_rho)
            if not all(np.isfinite(v) for v in diag.values()):
                raise QualityFailure('Nonfinite continuity statistic')
            self.audit.update(diag)
            report = self.audit.report()
            if not (report['exact_CIC_face_continuity_pass'] and report['rho_history_roundoff_consistency_pass']):
                dump(self.out/'CONTINUITY_STOP.json',{'slot':k,'interval_diagnostic':diag,'aggregate':report})
                raise QualityFailure('Frozen continuity or rho-history roundoff quality failed')
            if diag['normalized_linf']>1e-8:
                self.strict_failed.append(k-1)
            expected = self.q*(x-self.previous_x).sum(axis=0)/self.dt
        integrated = []
        dig = hashlib.sha256()
        for hh,a,sl in zip(self.hist,arrays,self.cols):
            if not bool(cp.isfinite(a).all()) or not outside_zero(a,sl):
                raise QualityFailure('Nonfinite source or nonzero exterior of fixed-global crop')
            crop = a[sl]
            hh[k] = crop.reshape(-1)
            dig.update(np.ascontiguousarray(cp.asnumpy(crop)).tobytes())
            integrated.append(float(cp.sum(crop).get())*self.h**3)
        if not np.allclose(integrated,np.r_[0.,expected],rtol=5e-10,atol=1e-10):
            raise QualityFailure('Integrated rho/trajectory-displacement current mismatch')
        if k == 0 and any(bool(cp.any(hh[0]!=0)) for hh in self.hist[1:]):
            raise QualityFailure('Initial current must be zero')
        self.previous_x,self.previous_pos,self.previous_rho = x,cur,arrays[0]
        self.last = k
        row = {'slot':k,'particles_per_species':len(x),'position_SHA256':px,'velocity_SHA256':vx,
            'fixed_global_exterior_exact_zero':True,'rho_face_J_crop_SHA256':dig.hexdigest(),
            'integrated_Q_J':integrated,'expected_integrated_Q_J':np.r_[0.,expected],
            'V032_interval_diagnostic':diag}
        self.stream.write(json.dumps(row,default=lambda a:a.tolist())+'\n')
        self.stream.flush()

    def advance(self,n):
        for k in range(self.last+1,n*4+1):
            self.store(k)

    def evaluate(self,points,n):
        if self.last!=n*4:
            raise QualityFailure('Incident query and deposition clocks differ')
        # The trajectory-support certificate excludes every nonzero source
        # stencil newer than this tick, including those geometrically close in
        # the enclosing crop. The kernel also checks every nonzero contribution.
        return query(self.cp,self.kernel,self.hist,self.xyz,points+self.shift,self.last,self.dt,self.h,624)

    def faces(self,points,n):
        lo,hi = source_box(self.cfg)
        gap = distance_box(points,lo,hi)
        active = np.flatnonzero(gap<=n*4*self.dt+1e-12)
        fields = np.zeros((len(points),21))
        for i in range(0,len(active),256):
            self.resource()
            ids = active[i:i+256]
            fields[ids] = self.evaluate(points[ids],n)
        return fields,{'all_required_surface_nodes':len(points),'queried_nodes':len(active),
                      'exact_zero_nodes':len(points)-len(active),'query_batch_max':256}

    def check_A(self,n):
        if n not in self.base['coarse_indices']:
            return
        points = self.base['points']
        a = self.evaluate(points,n)
        self.saved.append(a)
        if n in (60,140,155):
            point = points[13]+self.shift
            expected = np.zeros(21)
            for layout,xyz in enumerate(self.xyz):
                scratch = self.cp.empty((len(xyz),14),self.cp.float64)
                self.kernel.gather_nodes[(len(xyz)+127)//128,128](self.hist[layout],xyz,
                    self.cp.asarray(point),layout,self.dt,self.last*self.dt,624,3,scratch)
                rows = self.cp.asnumpy(scratch)
                if np.any(rows[:,4]<0):
                    raise QualityFailure('Native source anchor stencil unavailable')
                s = rows[rows[:,4]>0]
                vals,ders = values_from_raw(s[:,7],s[:,8],s[:,6],s[:,11],s[:,12],s[:,13],s[:,10],self.dt)
                expected += reduce_values(s[:,:3],s[:,3],vals,ders,None if layout==0 else layout-1,self.h)
            if not np.allclose(a[13],expected,rtol=2e-6,atol=1e-10):
                raise QualityFailure('Independent CPU sum of actual stencil values disagrees')
            self.anchor_checks.append({'coarse_step':n,'observer':13,'max_abs':float(np.max(abs(a[13]-expected)))})

    def finish(self):
        if self.last!=624 or len(self.saved)!=144 or self.audit.report()['samples']!=624:
            raise QualityFailure('V032 source or observation count incomplete')
        if len(self.anchor_checks)!=3 or any(bool(self.cp.any(a[625:]!=0)) for a in self.hist):
            raise QualityFailure('Native-clock full anchor or zero-prehistory control incomplete')
        a = np.asarray(self.saved)
        with np.load(HERE/'evidence/AA_NATIVE_OBSERVERS.npz',allow_pickle=False) as aa:
            if not np.array_equal(aa['points'],self.base['points']) or not np.array_equal(aa['times'],self.base['times']):
                raise ExistingEvidence('P55AA observer registration differs')
            err = np.linalg.norm((a[:,:,:6]-aa['fields']).reshape(-1,6),axis=0)
            scales = np.linalg.norm(aa['fields'].reshape(-1,6),axis=0)
            if np.any(err>2e-6*scales+1e-10*np.sqrt(144*27)):
                raise QualityFailure('New incident does not reproduce P55AA matched V032 field')
            parity = {'max_abs':float(np.max(abs(a[:,:,:6]-aa['fields']))),'L2_by_component':err}
        np.savez_compressed(self.out/'INCIDENT_AND_TERMS.npz',incident=a[:,:,:6],terms=a[:,:,6:],
                            times=self.base['times'],points=self.base['points'])
        dump(self.out/'SOURCE_SCOPE.json',{'all625_slots':True,'all200000_per_species':True,
            'all624_interval_audit':self.audit.report(),'history_subtraction_relative_linf_1e8_failed_intervals':self.strict_failed,
            'strict_history_subtraction_relative_linf_1e8':'FAIL' if self.strict_failed else 'PASS',
            'history_gate_scope':'new V032 history-subtraction diagnostic, separate from P55C Full/Sparse',
            'W_fragment_SHA256':self.motion_hash,'native_clock_mode':3,'all144x27x6_P55AA_parity':parity,
            'three_actual_full_source_cpu_anchors':self.anchor_checks})
