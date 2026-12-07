"""Bind the unified operator, original B2 experiment and immutable archives."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DS = HERE.parent/'P55DS_B2_NATURAL_CLOCK_20261127'
DZ = HERE.parent/'P55DZ_A_FACE_QUADRATURE_20261129'
sys.path.insert(0,str(DS))
import kit


CASE_ID = 'P55EA_REAL_CLOUD_B2_V032_DZ_G4_ALL_NATIVE_FACES_SINGLE_CLOSED_YEE'
OUT = kit.RESULTS/'p55ea_b2_all_face_quadrature'
RESULT_ZIP = 'P55EA_B2_ALL_FACE_QUADRATURE_RESULTS.zip'
EVIDENCE = HERE/'evidence'


def verify_inputs():
    kit.verify_package(HERE)
    pinned = kit.read(HERE/'PARENTS.json')
    kit.verify_package(DS,pinned['DS_manifest_SHA256'])
    kit.verify_package(DZ,pinned['DZ_manifest_SHA256'])
    # The P55DS case locks the original deposit, local capability, mapper and TF4.
    return kit.verify_inputs()


def references():
    av, ay, aligned, bc, steps, hashes = kit.references()
    matched_path = EVIDENCE/'MATCHED_DIRECT_AND_DY_SCATTER.npz'
    surface_path = EVIDENCE/'DY_CENTRAL_SURFACE.npz'
    matched = kit.arrays(matched_path)
    for a,b in ((matched['points'],av['points']),(matched['times'],steps*kit.DT),
                (matched['LW'],av['incident_reference'][steps-12]),
                (matched['aligned_points'],aligned['points']),(matched['aligned_times'],aligned['times'])):
        kit.same(a,b)
    surface = kit.arrays(surface_path)
    kit.same(surface['times'][::2],av['surface_times'][:109])
    kit.same(surface['points'],av['patch_points'])
    shapes = ((matched,'DZ_G4',(91,27,6)),(matched,'DY_incident',(91,27,6)),
              (matched,'DY_scattered',(91,27,6)),(matched,'DY_aligned_scattered',(3,91,9,6)),
              (surface,'sigmaK',(217,9,4)),(surface,'incident',(217,9,6)),(surface,'flux',(217,6)))
    for bank,k,shape in shapes:
        if bank[k].shape!=shape or not np.isfinite(bank[k]).all():
            raise kit.EvidenceError(f'Incomplete sealed B2 evidence {k}')
    for label,target in (('E',.016237715533454797),('B',.023817416685693806)):
        np.testing.assert_allclose(kit.metrics(matched['DZ_G4'],matched['LW'])[label]['relative_L2'],
                                   target,rtol=0,atol=2e-13)
    for path in (matched_path,surface_path,DZ/'MANIFEST.json',DZ/'evidence'/'TRAJECTORY_RECEIPTS.json'):
        hashes[str(path)] = kit.sha(path)
    return av,ay,aligned,bc,steps,hashes


def experiment_key(hashes):
    seed = {'case_id':CASE_ID,'delivery_manifest':kit.sha(HERE/'MANIFEST.json'),'reference_hashes':hashes}
    return hashlib.sha256(json.dumps(seed,sort_keys=True).encode()).hexdigest()
