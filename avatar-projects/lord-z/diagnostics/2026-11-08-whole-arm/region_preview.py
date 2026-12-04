"""Offline preview of the E3 pose-test regions (NOT Blender; matplotlib render of the same scene.npz data in Unity coordinates). No target is computed here."""
import numpy as np, json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import e3_predict as E, e3_pose_test as PT
mod, cap, P, G, gtri, band, code, edr, J, ax = PT.setup()
ed = np.isin(mod.rep, edr) & (code >= 2) & (code <= 3); code = np.where((code >= 2) & (code <= 3) & ~ed, 1, code)
REG = {3: (1.0, 0.45, 0.05), 2: (1.0, 0.9, 0.2), 1: (0.1, 0.8, 0.9), 4: (0.9, 0.1, 0.15), 5: (0.2, 0.75, 0.3)}
vcol = np.tile(np.array((0.62, 0.52, 0.80)), (cap.n, 1))
for k, c in REG.items(): vcol[code == k] = c
def draw(a, view, garments):
    M = np.array(cap.rows[PT.POSE]['renders_world_to_clip']['%s_%s.png' % (PT.POSE, view)], float).reshape(4, 4)
    eye = np.linalg.inv(M) @ np.array([0, 0, -1.0, 1.0]); eye = eye[:3] / eye[3]; L = np.array([0.35, 0.6, 0.7]); L /= np.linalg.norm(L)
    polys, cols, dep = [], [], []
    for pts, tri, vc in ((P, cap.tri, vcol), (G, gtri, None)):
        if vc is None and not garments: continue
        H = np.c_[pts, np.ones(len(pts))] @ M.T; ndc = H[:, :3] / H[:, 3:4]
        t = tri[(np.abs(ndc[tri][:, :, :2]) < 1.4).all(axis=(1, 2)) & (H[tri][:, :, 3] > 0).all(axis=1)]
        n, _ = E.AS._normals(pts, t)
        if vc is not None:
            f = np.einsum('ij,ij->i', n, pts[t].mean(axis=1) - eye) < 0; t, n = t[f], n[f]
        sh = 0.35 + 0.65 * np.clip(np.abs(n @ L), 0, 1)
        c = sh[:, None] * (vc[t].mean(axis=1) if vc is not None else np.array((0.85, 0.65, 0.15)))
        polys.append(ndc[t][:, :, :2]); cols.append(c); dep.append(ndc[t][:, :, 2].mean(axis=1))
    polys = np.concatenate(polys); cols = np.concatenate(cols); o = np.argsort(-np.concatenate(dep))
    a.add_collection(PolyCollection(polys[o], facecolors=cols[o], edgecolors=cols[o], linewidths=0.2)); a.set_xlim(-1, 1); a.set_ylim(-1, 1); a.set_xticks([]); a.set_yticks([])
views = ('shoulderL_back34', 'shoulderL_under', 'shoulderL_front34')
fig, axs = plt.subplots(2, 3, figsize=(18, 10.5), dpi=100)
for i, g in enumerate((True, False)):
    for k, v in enumerate(views):
        draw(axs[i, k], v, g); axs[i, k].set_title('%s | %s | %s' % (PT.POSE, v, 'armband and garments shown' if g else 'garments hidden: skin beneath the armband visible'), fontsize=9)
fig.suptitle('DIAGNOSTIC  lord-z-ship-z4m  fbx 494a7e03ac2f  capture arm-motion-t1  Left lateral 60 as built (Unity BakeMesh), NO TARGET APPLIED.  OFFLINE render, not Blender.\n'
             'ORANGE editable web core (137)   YELLOW editable falloff, 2 rings (174)   CYAN fixed boundary ring   RED fixed: skin beneath the armband   GREEN fixed: upper-arm skin   PURPLE: everything else (fixed)', fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94)); out = PT.OUT / 'regions_before_target_OFFLINE.png'; fig.savefig(out); print(out, E.sha(out))
