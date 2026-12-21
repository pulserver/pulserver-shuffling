import json,shutil,zipfile
from pathlib import Path
R=Path('rx')
P=Path('/mnt/data')
P.mkdir(exist_ok=True,parents=True)
def load(p):return json.loads((R/(p+'.json')).read_text())
p=Path('RECEIVE.md')
s=p.read_text().split('## Reconstruction results')[0].rstrip()
s+="""

## Reconstruction results

Magnitude errors are full-volume relative L₂ against the independently modeled shot mean or its coefficient projection. Series error pools the norms over all 256 times. The change rows compare the two reconstructions directly, using the same denominator. The two absolute errors cannot be subtracted to obtain this paired change.

| Array | Maps | c₁ | c₂ | c₃ | 30 ms | 130 ms | 302 ms | 579 ms | All echoes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for n in (16,32):
 for name,k in [('Known','true_score40'),('NLINV','fit_score40'),('Change','delta')]:
    a=load(f'{n}_8_0_'+k)
    s+=f'| {n} → 8 | {name} | '+' | '.join(f'{a[key]:.2f}%' if key in a else '—' for key in ['c1','c2','c3','e1','e24','e64','e128','series'])+' |\n'
s+="""
The third coefficient has only 1.77% of the reference series norm. Its relative error is large enough that quantitative use is unjustified. The known-map controls show that replacing NLINV alone cannot resolve the current recovery problem. Run iteration and step-size studies with the known trajectory before extending to blind PSF estimation. Compare ranks two and three and 8 versus 12 compressed channels. Keep a separate calibration-only control, then test seeded noise in imaging and calibration together.

All four comparison arms and the smaller-step ideal control ran on CPU. The archive includes the convergence snapshots in rx/history.csv, orthogonal complex planes, GRE calibration, figures and scripts. See BENCHMARK.md for reproduction and A40.md for a suggested GPU session. GPU and physical scanner performance are unmeasured.
"""
p.write_text(s)
files=[*Path().glob('*_rx.py'),*map(Path,['receive.py','rx_controls.py','rx_cpu.cpp','replay_rx.sh','RECEIVE.md','BENCHMARK.md','A40.md','volume.py','llr_solver.py','native_prior.py','llr.py','recovery.py','paired_csf.py'])]
files+=[Path('results')/k for k in ('carry3_24.npz','llr_16.npz','signals.npz','basis.npy','aligned.npz','train2.npz','protocol.json')]
for pat in ['*.json','*.csv','*planes.npz','local_power*.npz','BrainWeb-*.png','Q*.npy','low*.npy','gre*.npy']:
 files.extend(R.glob(pat))
with zipfile.ZipFile(P/'BrainWeb-Wave-receive.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f)
for k in ('coefficients','contrasts'):
 f=R/f'BrainWeb-32ch-fit-{k}.png'
 shutil.copyfile(f,P/f.name)
shutil.copyfile('A40.md',P/'A40.md')
print(s.split('## Reconstruction results')[1][:840])
