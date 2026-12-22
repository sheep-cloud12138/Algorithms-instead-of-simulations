"""Reproduce the 627-point scaling fit from the two public archives."""

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "论文"
PAIRS = ROOT / "data_public" / "pairs600_fixedp.npz"
ANCHORS = ROOT / "data_public" / "eps0_anchors_raw.npz"
CH = ['ux','uy','theta','p']
z = np.load(PAIRS, allow_pickle=True)
X = z['X'].astype(np.float64); Y = z['Y'].astype(np.float64); meta = json.loads(str(z['meta']))
N = len(meta); eps = np.array([m['eps'] for m in meta]); Ra = np.array([m['Ra'] for m in meta])
D = Y - X
R = np.stack([np.linalg.norm(D[:,c].reshape(N,-1),axis=1)/np.linalg.norm(Y[:,c].reshape(N,-1),axis=1) for c in range(4)],1)

anchors = np.load(ANCHORS, allow_pickle=False)
anchor_eps = anchors["eps"].astype(np.float64)
anchor_ra = anchors["Ra"].astype(np.float64)
anchor_r = anchors["R"].astype(np.float64)
Eall = np.concatenate([eps, anchor_eps])
Rall = np.vstack([R, anchor_r])
print(
    "600 组随机壁面 + %d 组 eps→0 核验点"
    "（ε=0.02/0.05/0.10，Ra=1e3/1e4/1e5）" % len(anchor_eps)
)
out = {}
print('\n%-7s %-34s %-34s' % ('通道','600 组线性 R=aε+b','600 组二次 R=aε+cε²+b'))
for k,c in enumerate(CH):
    y = R[:,k]
    a1,b1 = np.polyfit(eps,y,1); r1 = y-(a1*eps+b1)
    r2_1 = 1-(r1**2).sum()/((y-y.mean())**2).sum()
    A2 = np.column_stack([eps,eps**2,np.ones_like(eps)]); c2,*_ = np.linalg.lstsq(A2,y,rcond=None)
    r2_2 = 1-((y-A2@c2)**2).sum()/((y-y.mean())**2).sum()
    print('%-7s a=%.4f b=%+.4f R²=%.3f        a=%.4f c=%+.4f b=%+.4f R²=%.3f' %
          (c, a1, b1, r2_1, c2[0], c2[1], c2[2], r2_2))
    out[c] = dict(lin=[float(a1),float(b1),float(r2_1)], quad=[float(v) for v in c2]+[float(r2_2)])

print('\n%-7s %-30s %-30s' % ('通道','仅 600 组幂律 R=Aε^p','含 ε→0 点（627 组）幂律'))
for k,c in enumerate(CH):
    y6 = R[:,k]; ya = Rall[:,k]
    for tag,(e,r) in [('600',(eps,y6)),('627',(Eall,ya))]:
        p,i0,rv,pv,se = stats.linregress(np.log(e),np.log(r))
        if tag=='600': s6 = ('p=%.3f±%.3f A=%.4f R²=%.3f'%(p,se,np.exp(i0),rv**2))
        else: sa = ('p=%.3f±%.3f A=%.4f R²=%.3f'%(p,se,np.exp(i0),rv**2)); out[c]['power']=[float(p),float(se),float(np.exp(i0)),float(rv**2)]
    print('%-7s %-30s %-30s' % (c, s6, sa))

print('\n=== 近零核验：只用 ε≤0.5 的点（600 组 + eps→0 点）线性拟合 ===')
for k,c in enumerate(CH):
    m = Eall<=0.5; y = Rall[m,k]; e = Eall[m]
    a,b = np.polyfit(e,y,1)
    Xd = np.column_stack([e, np.ones_like(e)])
    s2 = ((y - Xd @ np.array([a, b]))**2).sum() / (m.sum()-2)
    se_b = float(np.sqrt(s2 * np.linalg.inv(Xd.T @ Xd)[1, 1]))   # 截距的标准误（不是残差 RMS）
    print('  %-7s n=%3d  a=%.4f  b=%+.5f  (R(0)=0 的偏离 %.2f sigma)' % (c,m.sum(),a,b,abs(b)/se_b))
    out[c]['near_zero'] = dict(n=int(m.sum()), a=float(a), b=float(b), b_se=se_b,
                                b_sigma=float(abs(b)/se_b), residual_rms=float(np.sqrt(s2)))
output = PAPER / "eps_law_reproduction.json"
output.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\nsaved {output}")
