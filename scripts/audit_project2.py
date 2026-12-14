"""Check the evidence tables used by the Project 2 report, without training."""
import csv
from pathlib import Path
from statistics import mean, median
from math import isclose

R = Path('reports')
D = R/'efficient_decoder'
F = R/'final'


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def same(a,b):
    assert isclose(float(a),float(b),rel_tol=2e-6,abs_tol=2e-8),(a,b)


def audit():
    v1 = [r for p in sorted((R/'formal').glob('*.csv')) for r in rows(p)]
    p1 = rows(R/'v2_phase1/new_fits.csv')
    p2 = rows(R/'v2_phase2/matched_results.csv')
    ids = [r['id'] for r in v1+p1+[r for r in p2 if r['seed']!='4540']]
    assert len(v1)==74 and len(p1)==9 and len(p2)==36
    assert len(ids)==len(set(ids))==107
    assert all(float(r['chamfer'])>0 for r in v1)
    assert all(r['mae'] for r in p1 if r['model']!='efficient_exact')
    meshes = sorted({r['mesh'] for r in v1})
    assert len(meshes)==12
    for r in p2:
        if r['seed']=='4540':
            old, = [t for t in v1 if t['id']==r['id']]
            same(old['mae'],r['mae'])
    print('107 original matrix IDs. 74 formal + 9 follow-ups + 24 sampling repeats.')
    def val(m,model,k='32',method='fps'):
        r, = [t for t in v1 if (t['mesh'],t['model'],t['k'],t['sampling'])==(m,model,k,method)]
        return float(r['mae'])
    for prefix in ('thingi','shapenet',''):
        panel=[m for m in meshes if m.startswith(prefix)]
        v=[[val(m,'pe','0','none'),val(m,'ordinary'),val(m,'modulated',method='random'),
            val(m,'modulated'),val(m,'modulated',method='curvature')] for m in panel]
        print(prefix or 'All','PE ordinary random FPS weighted',*[round(mean(c),7) for c in zip(*v)],
              'weighted wins vs random/FPS',sum(a[4]<a[2] for a in v),sum(a[4]<a[3] for a in v))
    exact=rows(F/'exact_controls.csv')
    assert len(exact)==6
    for r in exact:
        if r['model']!='efficient_exact':
            same(r['evaluation_mae'],val(r['mesh'],r['model']))
        else:
            assert float(r['evaluation_mae'])>0 and float(r['chamfer'])>0
    sweep=rows(R/'m2_k/comparison.csv')
    for m in ('thingi-40443','shapenet-chair'):
        for k in ('16','32','64','128'):
            t,=[r for r in sweep if r['mesh']==m and r['k']==k]
            print(m,k,*[round(val(m,j,k),6) for j in ('modulated','efficient')],round(float(t['m2_mae']),6))
    seed=D/'seeds'
    pairs=rows(seed/'pairs.csv')
    assert {(r['mesh'],r['seed']) for r in pairs}=={(m,str(s)) for m in meshes for s in range(4540,4543)}
    assert len(pairs)==36 and len(rows(seed/'models.csv'))==108
    for r in rows(seed/'summary.csv'):
        g,metric=r['group'],r['metric']
        group=[t for t in pairs if g in ('all',t['seed']) or (g=='repeats' and t['seed']!='4540')
               or (g=='post_freeze' and t['stage']!='screen')]
        assert len(group)==int(r['count'])
        for key in ('m2','pe','decoder'):
            same(mean(float(t[key+'_'+metric]) for t in group),r[key])
        for key in ('pe','m2'):
            same(100*(1-float(r['decoder'])/float(r[key])),r['gain_pct_vs_'+key])
        if g=='all':
            print(metric,'M2 gain vs refit',round(100*(1-float(r['m2'])/float(r['pe'])),3))
    for prefix in ('thingi','shapenet'):
        print(prefix,'PE M2 decoder',*[round(mean(float(r[name+'_mae']) for r in pairs if r['mesh'].startswith(prefix)),7)
                                         for name in ('pe','m2','decoder')])
    blocks=rows(D/'latency_k/blocks.csv')
    assert len(blocks)==924
    for r in rows(D/'latency_k/summary.csv'):
        for n in ('1','128','8192','0'):
            for model in (['build'] if n=='0' else ['M2','cached']):
                cells=[]
                for m in ('thingi-40443','shapenet-chair'):
                    cell=[float(b['ms']) for b in blocks if (b['mesh'],b['k'],b['queries'],b['model'])==(m,r['k'],n,model)]
                    assert len(cell)==11
                    cells.append(median(cell))
                same(mean(cells),r['build_ms' if n=='0' else model+'_'+n+'_ms'])
    print('Paired and timing summaries verified.')


if __name__=='__main__':
    audit()
