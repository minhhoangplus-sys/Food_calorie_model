# Same as analyze.py, but a lower-confidence 2nd box of the SAME food in one photo counts as a duplicate
# (the app gives such ghost boxes 0 g and never flags them), so it is left out.
import csv, json
from collections import defaultdict
exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__),'analyze.py')).read().split("sets=[")[0])
best={}
for r in rows:
    if r['conf']:
        k=(r['set'],r['image'],r['food']); best[k]=max(best.get(k,0),float(r['conf']))
rows=[r for r in rows if not r['conf'] or float(r['conf'])==best[(r['set'],r['image'],r['food'])]]
for s in ['hold40','vfnval','phone33','fit230']:
    b=[r for r in rows if r['set']==s and r['conf']]
    imgs={r['image'] for r in rows if r['set']==s}
    R=[r for r in b if r['right']=='1']; W=[r for r in b if r['right']=='0']
    print(f"\n== {s}: {len(imgs)} images, {len(b)} food items, right {len(R)}, wrong {len(W)}")
    for c in [0.3,0.4,0.5,0.6,0.7]:
        cw=sum(float(r['conf'])<c for r in W); cr=sum(float(r['conf'])<c for r in R)
        fi={r['image'] for r in b if float(r['conf'])<c}
        print(f"{c:.1f} | caught {cw}/{len(W)} ({100*cw/max(1,len(W)):.0f}%) | right flagged {cr}/{len(R)} ({100*cr/max(1,len(R)):.0f}%) | photos flagged {len(fi)}/{len(imgs)} ({100*len(fi)/len(imgs):.0f}%)")
