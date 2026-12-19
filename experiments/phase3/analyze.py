import csv, json
R='/home/tuan/code/group project/Food_calorie_model/reports/phase3/'
from collections import defaultdict
rows=[r for r in csv.DictReader(open(R+'conf_boxes.csv'))]
# add friend's phone photos
raw=json.load(open(R+'real_raw.json'))
truth={r['photo']:r['food'] for r in csv.DictReader(open(R+'real_results.csv'))}
for p,v in raw.items():
    t=truth[p]; tf={'carrot','broccoli'} if t=='carrot_broccoli' else {t}
    if not v['A1']['items']: rows.append(dict(set='phone33',image=p,food='',conf='',right='',kind='no_box'))
    for it in v['A1']['items']:
        ok=it['food_name'] in tf
        rows.append(dict(set='phone33',image=p,food=it['food_name'],conf=str(it['confidence']),right=str(int(ok)),kind='right' if ok else 'wrong'))
sets=['hold40','vfnval','phone33','fit230']
cuts=[0.2,0.3,0.4,0.5,0.6,0.7]
for s in sets:
    b=[r for r in rows if r['set']==s and r['conf']]
    imgs={r['image'] for r in rows if r['set']==s}
    R=[r for r in b if r['right']=='1']; W=[r for r in b if r['right']=='0']
    kinds=defaultdict(int)
    for r in W: kinds[r['kind']]+=1
    print(f"\n== {s}: {len(imgs)} images, {len(b)} boxes, right {len(R)}, wrong {len(W)} {dict(kinds)}")
    print("cut | wrong caught | right flagged (false alarm) | photos with >=1 flag | precision of flag")
    for c in cuts:
        cw=sum(float(r['conf'])<c for r in W); cr=sum(float(r['conf'])<c for r in R)
        fi={r['image'] for r in b if float(r['conf'])<c}
        pr=cw/(cw+cr) if cw+cr else 0
        print(f"{c:.1f} | {cw}/{len(W)} ({100*cw/max(1,len(W)):.0f}%) | {cr}/{len(R)} ({100*cr/max(1,len(R)):.0f}%) | {len(fi)}/{len(imgs)} ({100*len(fi)/len(imgs):.0f}%) | {100*pr:.0f}%")
    # right-rate by conf band
    bands=[(0.15,0.3),(0.3,0.5),(0.5,0.7),(0.7,1.01)]
    print("band: share right  ", "  ".join(f"{a}-{min(c,1)}: {sum(r['right']=='1' for r in b if a<=float(r['conf'])<c)}/{sum(a<=float(r['conf'])<c for r in b)}" for a,c in bands))
