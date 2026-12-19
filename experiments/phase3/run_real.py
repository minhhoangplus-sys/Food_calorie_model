"""Real-photo test (friend 1, Redmi 14C). Three ways per photo, same YOLO/SAM/depth:
 A0 app today      : f_px from 70 deg on image width, distance = Depth Anything / 2.312
 A1 lens fixed     : f_px from EXIF 27 mm (3187 px),  distance = Depth Anything / 2.312
 C  card ruler     : cm/px = 8.6 cm / card long side px (table level)
Run from Food_calorie_model/. Does not change any repo file."""
import sys,json,csv,math,copy,statistics as st
sys.path.insert(0,'pipeline')
import predict as P
S=sys.argv[1]; D='real_photo_index /new-picture/'
log={r['new_name']:r for r in csv.DictReader(open(D+'rename_log.csv'))}
cards={r['file']:r for r in json.load(open(S+'/cards_orig.json'))}
orig_of={v['new_name']:v['original_name'] for v in log.values()}
F_EXIF=27*math.hypot(3072,4080)/43.27
pred=P.MealPredictor('pipeline/pipeline_config.yaml')
base=copy.deepcopy(pred.cfg); real_focal=P.focal_px
med_long=st.median(c['long_px'] for k,c in cards.items() if k!='disc_picture.jpg')
TRUE={'broccoli':{'broccoli':45},'carrot':{'carrot':50},'carrot_broccoli':{'carrot':None,'broccoli':None},
      'french_fries':{'french_fries':65},'fried_egg':{'fried_egg':35},'pizza':{'pizza':125},'white_rice':{'white_rice':95}}
rows=[];raw={}
for name,r in sorted(log.items()):
    food=r['food']
    if food=='empty_plate': continue
    c=cards.get(r['original_name']); long_px=c['long_px'] if c else med_long
    card_h=F_EXIF*8.6/long_px
    out={}
    for way in ('A0','A1','C'):
        pred.cfg=copy.deepcopy(base)
        P.focal_px=real_focal if way=='A0' else (lambda w,fov: F_EXIF)
        if way=='C': pred.cfg['camera']['distance_source']='fixed'; pred.cfg['camera']['camera_distance_cm']=card_h
        out[way]=pred.predict(D+name)
    P.focal_px=real_focal; raw[name]=out
    true_g=int(r['grams']); row=dict(photo=name,food=food,true_g=true_g,card=('measured' if c else 'median of others'),
        card_height_cm=round(card_h,1),da_plate_cm=(round(out['A1']['camera_distance_cm']*2.312,1) if 'camera_distance_cm' in out['A1'] else ''))
    row['da_ratio_true']=round(row['da_plate_cm']/card_h,3) if row['da_plate_cm']!='' else ''
    for way,o in out.items():
        g=sum(it['estimated_mass_g'] for it in o['items'])
        row[f'{way}_g']=round(g,1); row[f'{way}_err_pct']=round(100*(g-true_g)/true_g,1)
        row[f'{way}_kcal']=o['total_calories']; row[f'{way}_flag']=int(bool(o.get('needs_review')))
    o=out['C']
    row['foods_found']=';'.join(f"{it['food_name']}:{it['confidence']:.2f}:{it['volume_source']}:{it['estimated_mass_g']:.0f}g" for it in o['items'])
    row['target_found']=int(all(any(it['food_name']==k for it in o['items']) for k in TRUE[food]))
    rows.append(row); print(row['photo'],row['A0_g'],row['A1_g'],row['C_g'],'true',true_g,'|',row['foods_found'],flush=True)
with open(S+'/real_results.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n'); w.writeheader(); w.writerows(rows)
json.dump(raw,open(S+'/real_raw.json','w'),default=str)
