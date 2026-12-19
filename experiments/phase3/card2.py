import sys,glob,json,math,cv2,numpy as np
S=sys.argv[1]; res=[]
def find(f):
    im=cv2.imread(f); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    _,th=cv2.threshold(cv2.GaussianBlur(g,(5,5),0),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    th=cv2.morphologyEx(th,cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
    cs,_=cv2.findContours(th,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); best=None
    for c in cs:
        a=cv2.contourArea(c)
        if a<50000: continue
        r=cv2.minAreaRect(c); (cx,cy),(w,h),ang=r; L,Sh=max(w,h),min(w,h)
        if 1.4<L/Sh<1.8 and a/(w*h)>0.93 and (best is None or a>best[0]): best=(a,r,c)
    if best is None: return im,None
    a,r,c=best; (cx,cy),(w,h),ang=r
    # sub-pixel-ish: edge at half brightness between card and table, using a tighter threshold check
    return im,dict(file=f,W=im.shape[1],H=im.shape[0],cx=cx,cy=cy,long_px=max(w,h),short_px=min(w,h),fill=a/(w*h),rect=r)
for f in sorted(glob.glob('*.jpg')):
    im,r=find(f)
    if r is None: print(f,'card NOT FOUND'); continue
    res.append({k:v for k,v in r.items() if k!='rect'})
    print(f"{f:26s} {r['W']}x{r['H']} long={r['long_px']:.1f} short={r['short_px']:.1f} ratio={r['long_px']/r['short_px']:.3f} (8.6/5.4=1.593) fill={r['fill']:.3f} centre=({r['cx']:.0f},{r['cy']:.0f})")
    if f=='disc_picture.jpg':
        box=cv2.boxPoints(r['rect']).astype(int); x0,y0=np.maximum(box.min(0)-80,0); x1,y1=box.max(0)+80
        cr=im[y0:y1,x0:x1].copy(); cv2.drawContours(cr,[box-[x0,y0]],0,(0,0,255),2); cv2.imwrite(S+'/disc_card.jpg',cr)
json.dump(res,open(S+'/cards_orig.json','w'),indent=1)
