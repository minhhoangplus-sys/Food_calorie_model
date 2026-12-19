import sys,glob,json,cv2,numpy as np
S=sys.argv[1]; out=[]
for f in sorted(glob.glob('*.jfif')):
    im=cv2.imread(f); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    _,th=cv2.threshold(cv2.GaussianBlur(g,(5,5),0),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    th=cv2.morphologyEx(th,cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
    cs,_=cv2.findContours(th,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    best=None
    for c in cs:
        a=cv2.contourArea(c)
        if a<50000: continue
        (cx,cy),(w,h),ang=cv2.minAreaRect(c)
        L,Sh=max(w,h),min(w,h); fill=a/(w*h)
        if 1.4<L/Sh<1.8 and fill>0.93:
            if best is None or a>best[0]: best=(a,cx,cy,L,Sh,ang,fill,c)
    if best is None: out.append({'file':f,'found':False}); print(f,'NOT FOUND'); continue
    a,cx,cy,L,Sh,ang,fill,c=best
    out.append(dict(file=f,found=True,cx=cx,cy=cy,long_px=L,short_px=Sh,angle=ang,fill=fill,ratio=L/Sh))
    print(f"{f:26s} long={L:7.1f} short={Sh:6.1f} ratio={L/Sh:.3f} (true 1.585) fill={fill:.3f} centre=({cx:.0f},{cy:.0f})")
    box=cv2.boxPoints(cv2.minAreaRect(c)).astype(int)
    x0,y0=box.min(0)-60; x1,y1=box.max(0)+60
    crop=im[max(0,y0):y1,max(0,x0):x1].copy()
    cv2.drawContours(crop,[box-[max(0,x0),max(0,y0)]],0,(0,0,255),3)
    cv2.imwrite(f"{S}/crop_{f.split('.')[0]}.jpg",cv2.resize(crop,None,fx=0.5,fy=0.5))
json.dump(out,open(S+'/cards.json','w'),indent=1)
