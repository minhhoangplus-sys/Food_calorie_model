import cv2, numpy as np, glob, json, math
fs=sorted(glob.glob('/home/tuan/code/group project/Food_calorie_model/data/simplefood45/images/*.jpg'))
obj=np.zeros((12,3),np.float32); obj[:,:2]=np.mgrid[0:4,0:3].T.reshape(-1,2)*1.2
out={}
for f in fs:
    g=cv2.imread(f,0); s=0.5; sm=cv2.resize(g,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    ok,c=cv2.findChessboardCornersSB(sm,(4,3),cv2.CALIB_CB_EXHAUSTIVE|cv2.CALIB_CB_ACCURACY)
    if not ok: continue
    c=(c/s).astype(np.float32)
    c=cv2.cornerSubPix(g,c.reshape(-1,1,2),(7,7),(-1,-1),(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,50,0.01))
    H,_=cv2.findHomography(np.ascontiguousarray(obj[:,:2],np.float32),np.ascontiguousarray(c.reshape(-1,2),np.float32))
    pr=cv2.perspectiveTransform(obj[:,:2].reshape(-1,1,2),H)[:,0]
    err=float(np.sqrt(((pr-c.reshape(-1,2))**2).sum(1)).mean())
    side=float(np.linalg.norm(c.reshape(-1,2)[0]-c.reshape(-1,2)[1]))
    out[f.split('/')[-1]]=dict(c=c.reshape(-1,2).tolist(), herr=err, side=side)
json.dump(out,open('corners.json','w'))
e=sorted((v['herr'],k) for k,v in out.items())
print(len(out), 'homography error px: median', np.median([x[0] for x in e]), 'worst', e[-8:])
print('square side px range', min(v['side'] for v in out.values()), max(v['side'] for v in out.values()))
