import sys,glob,cv2,numpy as np
sys.path.insert(0,'pipeline')
import predict as P
S=sys.argv[1]; D='real_photo_index /new-picture/'
pred=P.MealPredictor('pipeline/pipeline_config.yaml')
tiles=[]
for f in sorted(glob.glob(D+'*.jpg')):
    if 'empty_plate' in f: continue
    im=cv2.imread(f); h,w=im.shape[:2]
    det=pred.yolo.predict(im,**P.yolo_kwargs(pred.cfg['detection'],pred.default_conf))[0]
    b=det.boxes.xyxy.cpu().numpy(); cl=det.boxes.cls.cpu().numpy().astype(int); sc=det.boxes.conf.cpu().numpy()
    vis=im.copy()
    if len(b):
        m=pred.segmenter(im,P.expand_boxes(b,float(pred.cfg['volume']['box_expand']),w,h)); m=P._deduplicate(m,sc)
        cols=[(0,0,255),(0,255,0),(255,0,0),(0,255,255),(255,0,255)]
        for i in range(len(b)):
            col=cols[i%5]; ov=vis.copy(); ov[m[i]>0]=col; vis=cv2.addWeighted(ov,0.35,vis,0.65,0)
            x0,y0,x1,y1=b[i].astype(int); cv2.rectangle(vis,(x0,y0),(x1,y1),col,8)
            cv2.putText(vis,f"{pred.table.by_id[cl[i]]} {sc[i]:.2f}",(x0+10,max(y0-20,60)),cv2.FONT_HERSHEY_SIMPLEX,3,col,8)
    cv2.putText(vis,f.split('/')[-1],(20,4040),cv2.FONT_HERSHEY_SIMPLEX,3.5,(255,255,255),9)
    tiles.append(cv2.resize(vis,(300,398)))
while len(tiles)%8: tiles.append(np.full_like(tiles[0],255))
rows=[np.hstack(tiles[i:i+8]) for i in range(0,len(tiles),8)]
cv2.imwrite(S+'/real_masks.jpg',np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,85])
