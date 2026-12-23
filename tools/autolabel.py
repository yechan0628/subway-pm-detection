"""사진 폴더에 자동 박스 붙이기 + 검사용 모음 이미지 생성.
사용: python autolabel.py <작업폴더>   (작업폴더/raw/<category>/*.jpg → 작업폴더/yolo, 작업폴더/audit)"""
import glob,os,sys,cv2,numpy as np,collections,csv
from ultralytics import YOLO,YOLOWorld
W0=sys.argv[1]; H=os.path.expanduser('~')
NEED={k:v for k,v in {'wheelchair':{4},'stroller':{6},'skate':{2},'suitcase':{7},'bicycle':{3}}.items() if os.path.isdir(f'{sys.argv[1]}/raw/{k}')}
coco=YOLO(f'{H}/pm_train/yolo11m.pt'); pm=YOLO(f'{H}/pm_train/pm9_v4/weights/best.pt')
wd=YOLOWorld(f'{H}/pm_train/yolov8s-worldv2.pt'); wd.set_classes(['stroller','baby carriage','wheelchair','skateboard','kick scooter'])
WMAP={0:6,1:6,2:4,3:2,4:0}; WCONF={0:0.3,1:0.3,2:0.3,3:0.25,4:0.35}
def iou(a,b):
    ix=max(0,min(a[2],b[2])-max(a[0],b[0])); iy=max(0,min(a[3],b[3])-max(a[1],b[1])); i=ix*iy
    return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
def ah(im): g=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(9,8)); return (g[:,1:]>g[:,:-1]).flatten()
os.makedirs(f'{W0}/yolo/images',exist_ok=True); os.makedirs(f'{W0}/yolo/labels',exist_ok=True); os.makedirs(f'{W0}/audit',exist_ok=True)
PM={0,1,2,3,4,6,8}; hs=[]; st=collections.Counter(); keep=[]
for k in NEED:
  for f in sorted(glob.glob(f'{W0}/raw/{k}/*.jpg')):
    im=cv2.imread(f)
    if im is None or min(im.shape[:2])<200: st[(k,'작음')]+=1; continue
    h=ah(im)
    if any(np.logical_xor(h,x).sum()<=6 for x in hs): st[(k,'중복')]+=1; continue
    hs.append(h); Hh,W=im.shape[:2]; B=[]
    r=coco(im,verbose=False,conf=0.4,classes=[0,1,28,36],device=0)[0]
    B+=[({0:5,1:3,28:7,36:2}[int(c)],cf,b) for c,cf,b in zip(r.boxes.cls.tolist(),r.boxes.conf.tolist(),r.boxes.xyxy.tolist())]
    r=wd(im,verbose=False,conf=0.2,device=0)[0]
    B+=[(WMAP[int(c)],cf,b) for c,cf,b in zip(r.boxes.cls.tolist(),r.boxes.conf.tolist(),r.boxes.xyxy.tolist()) if cf>=WCONF[int(c)]]
    r=pm(im,verbose=False,conf=0.45,classes=[0,1,4,8],device=0)[0]
    B+=[(int(c),cf,b) for c,cf,b in zip(r.boxes.cls.tolist(),r.boxes.conf.tolist(),r.boxes.xyxy.tolist())]
    pref=next(iter(NEED[k])); B.sort(key=lambda t:(0 if t[0]==pref else 1,-t[1])); F=[]
    for c,cf,b in B:
        if (b[2]-b[0])*(b[3]-b[1])<0.005*W*Hh: continue
        if any(c==c2 and iou(b,b2)>0.5 for c2,_,b2 in F): continue
        if c in PM and any(c2 in PM and c2!=c and iou(b,b2)>0.6 for c2,_,b2 in F): continue   # 한 물체에 다른 PM 클래스 중복 금지 (카테고리 우선)
        F.append((c,cf,b))
    if not ({t[0] for t in F}&NEED[k]): st[(k,'대상 없음')]+=1; continue
    b=f'{k[:2]}_{os.path.basename(f)[:-4]}'; cv2.imwrite(f'{W0}/yolo/images/{b}.jpg',im)
    open(f'{W0}/yolo/labels/{b}.txt','w').write(''.join(f'{c} {((x1+x2)/2/W):.6f} {((y1+y2)/2/Hh):.6f} {((x2-x1)/W):.6f} {((y2-y1)/Hh):.6f}\n' for c,_,(x1,y1,x2,y2) in F))
    keep.append(b); st[(k,'유지')]+=1
for x in sorted(st.items()): print(x)
N=['kick','balance','skate','bicycle','wheelchair','person','stroller','suitcase','cart']
C=[(0,0,255),(0,200,0),(255,0,255),(255,60,0),(255,160,0),(0,220,220),(200,0,200),(0,128,255),(128,128,0)]
rows=[]
for si in range(0,len(keep),30):
    tiles=[]
    for i,b in enumerate(keep[si:si+30]):
        im=cv2.imread(f'{W0}/yolo/images/{b}.jpg'); Hh,W=im.shape[:2]; s=256/max(Hh,W); im=cv2.resize(im,(int(W*s),int(Hh*s))); h,w=im.shape[:2]
        for l in open(f'{W0}/yolo/labels/{b}.txt'):
            c,x,y,bw,bh=l.split(); c=int(c); x,y,bw,bh=map(float,(x,y,bw,bh)); p1=(int((x-bw/2)*w),int((y-bh/2)*h)); p2=(int((x+bw/2)*w),int((y+bh/2)*h))
            cv2.rectangle(im,p1,p2,C[c],2); cv2.putText(im,N[c],(p1[0]+2,max(p1[1]+11,11)),0,0.38,C[c],1)
        can=np.full((274,256,3),40,np.uint8); can[18+(256-h)//2:18+(256-h)//2+h,(256-w)//2:(256-w)//2+w]=im; cv2.putText(can,f'#{i+1} {b[:2]}',(4,14),0,0.5,(255,255,255),1); tiles.append(can)
        rows.append([f'sheet_{si//30+1:02d}.jpg',i+1,b])
    while len(tiles)<30: tiles.append(np.zeros((274,256,3),np.uint8))
    cv2.imwrite(f'{W0}/audit/sheet_{si//30+1:02d}.jpg',np.vstack([np.hstack(tiles[r*6:(r+1)*6]) for r in range(5)]),[cv2.IMWRITE_JPEG_QUALITY,80])
csv.writer(open(f'{W0}/audit/index.csv','w')).writerows([['sheet','tile','image']]+rows)
print('유지 합계',len(keep),'sheets',len(glob.glob(f'{W0}/audit/sheet_*.jpg')))
