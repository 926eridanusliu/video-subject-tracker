from pathlib import Path
import cv2,torch
from PIL import Image
from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights,fasterrcnn_mobilenet_v3_large_fpn
w=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
d=fasterrcnn_mobilenet_v3_large_fpn(weights=w).eval();d.requires_grad_(False);torch.set_num_threads(4)
items=[('clock','<DOWNLOADS>/17670279-hd_1080_1920_24fps.mp4',48),('cycle','<DOWNLOADS>/17297123_1080_1920_30fps.mp4',60),('squirrel16','<DOWNLOADS>/16755471_3840_2160_60fps.mp4',960),('squirrel17','<DOWNLOADS>/16755471_3840_2160_60fps.mp4',1020)]
for name,path,idx in items:
 c=cv2.VideoCapture(path);c.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,frame=c.read();c.release()
 if not ok:raise RuntimeError(name)
 h,ww=frame.shape[:2];frame=cv2.resize(frame,(round(ww*min(1,960/max(h,ww))),round(h*min(1,960/max(h,ww)))))
 cv2.imwrite(f'day12_fix/{name}.jpg',frame)
 x=w.transforms()(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
 with torch.inference_mode():
  p=d([x])[0]
  tr,_=d.transform([x],None);features=d.backbone(tr.tensors);b,_=d.rpn(tr,features,None);b=d.transform.postprocess([{'boxes':b[0]}],tr.image_sizes,[frame.shape[:2]])[0]['boxes']
 print('\n',name,frame.shape,flush=True)
 print('det',[(round(float(s),3),int(l),[round(float(z)) for z in box]) for box,s,l in zip(p['boxes'][:12],p['scores'][:12],p['labels'][:12])],flush=True)
 print('rpn',[(i,[round(float(z)) for z in box]) for i,box in enumerate(b[:30])],flush=True)
 if name=='clock':
  print('clock_tall',[(i,[round(float(z)) for z in box]) for i,box in enumerate(b) if float(box[0])<230 and float(box[2])>310 and float(box[1])<300 and float(box[3])>750][:30],flush=True)
