from pathlib import Path
import cv2, torch
from PIL import Image
from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights,fasterrcnn_mobilenet_v3_large_fpn
torch.set_num_threads(4)
w=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
m=fasterrcnn_mobilenet_v3_large_fpn(weights=w).eval();m.requires_grad_(False)
for vid in ['17159696','13736948']:
 frame=cv2.imread(str(next((Path(__file__).parent/'source_frames').glob(vid+'*.jpg'))));h,ww=frame.shape[:2]
 crops=([(0,0,400,400),(290,0,680,400),(100,80,390,350),(290,70,610,240),(310,80,620,230),(320,90,610,250)] if vid=='17159696' else [(100,160,420,940),(120,200,400,900),(150,220,380,870)])
 print('\n',vid,flush=True)
 for x1,y1,x2,y2 in crops:
  im=Image.fromarray(cv2.cvtColor(frame[y1:y2,x1:x2],cv2.COLOR_BGR2RGB))
  with torch.inference_mode():p=m([w.transforms()(im)])[0]
  print((x1,y1,x2,y2),[(round(float(s),3),[round(float(z)+([x1,y1,x1,y1][i]),1) for i,z in enumerate(b)]) for b,s in zip(p['boxes'][:10],p['scores'][:10])],flush=True)
