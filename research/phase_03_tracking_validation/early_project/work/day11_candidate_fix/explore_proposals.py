from pathlib import Path
import cv2, torch
from PIL import Image
from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights, fasterrcnn_mobilenet_v3_large_fpn
torch.set_num_threads(4)
weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
model=fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval()
model.requires_grad_(False)
for path in sorted((Path(__file__).parent/'source_frames').glob('*.jpg')):
 frame=cv2.imread(str(path));image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));x=weights.transforms()(image)
 with torch.inference_mode():
  pred=model([x])[0]
  ims,_=model.transform([x],None)
  feats=model.backbone(ims.tensors)
  rpn_boxes,_=model.rpn(ims,feats,None)
  rpn_boxes=model.transform.postprocess([{'boxes':rpn_boxes[0]}],ims.image_sizes,[(frame.shape[0],frame.shape[1])])[0]['boxes']
 print('\n',path.name, 'size',frame.shape[:2])
 print('detections')
 for b,s,l in zip(pred['boxes'][:30],pred['scores'][:30],pred['labels'][:30]):
  print(round(float(s),3),int(l),[round(float(z),1) for z in b])
 print('RPN top 30')
 for b in rpn_boxes[:30]:print([round(float(z),1) for z in b])
