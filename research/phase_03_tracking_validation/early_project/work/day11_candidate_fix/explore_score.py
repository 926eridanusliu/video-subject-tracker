import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from recommend_video_v3 import *
torch.set_num_threads(4)
frame=cv2.imread(str(Path(__file__).parent/'source_frames/17159696_3s.jpg'))
w=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
d=fasterrcnn_mobilenet_v3_large_fpn(weights=w).eval()
net=EditorialNet().eval();net.load_state_dict(torch.load(model_path(None),map_location='cpu',weights_only=False)['state_dict'])
sets=[
 [[141,130,542,321],[586,3,678,56],[139,139,400,315],[293,144,550,276]],
 [[586,3,678,56],[139,139,400,315],[293,144,550,276]],
 [[586,3,678,56],[139,139,400,315],[344,153,505,237]],
]
for boxes in sets:
 items=[{'box':b,'score':0.25,'source':'test','id':str(i+1)} for i,b in enumerate(boxes)]
 data=feature_data(d,w,frame,items,3.0,[])
 scores,branch=model_scores(net,data)
 print(list(zip(boxes,scores)),branch,flush=True)
