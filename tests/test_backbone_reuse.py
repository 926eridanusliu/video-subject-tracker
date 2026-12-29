"""Reuse the exact Faster R-CNN feature maps without changing ROI vectors."""
import unittest
import torch
from PIL import Image
import numpy as np
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from src.recommendation.visual_features import detect_with_features, encode_frame


class BackboneReuseTests(unittest.TestCase):
    def test_exact_frame_features_survive_other_detection(self):
        prev=torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            # Random weights are sufficient for a structural equality test,
            # and avoid network / cached-model requirements for unit tests.
            torch.manual_seed(29)
            weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
            model=fasterrcnn_mobilenet_v3_large_fpn(weights=None,weights_backbone=None,
                min_size=128,max_size=160,box_detections_per_img=5).eval().cpu()
            img=Image.fromarray(np.random.default_rng(29).integers(0,256,(96,128,3),dtype=np.uint8))
            rows=[dict(x1=10,y1=20,x2=70,y2=80),dict(x1=40,y1=1,x2=125,y2=56)]
            with torch.inference_mode():
                pred,cached=detect_with_features(model,weights.transforms()(img))
                self.assertIsNotNone(cached)
                # A later tiled/crop detection must not overwrite the cache.
                model([weights.transforms()(img.crop((0,0,64,64)))])
                a=encode_frame(model,weights,img,rows)
                b=encode_frame(model,weights,img,rows,cached=cached)
                torch.testing.assert_close(a,b,rtol=0,atol=0)
                c=encode_frame(model,weights,img,rows[:1],cached=cached)
                d=encode_frame(model,weights,img,rows[:1])
                torch.testing.assert_close(c,d,rtol=0,atol=0)
                with self.assertRaises(ValueError):
                    encode_frame(model,weights,img.crop((0,0,64,64)),rows,cached=cached)
                self.assertIsInstance(pred,dict)
        finally:
            torch.set_num_threads(prev)
