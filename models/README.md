---
license: cc-by-nc-sa-4.0
library_name: onnx
tags:
- computer-vision
- trajectory-prediction
- resnet
- onnx
---

# ResNet-18 front-camera waypoint predictor

This student-trained model predicts a three-second path from a single front-camera frame. Its intended use is offline study of trajectory regression and edge inference. It was adapted from torchvision’s pretrained ResNet-18, replacing the classifier with dropout (0.3) and a 12-output linear layer.

## Input and output

The selected license for the release author's licensable contributions to the waypoint weights is Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International. Credit Salman Imran Syed, link the license, identify modifications, and share adaptations under the same terms when distributing them. The pretrained torchvision weights and nuScenes data retain their applicable upstream terms. [License text](LICENSE)

- Input named `input`: float32 RGB tensor, NCHW, 224 × 224. Resize bilinearly, divide pixel values by 255, then normalize with mean [0.485, 0.456, 0.406] and standard deviation [0.229, 0.224, 0.225].
- Output named `output`: 12 floats per image. Reshape to [6, 2] for lateral x and forward y offsets in meters at 0.5-second intervals.
- Export format: ONNX opset 11, dynamic batch axis. The delivered export is 44,722,635 bytes. SHA-256: `130bea1b19d0a51ff601ac40ecd0ebfbe30c07b6ad170141a133d0dfd9f56d1d`.

## Training and evaluation

The internship’s nuScenes-derived split contained 2,090 training and 891 validation records. AdamW used a learning rate of 0.0001, weight decay of 0.001 and batch size 32. The objective was five times lateral Smooth L1 loss plus forward Smooth L1 loss. Training used color jitter and random sharpness. The best logged validation loss was 4.4488 at epoch 14 of 25. The notebook reloaded that checkpoint before ONNX export.

The saved PyTorch validation output was **3.87 m mean ADE, 6.85 m mean FDE and 0.45 m mean absolute lateral error**. A subsequent one-frame CPU replay verified executable ONNX output. Numerical parity with PyTorch across the full split, collision rate, on-vehicle latency and route completion remain unmeasured. Predictions can be unreliable in indoor scenes and near unfamiliar obstacles. This model outputs geometric waypoints and has no explicit obstacle sensing.

Training data access and upstream attribution should accompany any redistribution. [nuScenes](https://www.nuscenes.org/) · [ResNet-18 in torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
