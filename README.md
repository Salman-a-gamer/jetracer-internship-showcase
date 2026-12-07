# Camera-based trajectory prediction on JetRacer

**Salman Imran Syed · KITSW college · NIT Warangal research internship**

Can a small vehicle turn a front-camera image into six useful future waypoints? I explored this question through three approaches: adapting FutureSightDrive to a single GPU, coupling YOLO detections with a free-space controller, and training a ResNet-18 to regress a path directly. The waypoint model has the most complete evidence chain, from epoch logs to a working ONNX export.

![Reference and predicted lateral and forward coordinates at six time horizons](results/waypoint-replay.png)

The figure shows a CPU replay on one training frame. The validation results below come from a separate 891-frame split.

## Run the waypoint model

Hugging Face release location (upload pending): [Salman-Syed/jetracer-waypoint-resnet18](https://huggingface.co/Salman-Syed/jetracer-waypoint-resnet18).

From this repository directory, install the CPU dependencies and pass any local RGB road image. The program prints six `[lateral, forward]` pairs in meters, in order from 0.5 to 3 seconds. It runs offline after installation.

```bash
python -m pip install -r requirements.txt
python predict_waypoints.py models/waypoint-resnet18.onnx path/to/road-frame.jpg
```

The model was tested with OpenCV DNN on CPU. The replay for frame `n015-2018-07-24-11-22-45+0800__CAM_FRONT__1532402927612460.jpg` ends at `[0.20333221554756165, 24.30809783935547]`. The reference endpoint was `[-0.38, 24.74]`. The first coordinate measures lateral displacement, where even a modest absolute error can matter to steering. [Full input identifier, output and checksum](results/cpu-replay.json) · [Model card](models/README.md)

## Experiments

| Experiment | Data and training | Recorded outcome |
|---|---|---|
| ResNet-18, linear head | 2,090 training / 891 validation frames, 30 epochs | 4.51 m average displacement error (ADE), 7.97 m final displacement error (FDE) |
| ResNet-18, dropout head | Same manifest sizes, 25 epochs, best validation loss 4.4488 at epoch 14 | **3.87 m ADE, 6.85 m FDE, 0.45 m mean absolute lateral error** |
| Traffic-sign YOLOv8n | 36 classes, 20 epochs, 173 validation images / 212 instances | 0.765 precision, 0.351 recall, 0.476 mAP50 and 0.354 mAP50–95 in the reported validation |
| BDD road-object YOLOv8n | 10 classes; the local best checkpoint contains 50 logged epochs | Checkpoint metrics: 0.21971 precision, 0.1682 recall, 0.17003 mAP50, 0.08256 mAP50–95. A separate validation call yielded 0.10687148660354011 mAP50 |
| FutureSightDrive adaptation | Qwen2-VL-2B-Instruct with LoRA, 1,180 pretrain and 1,380 SFT steps | Training and checkpoint recovery completed. Generated prose failed the trajectory format, leaving the recorded planning scores undefined |

Both CNN runs used a 5:1 lateral-to-forward Smooth L1 weighting. The second evaluated the best saved checkpoint. The first evaluated its in-memory model after training. The change in ADE cannot be attributed to dropout alone. [Training notebook](notebooks/waypoint-training.ipynb) · [All 55 CNN epoch records](results/epoch-history.csv)

## From detections to decisions

The portfolio gallery shows the four-wheeled JetRacer on the lab bench and an early output combining vehicle detections with a free-space steering arrow. Two later zero-throttle tests show the waypoint overlay. The baseline frame displays **1.1 FPS** and the native TensorRT frame displays **29.1 FPS**. These readings describe individual frames in different scenes. Measuring sustained throughput or speedup would require a timed run on the same input. [Hardware and output gallery](https://salmanimransyed.com/#research) · [Baseline frame](https://salmanimransyed.com/jetracer-baseline.jpg) · [TensorRT frame](https://salmanimransyed.com/jetracer-optimized.jpg)

The JetRacer prototype processed each camera frame along two paths. YOLO supplied class, box and confidence. OpenCV estimated an open gap in the lower image region. The decision engine combined those signals into a steering and throttle target. A debug overlay helped expose false stops, missing car boxes and a frame/mask mismatch. Live perception and stopping were observed on the Nano at approximately 4 FPS by student estimate. Route completion, stopping distance and optimized throughput remain unmeasured.

The nine hardware modules are preserved for engineering review. The `models/best.onnx` dependency of the detector stack is a separate ten-class detector export. The CPU quick start above uses the waypoint model. [JetRacer modules](jetracer/) · [BDD 50-epoch history](results/bdd-best-history.csv) · [Traffic-sign checkpoint history](results/wheeled-best-history.csv)

## Reproduce or extend the study

1. For **inference**, use the included runner and ONNX export. The model accepts a single normalized RGB image and requires no camera drivers.
2. For **training**, open the notebook on Kaggle and attach the nuScenes frame source and the matching CNN JSON manifests at the paths in its loader. The manifests map image paths to six waypoint pairs. Dataset access is separate. The notebook saves its checkpoints and exports under `/kaggle/working`.
3. For **research**, repeat both CNN runs with matched checkpoint selection and seeds. Test a straight-line baseline on the same split. For FSDrive, report the fraction of generations containing six parseable waypoint pairs before computing a planning metric.

The figures and metrics here describe open-loop experiments. The project adapts upstream work and includes student training, data preparation, model export, deployment integration and failure analysis. The inventory identifies the original model files by hash. [Artifact inventory](results/model-inventory.csv) · [FutureSightDrive](https://github.com/MIV-XJTU/FSDrive) · [nuScenes](https://www.nuscenes.org/) · [BDD dataset export](https://universe.roboflow.com/bdd100k-7wpw9/bdd100-2-taava/dataset/2) · [JetRacer ROS AI Kit](https://www.waveshare.com/wiki/JetRacer_ROS_AI_Kit)
