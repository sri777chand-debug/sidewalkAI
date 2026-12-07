# Sidewalk AI — Real-Time Sidewalk Hazard & Accessibility Mapper

An AI-powered obstacle detection prototype designed for visually impaired pedestrians. It uses YOLO object detection on smartphone/webcam/video camera feeds to detect sidewalk obstacles, determine horizontal direction (`LEFT`, `CENTRE`, `RIGHT`), estimate approximate proximity (`NEAR`, `MEDIUM`, `FAR`, `UNKNOWN`), generate prioritized hazard alerts, and speak warnings via non-blocking Text-to-Speech (`pyttsx3` on desktop; native Android `TextToSpeech` for React Native mobile deployment).

---

## Project Structure

```text
sidewalk_ai/
├── models/
│   ├── pretrained/          # Downloaded pretrained YOLO weights (e.g., yolov8n.pt)
│   ├── trained/             # Fine-tuned custom weights (best.pt)
│   └── exported/            # Exported ONNX model + labels.json + metadata
├── dataset/
│   ├── images/{train,val,test}/
│   ├── labels/{train,val,test}/
│   └── README.md            # Dataset audit & annotation workflow
├── src/
│   ├── detection.py         # YOLO model loading, frame/image inference & drawing
│   ├── direction.py         # LEFT / CENTRE / RIGHT region classification
│   ├── proximity.py         # Approximate 2D bbox proximity heuristic & depth interface
│   ├── alerts.py            # Priority rules, cooldown, persistence, deduplication
│   ├── voice_alert.py       # Non-blocking priority-queued TTS (pyttsx3 + interface)
│   ├── video_processor.py   # Real-time OpenCV webcam/video pipeline + FPS HUD
│   └── utils.py             # Paths, hazard capability matrix, OpenCV overlays
├── training/
│   ├── train.py             # Transfer-learning trainer (GPU/CPU auto-selection)
│   ├── evaluate.py          # Precision, Recall, mAP@50, mAP@50-95, Confusion Matrix
│   └── data.yaml            # 6-class sidewalk hazard dataset configuration
├── android/
│   ├── model_integration.md # React Native + ONNX Runtime + Android TTS guide
│   └── inference_interface.md # TypeScript/JSON inference & alert contracts
├── tests/
│   ├── test_detection.py    # Model loading, detection output, bbox & ONNX tests
│   ├── test_direction.py    # LEFT / CENTRE / RIGHT direction unit tests
│   └── test_alerts.py       # Priority, cooldown, persistence & voice queue tests
├── app.py                   # CLI entry point (image / video / webcam / inspect)
├── export_model.py          # ONNX export + ONNX Runtime desktop verification
├── requirements.txt
└── README.md
```

---

## Hazard Classes: Implemented vs. Planned

| Target Category | Status | Details |
| --- | --- | --- |
| **Parked motorcycles and scooters** | Partial (Pretrained COCO) | Detects `motorcycle` and `bicycle`; distinguishing parked vs. moving and e-scooters requires custom fine-tuning. |
| **Roadside obstacles** | Partial (Pretrained COCO) | Detects `bench`, `fire hydrant`, `stop sign`, `parking meter`, `chair`, `potted plant`; poles/bins/bollards require custom data. |
| **Pedestrians or objects blocking path** | Partial (Pretrained COCO) | Detects `person`, `car`, `truck`, `bus`, `backpack`, `suitcase`, `umbrella`, `dog`. |
| **Open manholes** | Planned (Custom Dataset) | **Not present in COCO.** Requires custom annotated dataset via `training/train.py`. |
| **Broken sidewalks** | Planned (Custom Dataset) | **Not present in COCO.** Requires custom annotated dataset via `training/train.py`. |
| **Construction barriers** | Planned (Custom Dataset) | **Not present in COCO.** Requires custom annotated dataset via `training/train.py`. |

See [dataset/README.md](dataset/README.md) for verified dataset references (COCO, BDD100K, Mapillary Vistas, Roboflow Universe) and Roboflow/LabelImg annotation instructions.

---

## Installation

```bash
cd sidewalk_ai
python -m pip install -r requirements.txt
```

---

## Usage Commands

### 1. Inspect Pretrained YOLO Class Labels
```bash
python app.py --inspect-classes
```

### 2. Image Detection Mode
```bash
python app.py --mode image --source path/to/sidewalk.jpg --output outputs/annotated.jpg
```
*(Add `--no-display` for headless execution.)*

### 3. Video Detection Mode
```bash
python app.py --mode video --source path/to/sidewalk.mp4 --output outputs/annotated.mp4
```

### 4. Real-Time Webcam Detection Mode
```bash
python app.py --mode webcam --camera-id 0
```
**Keyboard Controls:**
- `Q` or `ESC` — Exit safely
- `V` — Toggle voice warnings ON/OFF
- `P` — Pause/Resume video stream

---

## Custom Training & Evaluation

1. Populate `dataset/images/{train,val,test}` and `dataset/labels/{train,val,test}` in YOLO format (see [dataset/README.md](dataset/README.md)).
2. Run transfer learning (auto-selects CUDA GPU if available, otherwise CPU):
   ```bash
   python training/train.py --epochs 50 --imgsz 640 --batch 16
   ```
3. Evaluate Precision, Recall, mAP@50, mAP@50-95, and Confusion Matrix:
   ```bash
   python training/evaluate.py --weights models/trained/best.pt --split val
   ```

---

## ONNX Export for Android (React Native)

Export `models/trained/best.pt` (or pass `--allow-pretrained` to export the pretrained baseline for mobile integration testing) and verify with ONNX Runtime:

```bash
python export_model.py --imgsz 640
# Or with pretrained baseline before custom training:
python export_model.py --imgsz 640 --allow-pretrained
```

Outputs:
- `models/exported/sidewalk_yolo.onnx`
- `models/exported/labels.json`
- `models/exported/model_metadata.json`

Refer to [android/model_integration.md](android/model_integration.md) and [android/inference_interface.md](android/inference_interface.md) for React Native integration, preprocessing/NMS details, and native Android `TextToSpeech` setup.

---

## Running Unit Tests

```bash
python -m pytest tests/ -v
```

