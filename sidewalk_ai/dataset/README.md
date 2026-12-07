# Sidewalk Hazard Dataset Collection & Annotation Guide

## 1. Target Hazard Classes (`training/data.yaml`)

| Class ID | Class Name | Pretrained COCO Support | Notes |
| --- | --- | --- | --- |
| `0` | `parked_motorcycle_scooter` | Partial (`motorcycle`, `bicycle`) | COCO detects motorcycles/bicycles, but not parked-vs-moving context or stand-up e-scooters. |
| `1` | `open_manhole` | **Unsupported** | Not in COCO. Must be collected and annotated separately. |
| `2` | `broken_sidewalk` | **Unsupported** | Not in COCO. Requires sidewalk surface damage boxes. |
| `3` | `construction_barrier` | **Unsupported** | Not in COCO. Barricades, cones, and temporary fencing require custom labels. |
| `4` | `roadside_obstacle` | Partial (`bench`, `fire hydrant`, `stop sign`, `parking meter`, `chair`, `potted plant`) | Utility poles, trash bins, bollards, and vendor stalls require custom labels. |
| `5` | `pedestrian_path_obstacle` | Partial (`person`, `car`, `truck`, `bus`, `backpack`, `suitcase`, `dog`) | General pedestrians/vehicles are well supported by COCO. |

---

## 2. Dataset Reference Audit (Verified Coverage)

Do **not** assume street-scene datasets contain every sidewalk hazard:

1. **COCO (Common Objects in Context - 80 classes)**:
   - Contains `person`, `bicycle`, `motorcycle`, `car`, `bus`, `truck`, `bench`, `fire hydrant`, `stop sign`, `parking meter`, `chair`, `potted plant`, `backpack`, `suitcase`, `umbrella`, `dog`.
   - Does **not** contain open manholes, broken sidewalks, or construction barriers.
2. **BDD100K (10 object detection classes)**:
   - Verified detection classes: `person`, `rider`, `car`, `truck`, `bus`, `train`, `motor`, `bike`, `traffic light`, `traffic sign`.
   - Does **not** contain open manholes, broken sidewalks, or construction barriers.
3. **Mapillary Vistas (Street-Scene Taxonomy)**:
   - Contains `object--manhole` (manhole covers in general, not specifically labelled as *open* vs closed manholes), `construction--flat--sidewalk` (semantic pixel mask of sidewalk surfaces, not broken-sidewalk damage boxes), and `construction--barrier--*` (`temporary`, `concrete-block`, `fence`, `guard-rail`, `other-barrier`).
   - Useful for pre-populating barrier and manhole-cover bounding boxes, which still require manual filtering for *open* manholes and *broken* pavement.
4. **Roboflow Universe**:
   - Hosts community YOLO-format datasets for potholes, open manholes, construction cones/barriers, and sidewalk obstacles.
   - Always inspect class definitions, label accuracy, and license before merging into `dataset/`.

---

## 3. Custom Collection & Annotation Workflow (Roboflow or LabelImg)

### Step A: Collect Sidewalk-Perspective Images
- Capture smartphone photos/video frames at pedestrian eye/chest height (~1.0m–1.5m above ground) across daylight, shade, evening, and wet pavement conditions.
- Aim for at least **300–500 images per custom class** (`open_manhole`, `broken_sidewalk`, `construction_barrier`) for initial fine-tuning.

### Step B: Annotate in YOLO Format
- **Option 1: Roboflow**:
  1. Create an Object Detection project with the 6 classes in `training/data.yaml`.
  2. Upload images, draw tight bounding boxes, and apply train/val/test split (e.g., 70% / 20% / 10%).
  3. Export in **YOLOv8** format and place images/labels into `dataset/images/{train,val,test}` and `dataset/labels/{train,val,test}`.
- **Option 2: LabelImg (Local Offline)**:
  1. Launch `labelImg` and switch save format to **YOLO**.
  2. Load `classes.txt` matching the exact 6 class order in `training/data.yaml`.
  3. Save `.txt` files matching each image filename (`img_001.jpg` -> `img_001.txt`).

### Step C: Verify YOLO Label Format
Each `.txt` file contains one line per object (normalized `[0.0, 1.0]`):
```text
<class_id> <x_center> <y_center> <width> <height>
```
Example (`open_manhole` at center of lower frame):
```text
1 0.5120 0.7450 0.1840 0.1420
```

