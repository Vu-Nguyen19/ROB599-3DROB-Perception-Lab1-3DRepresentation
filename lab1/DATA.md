# Lab 1 data: what the loaders give you

Everything in Lab 1 reads the data through `lab1/dataset.py`. This page covers
what each loader returns, which intrinsics go with which array, and the
conventions that cost people points.

## 1. Get the data, then check it

```bash
python lab1/fetch_data.py --dest data/          # URL and SHA-256 from the Lab 1 Piazza post
python scripts/check_data.py --data data/lab1   # every line should read "ok"
```

`check_data.py` tests the layout and the labels. Most importantly, it checks
that each view's depth image agrees with the depth the ground-truth mesh
predicts from that view's pose, which can only happen if the poses,
intrinsics, depth units and mesh are all consistent. If it reports a failure,
post its output on Piazza rather than working around it.

## 2. Part B: segmentation scenes

```python
import sys; sys.path[:0] = [".", "lab1"]        # or run from lab1/, as run_lab1.py does
from dataset import load_class_names, load_segmentation_split

classes = load_class_names("data/lab1")         # label i is classes[i]
train = load_segmentation_split("data/lab1", "train")
val = load_segmentation_split("data/lab1", "val")

s = train[0]
s.coord      # (N, 3) float32, metres
s.color      # (N, 3) uint8
s.segment    # (N,) int64; negative = ignore (ScanNet++ uses -100)
```

- Each scene is a set of points sampled uniformly on the surface of a ScanNet++
  laser-scan mesh, carrying that mesh's colours and labelled with ScanNet++'s
  top-100 semantic benchmark classes.
- **Use `num_classes = len(classes)`** for `build_model` and for
  `SegmentationResult.metrics`. The stub defaults to 20, which is ScanNet v2's
  class count. Labels at or above `num_classes` make a cross-entropy loss fail
  and are silently dropped from the confusion matrix.
- Ignore label: the metrics drop any negative label. Do the same in your loss,
  e.g. `torch.nn.CrossEntropyLoss(ignore_index=-100)`.
- The evaluation scene of Parts C–E is kept out of these splits
  (`check_data.py` checks this).

## 3. Parts C–E: the evaluation scene

```python
from dataset import load_eval_scene

scene = load_eval_scene("data/lab1")
scene.train, scene.test         # frame names; nothing you fit may see scene.test
scene.K, scene.width, scene.height          # pinhole intrinsics of the RGB images

scene.image(n)                  # (H, W, 3) float32 in [0, 1]; dtype=np.uint8 for raw values
scene.images(names)             # (V, H, W, 3)
scene.image_paths(names)        # file paths, e.g. for VGGT's loader
scene.pose(n), scene.poses(names)           # T_wc, (4, 4) / (V, 4, 4), camera-to-world
scene.depth(n)                  # (h, w) float32 metres, 0 = no return
scene.depths(names)             # (V, h, w)
scene.depth_intrinsics(n)       # the (3, 3) K that goes with scene.depth(n)

scene.gt_mesh()                 # (vertices, faces) of the ground truth, world frame
scene.gt_points(200_000)        # area-weighted samples of it: what the C3/D3 metrics take
scene.fused_points()            # world points + colours back-projected from the TRAINING
                                # views' depth: the sensor's geometry, not the ground truth
```

### Which intrinsics go with which array

| Array | Size | Intrinsics |
|---|---|---|
| `scene.image(n)` | `width` x `height` | `scene.K` |
| `scene.depth(n)` | may be smaller than the RGB | `scene.depth_intrinsics(n)` |

When the scene comes from ScanNet++'s iPhone, the RGB is 1920x1440 and the
LiDAR depth is 256x192. The depth is registered to the same view, and its
intrinsics are `K` scaled to the depth size; `depth_intrinsics()` does that
scaling. Back-projecting the depth with `scene.K` instead puts every point in
the wrong place, with no error. When depth and RGB are the same size,
`depth_intrinsics()` simply returns `K`. Don't resize the depth to the RGB size
with bilinear interpolation: at an object boundary it averages foreground and
background, which produces points floating in free space.

## 4. Conventions

1. **`T_wc` is camera-to-world**, `p_world = T_wc @ p_camera`, with OpenCV
   camera axes (x right, y down, z forward). gsplat's `viewmats` and Open3D's
   `integrate(..., extrinsic)` want world-to-camera: pass
   `rob498.se3.inverse(T_wc)`. Code written for OpenGL axes (nerfstudio,
   Blender) wants `T_wc @ dataset.GL_TO_CV`.
2. **Depth units.** The PNGs hold millimetres (`depth_scale = 1000`), and
   `scene.depth()` returns metres. A value of 0 means the sensor got no return;
   treat it as unknown, not as zero distance.
3. **The world frame is the mesh's frame**, in metres. The poses, `gt_mesh()`,
   `gt_points()` and `bounds()` all share it.
4. **Open3D's `RGBDImage` needs colour and depth of the same size.** For a TSDF
   without colour, pass a zero colour image of the depth's size, and build the
   `PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)` from `depth_intrinsics()`,
   not from `K`.
5. **Memory.** 300 full-size views as float32 take 7–10 GB. Use
   `images(names, dtype=np.uint8)` or load the views in batches.
6. **Magenta patches** (255, 0, 255) are ScanNet++'s anonymisation of faces and
   other personal information. They are in the held-out views as well.

## 5. Checking your own code

`scene.check_alignment()` compares depth with the mesh for a few views and
returns, for each one, the median error and whether it is `ok`. If you write
any loading or projection code of your own, run your intrinsics and poses
through the same comparison. A pose in the wrong frame, or with the wrong
inverse, shows up there as an error of tens of centimetres or more.

## 6. Working from raw ScanNet++ (staff, or your own download)

The course release is built with `lab1/prepare_scannetpp.py`. It takes poses
from the scene's COLMAP model, because that is the one ScanNet++ aligns with
the laser-scan mesh. **Do not take poses from `nerfstudio/transforms.json`.**
ScanNet++ writes that file with instant-ngp's conversion, which flips the
camera axes and also rotates the world 180 degrees, so its cameras do not line
up with the mesh. `dataset.cameras_from_nerfstudio` undoes both if you have no
other choice.

```bash
# iPhone frames and LiDAR depth must first be extracted by the ScanNet++ toolbox:
#   python -m iphone.prepare_iphone_data <config>         (extract_rgb, extract_depth)
python lab1/prepare_scannetpp.py eval-scene --scannetpp /data/scannetpp \
    --scene <scene_id> --device iphone --out data/lab1

# Segmentation scenes come from the toolbox's semantic preparation, run with
# labels_path = metadata/semantic_benchmark/top100.txt and multilabel off:
#   python -m semantic.prep.prepare_training_data <config>
python lab1/prepare_scannetpp.py segmentation --scannetpp /data/scannetpp \
    --pth-dir /data/scannetpp_pth --out data/lab1          # leaves out the eval scene

python scripts/check_data.py --data data/lab1
```

`--device dslr` also works. The DSLR has no depth sensor, though, so its
depth is rendered from the mesh, which makes the "sensor" geometry of Parts B
and E identical to the ground truth. `check_data.py` warns when it finds that.
