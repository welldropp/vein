# 9. LOFOP integration

A compatible PyTorch model, or a LOFOP model with an export interface, can be passed to
`vein.Adapter.from_lofop`. The input dimensions are CHW and inference inputs are NHWC.

```python
import torch
import vein

model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
with vein.Adapter.from_lofop(model, (3, 32, 32), device="edge") as net:
    print(net.run(torch.zeros(1, 32, 32, 3)).shape)
```

```text
(1, 4)
```

The model must use operations supported by Vein. Models requiring unsupported operations
are rejected. Model-family compatibility has to be verified individually.

For a loaded LOFOP dataset, `vein.Dataset.from_lofop(dataset)` returns a sequence suitable
for `vein.DataLoader`. The source's COCO, YOLO and VOC readers can be used before the adapter.
Detection targets preserve category order and pixel coordinates. The source annotations remain
available separately. For instance masks and keypoints, see the batch examples below.

Query scores and normalized boxes can be decoded using `vein.adapters.decode_queries`.
The function supports sigmoid and softmax scores. It does not suppress overlapping boxes.

Existing supported ONNX and Vein model files can also be passed to the adapter.
For file conversion, the native command accepts `vein export MODEL OUTPUT --adapter lofop`.
This accepts a model that has already been exported, and does not read Python checkpoints.

## Python pipeline

For a LOFOP detector that needs PyTorch, use
`with vein.Adapter.from_lofop(detector, (3, 64, 64), backend="vein") as pipeline:`
and call `pipeline.predict(batch)` in the block. The batch must be float32 on the CPU,
with dimensions NCHW matching the configured image size. Set the size for your detector.
The first call prepares the model. Reuse the pipeline for subsequent batches.

The pipeline accepts CPU tensors, NumPy arrays and DLPack inputs. It supports compatible
convolutions, including image input filters in classifiers with no pointwise layers.
PyTorch runs the remaining operations. Prediction raises an error if no operation
ran in Vein. The pipeline requires both packages and safetensors. It makes a private copy of the source
model and can copy inputs when changing layouts. It does not produce a standalone model.
Tiny differences in coordinates can affect the order of closely scored detections.

## Dataset sources and batch transforms

Use `vein.Dataset.from_lofop(source, format="coco", image_root=folder)` for a COCO
annotation file, or use `format="voc"` or `format="yolo"` with a LOFOP dataset root.
For classification directories select `format="imagefolder", task="classify"`.

CSV and JSONL records use an `image` path and either an integer `label` for classification
or an `objects` array of pixel rows `[x0, y0, x1, y1, class]` for detection. Encode arrays as
JSON in CSV cells. Use `format="webdataset"` for a tar file or directory of tar shards
containing matching image and JSON records, such as `a.jpg` and `a.json`. For classification,
`a.cls` can contain a single integer. This reader holds the encoded images in memory.

For detection batches, `vein.adapters.mosaic(images, targets)` combines four images and
clips the boxes to their tiles. `vein.adapters.mixup(images, targets)` blends two images
and returns image, labels and separate per-box weights. These NumPy helpers allocate
their results. Use a training loop that accepts weights to preserve the MixUp shares.


## Instance masks and poses

For COCO JSON with polygons or run-length masks, use
`vein.Dataset.from_lofop(path, format="coco", task="segment", image_root=folder)`.
For keypoint JSON use `task="pose"`. Use the result with
`vein.DataLoader(dataset, (320, 640), "resize 320 640")`.
Each batch contains NHWC images and one dictionary per image. Each dictionary has
pixel `boxes`, integer `labels`, and either boolean `masks` or `keypoints` in
x, y, visibility order. The loader decodes masks on demand and uses nearest-neighbor
sampling. Use an exact resize. Random transforms and cropping are rejected for these
targets. The classifier and box trainer do not train mask or pose heads.

For a directory of class-ID masks, pass the mask folder as the source and use
`format="masks", task="segment", image_root=images`. Use matching relative paths
with a .png extension for each mask. Install Pillow for this reader. It returns
`mask` as a two-dimensional integer array for each image.

## Query detections

Pass one image's scores, normalized center/size boxes and optional mask or pose arrays
to `vein.adapters.decode_instances(scores, boxes, size=(height, width), masks=masks)`.
Select `activation="probabilities"` for scores already in the range zero to one.
The returned arrays follow score order, including repeated queries for different classes.
Mask resolution and keypoint coordinates are preserved.

For C11 include `vein_queries.h` and link the math library. Supply a buffer of
`vein_instance` values to `vein_select_instances`. Each result's `query` selects the
corresponding mask and pose in the model outputs. The WebAssembly SDK's
`decodeInstances(scores, boxes, {width, height, classes, masks, keypoints})` returns
views of those same per-query arrays. Keep the backing arrays alive while using the views.
Both interfaces accept independent class logits or probabilities.
