# Panoptes reference

[Project overview](../README.md)

[![CI](https://github.com/GeoLang/panoptes/actions/workflows/ci.yml/badge.svg)](https://github.com/GeoLang/panoptes/actions)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](../LICENSE)

**Rust library and CLI that segments aerial and satellite imagery and writes the result as GeoJSON polygons.**

Segmentation runs an ONNX model, either the published building weights or one you supply. Change detection is pixel differencing. The polygons are traced pixel-edge outlines of connected components, in pixel coordinates for an image file and in EPSG:4326 longitude/latitude for a [geoplumb layer](#from-a-geoplumb-layer), see [Limitations](#limitations).

## Model weights

Building segmentation is the one task with published weights. The asset
`panoptes-buildings-v1.onnx` (80 MB) is attached to the
[`weights-buildings-v1` release](https://github.com/GeoLang/panoptes/releases/tag/weights-buildings-v1).
It is a UNet++ with an EfficientNet-B4 encoder, exported to ONNX opset 17 from the
Hugging Face model
[`giswqs/whu-building-unetplusplus-efficientnet-b4`](https://huggingface.co/giswqs/whu-building-unetplusplus-efficientnet-b4),
whose weights are Apache-2.0. Training data is the WHU Building Dataset, which states no
license and asks to be cited. `scripts/export_buildings_onnx.py <model checkout> <output.onnx>`
rebuilds the file from a checkout of that model, and needs `torch` and
`segmentation_models_pytorch`.

`--model buildings` looks for `panoptes-buildings-v1.onnx` in the current working
directory, not next to the binary. Download the asset there, then:

```bash
panoptes segment --input img.png --output out.geojson --model buildings

# or point at the file wherever it is
panoptes segment --input img.png --output out.geojson --model /path/to/panoptes-buildings-v1.onnx
```

The file was exported with a fixed 512 x 512 input, so keep `--tile-size` at its default
of 512, any other size fails. `--model buildings` scales pixels to `[0, 1]` with a 0.5 threshold and ignores
`--confidence` and `--imagenet-normalize`. The path form reads those flags, so leave
`--imagenet-normalize` off. Either way the build needs `--features onnx` and a local ONNX Runtime >= 1.20. Without a
model file, `--model buildings` falls back to the threshold heuristic and prints a
warning.

The model's upstream author reports IoU 0.9054 and Dice 0.9503 on the 1,228-tile WHU test
set. That is their number, not ours. The training imagery is 0.3 m aerial, so on
lower-resolution imagery (1 m NAIP, say) it still finds large buildings but misses more
small houses.

### Buildings v2

`panoptes-buildings-v2.onnx` (98 MB) is attached to the
[`weights-buildings-v2` release](https://github.com/GeoLang/panoptes/releases/tag/weights-buildings-v2).
panoptes cannot run it: `--model buildings` stays on v1, and v2 has other pixel scaling and
building as class 0, not 1. It is a U-Net with a ResNet-34 encoder, exported from IGN's
[`IGNF/FLAIR-INC_rgb_12cl_resnet34-unet`](https://huggingface.co/IGNF/FLAIR-INC_rgb_12cl_resnet34-unet),
last changed 2024-08-09, Etalab 2.0. The licence of the ImageNet weights IGN started from is
not confirmed.

- input: 1 x 3 x 512 x 512 RGB at 0.2 m, values 0 to 255, minus the mean
  105.08, 110.87, 101.82, divided by the standard deviation 52.17, 45.38, 44.0
- output: 1 x 12 x 512 x 512 logits, the highest is the class, class 0 is building

`scripts/export_buildings_v2_onnx.py <weights.pth> <output.onnx>` rebuilds the file and needs
`torch`, `segmentation_models_pytorch` and `onnxruntime`.

Buildings of 10 m2 and more found at IoU 0.5, each model at the cell size it was made for:

| Places | v2 | v1 |
|---|---|---|
| Chur, Grindelwald, Gouda, Staphorst | 2,057 of 3,839 (54 %) | 823 of 3,839 (21 %) |
| Stoke and Longlands, New Zealand | 1,304 of 2,200 (59 %) | 1,906 of 2,200 (87 %) |

v2 joins neighbouring houses, and 81 % of its results under 50 m2 were false.

Roads, landcover, vegetation and change have no weights, published or planned. `--model`
takes four catalog names, `buildings`, `roads`, `vegetation` and `landcover`, so naming
one of the last three runs a threshold heuristic instead: a smoke test for the tiling,
polygonization and GeoJSON path, not feature extraction, and its output is not a
prediction about the imagery. There is no `change` catalog name to pass to `--model`, the
`panoptes change` command does pixel differencing with no model. To run one of those
tasks, supply your own ONNX segmentation model with
`--model path/to/model.onnx`. [Model contract](#model-contract) states the exact input and
output shapes the file has to have.

## Features

- **Semantic segmentation**: per-pixel classification, driven by the published building weights or an ONNX model you supply
- **Change detection**: pixel differencing between two images, no model involved
- **Vector output**: one traced outline per connected component, written as GeoJSON with `class_id`, `area_px` and `confidence` properties
- **Sliding window**: tiled processing, so the model input is bounded whatever the image size. The CLI overlaps tiles by a quarter of `--tile-size` and has no overlap flag
- **Quality metrics**: IoU, mean IoU and pixel accuracy against a ground-truth mask of the same size. A class in neither mask has no IoU and is left out of the mean
- **No GDAL**: images decode through the Rust `image` crate. Only the `onnx` feature needs a system library, ONNX Runtime

## Architecture

```
panoptes-core       Core types: tensors, model configs, inference traits, metrics
panoptes-raster     Tile I/O, sliding windows, pyramids, change detection
panoptes-vector     Polygonization, simplification, pixel to map coordinates, GeoJSON export
panoptes-models     Model catalog and processing pipeline
panoptes-cli        Command-line interface
```

## Quick Start

```bash
# Segment buildings, with panoptes-buildings-v1.onnx downloaded into this directory
panoptes segment --input image.png --output out.geojson --model buildings

# Run your own ONNX segmentation model (build with --features onnx)
panoptes segment --input image.png --output out.geojson --model path/to/model.onnx

# Detect changes between two dates
panoptes change --before 2022.tif --after 2024.tif --output changes.geojson

# List catalog models and where their weights come from
panoptes models

# Evaluate prediction accuracy
panoptes evaluate --prediction pred.tif --ground-truth gt.tif --num-classes 5
```

## From a geoplumb layer

`--layer-file` reads the image from a [geoplumb](https://github.com/GeoLang/geoplumb)
layer instead of a file: any source and op chain a geoplumb-server layer file can name,
pulled over `--bbox` at `--resolution` on the `--crs` grid, EPSG:3857 unless you pass
another code. A layer file with one local COG:

```toml
[[layer]]
name = "aerial"
source = { kind = "cog", path = "/data/aerial.tif" }
```

```bash
panoptes segment --layer-file layers.toml --layer aerial \
  --bbox 1000000,6000000,1001536,6001536 --resolution 0.3 \
  --output out.geojson --model buildings
```

`--bbox` and `--resolution` are in `--crs` units, and `--resolution` has no default: the
buildings model was trained on 0.3 m imagery and does worse away from it. The layer has
to produce as many bands as the model takes, three for buildings, valued 0 to 255, so a
layer in another range scales itself with a `bandmath` op. Nodata cells become 0 and the
command prints how many there were. `--time start/end` picks the interval of a
time-varying source such as `stac`. A relative
`path` in the layer file resolves against the working directory.

A layer already in `--crs` is read on its own pixel grid. A layer in another CRS is
reprojected with bilinear sampling onto a grid anchored at the web mercator corner for
3857, at -180, 90 for 4326, and at the layer's projected origin for any other CRS.

The output polygons are in EPSG:4326 longitude/latitude, georeferenced from the grid of
the window the layer returned. `area_px` stays in pixels. The `--input` path still writes
pixel coordinates.

## Inference

`panoptes segment` chooses an engine and always reports which one ran:

- `--model path/to.onnx` runs the model through ONNX Runtime (build with `--features onnx`).
- A catalog name (`buildings`, `roads`, ...) runs ONNX only if that model's weights exist
  locally. `buildings` needs `panoptes-buildings-v1.onnx` in the working directory. The
  other names have no weights, so they fall back to the threshold heuristic and say so on
  stderr.
- `--model` defaults to `buildings`, and `--engine` defaults to `auto`.
- `--engine threshold` forces the heuristic. `--engine onnx` requires a model file and
  exits with an error if there is none.

ONNX support is gated behind the `onnx` cargo feature and uses ort's dynamically loaded
runtime. Install ONNX Runtime (>= 1.20) and, if it is not on a standard path, set
`ORT_DYLIB_PATH` to the `libonnxruntime.so`.

Per-polygon `confidence` in the GeoJSON output is the mean model probability over the
polygon's pixels (the threshold engine reports the mean above-threshold intensity).

### Model contract

A `--model` file has to be an ONNX graph that takes one float tensor and returns one
float tensor.

Input: `[1, 3, tile_size, tile_size]` in NCHW order, where `tile_size` is the
`--tile-size` value (default 512). Pixels are scaled to `[0, 1]`, or ImageNet-normalized
if you pass `--imagenet-normalize`. The input is bound by position, so its name does not
matter.

Output, first output of the graph, one of:

- `[1, 1, H, W]` or `[1, H, W]`, read as foreground logits. A sigmoid turns each value
  into a probability, and a pixel is foreground when that probability is at or above
  `--confidence` (default 0.5). Do not put a sigmoid in the graph, it would be applied
  twice.
- `[1, K, H, W]`, read as per-class logits. Softmax over the channel axis, then argmax
  picks the class.

Anything else fails with an unexpected output shape error.

A `--model` path is always treated as a two-class (background, foreground) model, so a
`[1, K, H, W]` output with `K > 2` runs, but only classes 0 and 1 are polygonized and the
rest are dropped. Both classes are written to the GeoJSON, background included, tagged by
`class_id`.

## Limitations

- **The only accuracy number here is the buildings model author's**: IoU 0.9054 on the
  WHU test set, reported upstream and not reproduced by us. Nothing else in this repo has
  been evaluated against a benchmark dataset, and the other catalog entries have no
  weights at all.
- **Outlines are pixel edges and holes are filled.** Polygonization traces each
  connected component's outer boundary along pixel edges, so polygons are stair-stepped
  at pixel resolution and carry no interior rings. A building with a courtyard comes out
  solid. Douglas-Peucker simplification is implemented in `panoptes-vector` and nothing
  calls it.
- There is no multi-resolution or scale-invariant detection. The pyramid builder in
  `panoptes-raster` has no caller: inference runs at one scale and change detection is a
  single-scale pixel difference.
- Tiling bounds the model input, not memory. Loading decodes the whole file into a
  full-image f32 array before any tiling, so a 50k x 50k RGB image needs 30 GB.
- Tile-parallel inference across rayon, with overlap blending on merge, exists in the
  library and has no caller outside its own test. The CLI path runs tiles one after
  another, takes each pixel's class from the tile whose center is nearest, and polygonizes
  the stitched mask once, so a feature across tiles is one polygon.
- Every class is polygonized, background (class 0) included.
- Tiles are whole tiles only. An image smaller than `--tile-size` in either dimension
  yields no tiles at all. The last tile of each row and column is aligned to the image
  edge, so it overlaps its neighbour by more than the others.
- **`--input` output coordinates are pixel space, not world coordinates.** Nothing reads
  an image file's geotransform, so the GeoJSON carries no CRS and its coordinates are
  image row/column values. Reprojecting them is left to the caller. A
  [geoplumb layer](#from-a-geoplumb-layer) writes EPSG:4326 instead.
- COG reading does not decode pixels and nothing reaches it. The module parses the IFD
  chain and tile offsets, and a tile read returns the raw bytes. The compression field
  is recorded and never acted on, so there is no decompression and no pixel decode. It is
  local-file only too, with no HTTP or S3 client. Image loading goes through the `image`
  crate instead, so the CLI never enters this path.
- Satellite preprocessing (DN to TOA, DOS1, pan-sharpening, the spectral indices, band
  compositing) is library code the CLI cannot reach. `SatelliteImage` is constructed nowhere in the workspace,
  including tests, and the only file reader calls `to_rgb8()`, so every image becomes
  3-channel 8-bit RGB and no NIR or SWIR band can enter. The `Sensor` enum is a bare tag
  with no calibration coefficients.
- Object detection exists as a library result type. The threshold and ONNX engines
  produce it for a `TaskType::Detection` config, but no catalog entry or CLI command uses
  that task, and there is no non-maximum suppression.
- `panoptes-raster::explain` provides occlusion sensitivity and a saliency map derived
  from confidence. Grad-CAM is declared in the enum but not implemented.

## Catalog Models

`panoptes-buildings-v1` has published weights, see [Model weights](#model-weights). The
rest are metadata only (input size, classes, thresholds), and no weights exist or are being
trained. `--model roads`, `--model vegetation` and
`--model landcover` run the threshold heuristic. `panoptes-change-v1` only shows up in
`panoptes models` and is not a `--model` value. Use `--model <file.onnx>` to run a
segmentation model you supply.

| Model | Task | Classes | Status |
|-------|------|---------|--------|
| `panoptes-buildings-v1` | Segmentation | background, building | published |
| `panoptes-roads-v1` | Segmentation | background, road | planned |
| `panoptes-landcover-v1` | Segmentation | water, vegetation, bare_soil, built_up, agriculture | planned |
| `panoptes-vegetation-v1` | Segmentation | non_vegetation, trees, shrubs, grass | planned |
| `panoptes-change-v1` | Change Detection | no_change, change | planned |

## Building

```bash
cargo build --release              # core build, no ONNX
cargo build --release --features onnx -p panoptes-cli   # with ONNX inference
```

The release workflow builds without the feature, so the binaries attached to a release
cannot run ONNX. Build from source with `--features onnx` to run a model.

## Testing

```bash
cargo test --all                               # no ONNX
cargo test -p panoptes-models --features onnx  # end-to-end ONNX pipeline test
```

The ONNX test builds a tiny synthetic model in-process and runs it through the real
engine, so it proves the inference path end to end without any weights. It needs a local
ONNX Runtime, which CI installs so the test runs on every push.

## License

AGPL-3.0-or-later, see [LICENSE](../LICENSE).

Copyright (C) 2026 Grok Image Compression Inc.
