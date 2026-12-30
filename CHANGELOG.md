# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased] - 2026-12-28

### Added

- building segmentation weights v2, published as the `panoptes-buildings-v2.onnx` asset of
  the `weights-buildings-v2` release: IGN's FLAIR-INC U-Net with a resnet-34 encoder,
  exported by `scripts/export_buildings_v2_onnx.py`

### Changed

- `--model buildings` runs v2 and needs photos with pixels of 0.2 m. v1 runs by its file path
  and is still better in New Zealand

### Removed

- 2026-12-30: the `satellite`, `explain`, `distributed`, `pyramid` and `cog` modules and
  `band_change_stats`, which nothing called.
- 2026-12-30: the command `panoptes change` and `panoptes_raster::change`. The Raster tools of
  viewtopia compare two rasters.

## [Unreleased] - 2026-12-17

### Fixed

- `panoptes segment` wrote an empty GeoJSON file and exited 0 when ONNX inference failed,
  for example with `--tile-size 256` on the published buildings weights. It stops at the
  first failed tile with the error
- the right and bottom edge of an image was not segmented unless the tiles fitted it
  exactly, so buildings there were missing. The last tiles are aligned to the edges
- `panoptes evaluate` scored images of different sizes pixel by pixel in file order, and
  counted a class in neither image as IoU 1 in the mean. `panoptes change` crashed on a
  smaller second image. Both commands refuse images of different sizes, and absent classes
  are left out of the mean

### Changed

- projicio-core is 0.10.0 and geoplumb is locked to 0554a10, which uses the same version, so
  a grid registered with projicio applies to both. The binary had two versions of projicio

## [Unreleased] - 2026-12-12

### Removed

- The `gdal` feature of `panoptes-cli`. geoplumb has no `gdal` layer source any more, so
  a `--layer-file` naming one fails to parse, and no build of panoptes needs a system GDAL

## [Unreleased] - 2026-12-01

### Changed

- geoplumb locked to ef1d3eb, whose `gdal` feature takes the gdal crate from georust/gdal
  c0a6266b9 for GDAL 3.13. A layer reprojected onto `--crs` takes the pixel size
  gdalwarp picks by default as its finest, and a window with no image in the layer's CRS,
  such as latitudes past 90 on `--crs 4326`, fails with geoplumb's reprojection error. A
  `--crs` code missing from projicio's EPSG registry fails before the layer file is read.

## [Unreleased] - 2026-11-28

### Changed

- geoplumb locked to 4414dea and terrano-core to 81d9f75. A COG input with no EPSG CRS
  geokey fails at open, where it was read as EPSG:0. A `--layer-file` layer may use
  geoplumb's `clip_raster` op naming another layer of the same file
- projicio-core locked to c55522a. Layer polygons are georeferenced to EPSG:4326 as PROJ's
  `proj_trans` does, so a vertex outside the area of use of the `--crs` CRS gets a
  longitude and latitude, where `panoptes segment` failed

## [Unreleased] - 2026-11-04

### Fixed

- the landing page said the CLI polygonizes each tile on its own. The CLI polygonizes the
  stitched mask once
- the landing page said "No GDAL" and left out the optional `gdal` feature on the CLI

### Changed

- CI and the release workflow call the reusable workflows in `GeoLang/.github`. The
  `panoptes-<target>.tar.gz` archives are unchanged

## [Unreleased] - 2026-10-29

### Added

- `panoptes segment --layer-file <toml> --layer <name>` reads its image from a geoplumb
  layer, any source and op chain a geoplumb-server layer file names, pulled over `--bbox`
  at `--resolution` on the `--crs` grid (EPSG:3857 by default), with an optional `--time`
  interval. `--resolution` has no default. The layer has to produce the model's band
  count, nodata cells become 0 and the command prints how many there were
- polygons from a layer come out in EPSG:4326 longitude and latitude, georeferenced from
  the grid of the pulled window. `area_px` stays in pixels, and `--input` output stays in
  pixel coordinates
- `panoptes_vector::georeference`, `pixel_to_map` from pixel outlines to grid coordinates
  and `map_coordinates` for any other per-vertex transform
- a `gdal` feature on the CLI, so a layer file can name a `gdal` source. It needs a system
  GDAL, and the default build still has none

### Fixed

- a layer already in `--crs` is read on its own pixel grid. It went through a reproject
  that resampled it onto the web mercator corner grid, which moved a source off that grid
  by up to half a pixel before the model saw it
- a feature across the overlap between tiles comes out as one polygon. Each tile was
  polygonized on its own, so the same feature was written once per tile it touched. Tile
  masks are now stitched, each pixel from the tile whose center is nearest, and traced once

## [Unreleased] - 2026-09-16

### Fixed

- the landing page said 45 tests, the workspace declares 48

## [Unreleased] - 2026-09-01

### Added

- building segmentation weights, published as the `panoptes-buildings-v1.onnx` asset of
  the `weights-buildings-v1` release: unet++ with an efficientnet-b4 encoder, exported
  from the apache-2.0 hugging face model `giswqs/whu-building-unetplusplus-efficientnet-b4`
  and trained on the whu building dataset
- `scripts/export_buildings_onnx.py`, the torch to onnx export that produced the asset
- readme, landing page and `panoptes models` say where the buildings weights come from,
  what they were trained on, and that roads, landcover, vegetation and change still have
  none

### Fixed

- a single-channel ONNX output was thresholded as if it were a probability, but the
  buildings weights emit logits, so `--model buildings` cut at 0.62 probability instead
  of the requested 0.5. A sigmoid now runs before the threshold, and per-pixel confidence
  is a probability rather than a raw logit
- the buildings catalog entry claimed imagenet normalization; the model is trained on
  plain [0, 1] scaling, so predictions through `--model buildings` were fed the wrong
  input range

### Changed

- the buildings catalog entry's `model_path` is `panoptes-buildings-v1.onnx`, resolved
  from the working directory, so `--model buildings` runs onnx once the asset is
  downloaded and falls back to the threshold heuristic until then
- polygonization traces each component's outer boundary along pixel edges instead of
  emitting its bounding box; holes are still filled and simplification is still uncalled

## [Unreleased] - 2026-08-13

### Changed

- readme leads with the experimental label: no trained weights exist, segmentation does
  not work out of the box, and here is exactly what you must supply
- readme documents the model contract, the input and output tensor shapes a `--model`
  file has to have
- segment warns on stderr, naming the model and pointing at the readme, when it falls
  back to the threshold heuristic because no weights exist
- segment warns when the image is smaller than the tile size and the output is empty
- `--engine onnx` with no model file, and an unknown `--model`, point at the readme
- cli help, crate docs and the landing page stop implying a pre-trained model
- readme records that change detection is pixel differencing and that no accuracy number
  exists for anything here
- workspace description says what panoptes does instead of "geospatial monitoring"
- ci runs the onnx inference test: a job installs ONNX Runtime 1.20.1 from the official
  release and runs clippy and the test suite with `--features onnx`, so the end-to-end
  inference path is covered instead of compiling to nothing

## [0.1.0] - 2026-05-30

### Added

- Initial release.
