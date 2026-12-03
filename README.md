# Panoptes

[![CI](https://github.com/GeoLang/panoptes/actions/workflows/ci.yml/badge.svg)](https://github.com/GeoLang/panoptes/actions)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

Panoptes is a Rust library and CLI for aerial and satellite imagery.
It turns segmentation masks into GeoJSON polygons and can compare images
from two dates for changes.

## Quick Start

For building segmentation, install the CLI from a checkout with ONNX enabled:

```sh
cargo install --path crates/panoptes-cli --features onnx
```

With [ONNX Runtime available](docs/reference.md#inference),
download [the building weights](https://github.com/GeoLang/panoptes/releases/tag/weights-buildings-v1)
into your working directory and run:

```sh
panoptes segment --input image.png --output buildings.geojson --model buildings
```

## Documentation

- [Model weights and limitations](docs/reference.md#model-weights)
- [Running inference over a geoplumb layer](docs/reference.md#from-a-geoplumb-layer)
- [Build and test](docs/reference.md#building)
- [GitHub Pages](https://geolang.github.io/panoptes/)

## License

AGPL-3.0-or-later, see [LICENSE](LICENSE).

Copyright (C) 2026 Grok Image Compression Inc.
