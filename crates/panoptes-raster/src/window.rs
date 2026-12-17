//! Sliding window — extract overlapping tiles from large images.

use panoptes_core::tensor::ImageTensor;

use crate::tile::Tile;

/// Configuration for sliding window extraction.
#[derive(Debug, Clone)]
pub struct WindowConfig {
    /// Tile width in pixels.
    pub tile_width: usize,
    /// Tile height in pixels.
    pub tile_height: usize,
    /// Overlap in pixels (stride = tile_size - overlap).
    pub overlap: usize,
}

impl WindowConfig {
    pub fn new(tile_size: usize, overlap: usize) -> Self {
        Self {
            tile_width: tile_size,
            tile_height: tile_size,
            overlap,
        }
    }

    /// Compute the stride (step size).
    pub fn stride_x(&self) -> usize {
        self.tile_width - self.overlap
    }

    pub fn stride_y(&self) -> usize {
        self.tile_height - self.overlap
    }
}

fn tile_origins(image_length: usize, tile_length: usize, stride: usize) -> Vec<usize> {
    let Some(last) = image_length.checked_sub(tile_length) else {
        return Vec::new();
    };
    let mut origins: Vec<usize> = (0..last).step_by(stride).collect();
    origins.push(last);
    origins
}

/// Extract tiles from a large image using a sliding window. The last tile of each row and
/// column is aligned to the image edge.
pub fn extract_tiles(image: &ImageTensor, config: &WindowConfig) -> Vec<Tile> {
    let shape = image.shape();
    let (_, img_h, img_w) = (shape[0], shape[1], shape[2]);
    let mut tiles = Vec::new();

    let columns = tile_origins(img_w, config.tile_width, config.stride_x());
    for y in tile_origins(img_h, config.tile_height, config.stride_y()) {
        for &x in &columns {
            let tile_data = image
                .slice(ndarray::s![
                    ..,
                    y..y + config.tile_height,
                    x..x + config.tile_width
                ])
                .to_owned();

            tiles.push(Tile {
                data: tile_data,
                origin_x: x as u32,
                origin_y: y as u32,
                source_width: img_w as u32,
                source_height: img_h as u32,
            });
        }
    }

    tiles
}

/// Compute number of tiles that will be generated.
pub fn tile_count(img_width: usize, img_height: usize, config: &WindowConfig) -> usize {
    let columns = tile_origins(img_width, config.tile_width, config.stride_x());
    let rows = tile_origins(img_height, config.tile_height, config.stride_y());
    rows.len() * columns.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    #[test]
    fn test_extract_tiles_no_overlap() {
        let image = Array3::zeros((3, 128, 128));
        let config = WindowConfig::new(64, 0);
        let tiles = extract_tiles(&image, &config);
        assert_eq!(tiles.len(), 4); // 2x2 grid
        assert_eq!(tiles[0].origin_x, 0);
        assert_eq!(tiles[0].origin_y, 0);
        assert_eq!(tiles[1].origin_x, 64);
        assert_eq!(tiles[3].origin_x, 64);
        assert_eq!(tiles[3].origin_y, 64);
    }

    #[test]
    fn test_extract_tiles_with_overlap() {
        let image = Array3::zeros((3, 128, 128));
        let config = WindowConfig::new(64, 32);
        let tiles = extract_tiles(&image, &config);
        // stride = 32, so (128-64)/32 + 1 = 3 per axis = 9 tiles
        assert_eq!(tiles.len(), 9);
    }

    #[test]
    fn the_last_tiles_end_at_the_right_and_bottom_edge() {
        let image = Array3::zeros((1, 700, 1000));
        let config = WindowConfig::new(512, 128);
        let tiles = extract_tiles(&image, &config);
        let origins: Vec<(u32, u32)> = tiles.iter().map(|t| (t.origin_x, t.origin_y)).collect();
        assert_eq!(
            origins,
            vec![(0, 0), (384, 0), (488, 0), (0, 188), (384, 188), (488, 188)]
        );
        assert_eq!(tile_count(1000, 700, &config), 6);
        assert_eq!(tile_count(1000, 511, &config), 0);
    }

    #[test]
    fn test_tile_count() {
        let config = WindowConfig::new(64, 0);
        assert_eq!(tile_count(128, 128, &config), 4);
        assert_eq!(tile_count(256, 256, &config), 16);
    }
}
