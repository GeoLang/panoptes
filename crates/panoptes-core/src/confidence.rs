//! Confidence scoring and quality metrics for predictions.

use ndarray::Zip;

use crate::tensor::{ProbabilityMap, SegmentationMask};

/// Quality metrics for a segmentation prediction.
#[derive(Debug, Clone)]
pub struct QualityMetrics {
    /// Mean confidence across all pixels.
    pub mean_confidence: f32,
    /// Percentage of pixels above the confidence threshold.
    pub high_confidence_ratio: f32,
    /// Number of distinct classes predicted.
    pub classes_present: usize,
    /// Percentage of pixels belonging to each class.
    pub class_distribution: Vec<(u8, f32)>,
}

/// Compute quality metrics for a segmentation result.
pub fn compute_quality(
    mask: &SegmentationMask,
    confidence: &ProbabilityMap,
    threshold: f32,
    num_classes: usize,
) -> QualityMetrics {
    let total_pixels = (mask.shape()[0] * mask.shape()[1]) as f32;
    let mean_confidence = confidence.mean().unwrap_or(0.0);

    let high_confidence_count = confidence.iter().filter(|&&v| v >= threshold).count();
    let high_confidence_ratio = high_confidence_count as f32 / total_pixels;

    let mut class_counts = vec![0u64; num_classes];
    for &class_id in mask.iter() {
        if (class_id as usize) < num_classes {
            class_counts[class_id as usize] += 1;
        }
    }

    let classes_present = class_counts.iter().filter(|&&c| c > 0).count();
    let class_distribution: Vec<(u8, f32)> = class_counts
        .iter()
        .enumerate()
        .filter(|&(_, &count)| count > 0)
        .map(|(id, &count)| (id as u8, count as f32 / total_pixels))
        .collect();

    QualityMetrics {
        mean_confidence,
        high_confidence_ratio,
        classes_present,
        class_distribution,
    }
}

/// Compute Intersection over Union (IoU) between predicted and ground truth masks, None
/// for a class in neither mask. Panics when the masks have different shapes.
pub fn iou(
    predicted: &SegmentationMask,
    ground_truth: &SegmentationMask,
    class_id: u8,
) -> Option<f32> {
    let mut intersection = 0u64;
    let mut union = 0u64;

    Zip::from(predicted).and(ground_truth).for_each(|&p, &g| {
        let p_match = p == class_id;
        let g_match = g == class_id;
        if p_match && g_match {
            intersection += 1;
        }
        if p_match || g_match {
            union += 1;
        }
    });

    (union > 0).then_some(intersection as f32 / union as f32)
}

/// Compute mean IoU across the classes in either mask.
pub fn mean_iou(
    predicted: &SegmentationMask,
    ground_truth: &SegmentationMask,
    num_classes: usize,
) -> Option<f32> {
    let present: Vec<f32> = (0..num_classes)
        .filter_map(|class_id| iou(predicted, ground_truth, class_id as u8))
        .collect();

    (!present.is_empty()).then(|| present.iter().sum::<f32>() / present.len() as f32)
}

/// Compute pixel accuracy. Panics when the masks have different shapes.
pub fn pixel_accuracy(predicted: &SegmentationMask, ground_truth: &SegmentationMask) -> f32 {
    let total = predicted.len();
    let mut correct = 0u64;
    Zip::from(predicted).and(ground_truth).for_each(|p, g| {
        if p == g {
            correct += 1;
        }
    });
    correct as f32 / total as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_quality_metrics() {
        let mask = Array2::from_shape_fn((4, 4), |(y, _)| if y < 2 { 0u8 } else { 1 });
        let conf = Array2::from_elem((4, 4), 0.9_f32);
        let metrics = compute_quality(&mask, &conf, 0.5, 2);
        assert!((metrics.mean_confidence - 0.9).abs() < 0.01);
        assert_eq!(metrics.classes_present, 2);
        assert!((metrics.high_confidence_ratio - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_iou_perfect() {
        let mask = Array2::from_elem((4, 4), 1u8);
        let gt = Array2::from_elem((4, 4), 1u8);
        assert!((iou(&mask, &gt, 1).unwrap() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_iou_no_overlap() {
        let pred = Array2::from_elem((4, 4), 0u8);
        let gt = Array2::from_elem((4, 4), 1u8);
        assert!((iou(&pred, &gt, 1).unwrap() - 0.0).abs() < 1e-5);
    }

    #[test]
    fn mean_iou_leaves_out_the_classes_in_neither_mask() {
        let predicted = ndarray::array![[0u8, 0, 1, 1]];
        let ground_truth = ndarray::array![[0u8, 1, 1, 1]];
        // class 0 overlaps on 1 of 2 pixels, class 1 on 2 of 3
        let expected = (1.0 / 2.0 + 2.0 / 3.0) / 2.0;
        let mean = mean_iou(&predicted, &ground_truth, 10).unwrap();
        assert!((mean - expected).abs() < 1e-6, "{mean}");
        assert_eq!(iou(&predicted, &ground_truth, 5), None);
    }

    #[test]
    fn test_pixel_accuracy() {
        let pred = Array2::from_shape_fn((4, 4), |(y, _)| if y < 2 { 0u8 } else { 1 });
        let gt = Array2::from_shape_fn((4, 4), |(y, _)| if y < 3 { 0u8 } else { 1 });
        // 12 correct (rows 0-1 both 0, row 3 both 1), 4 wrong (row 2: pred=1, gt=0)
        let acc = pixel_accuracy(&pred, &gt);
        assert!((acc - 0.75).abs() < 0.01);
    }
}
