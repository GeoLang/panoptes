use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn write_gray_image(path: &Path, width: usize, pixels: &[u8]) {
    let mut pgm = format!("P5\n{width} {}\n255\n", pixels.len() / width).into_bytes();
    pgm.extend_from_slice(pixels);
    std::fs::write(path, pgm).unwrap();
}

struct ImagePair {
    directory: tempfile::TempDir,
    first: PathBuf,
    second: PathBuf,
}

fn image_pair(first: (usize, &[u8]), second: (usize, &[u8])) -> ImagePair {
    let directory = tempfile::tempdir().unwrap();
    let pair = ImagePair {
        first: directory.path().join("first.pgm"),
        second: directory.path().join("second.pgm"),
        directory,
    };
    write_gray_image(&pair.first, first.0, first.1);
    write_gray_image(&pair.second, second.0, second.1);
    pair
}

fn evaluate(pair: &ImagePair) -> Output {
    Command::new(env!("CARGO_BIN_EXE_panoptes"))
        .args(["evaluate", "--num-classes", "10", "--prediction"])
        .arg(&pair.first)
        .arg("--ground-truth")
        .arg(&pair.second)
        .output()
        .unwrap()
}

#[test]
fn evaluate_leaves_absent_classes_out_of_the_mean() {
    let output = evaluate(&image_pair((4, &[0, 0, 1, 1]), (4, &[0, 1, 1, 1])));
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    // (1/2 + 2/3) / 2
    assert!(stdout.contains("Mean IoU: 0.5833"), "{stdout}");
    assert!(stdout.contains("Class 9 IoU: none"), "{stdout}");
}

#[test]
fn evaluate_refuses_images_of_different_sizes() {
    let output = evaluate(&image_pair((2, &[0; 4]), (4, &[0; 4])));
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("2x2") && stderr.contains("4x1"), "{stderr}");
}

#[test]
fn change_refuses_images_of_different_sizes() {
    let pair = image_pair((4, &[0; 16]), (2, &[0; 4]));
    let output_path = pair.directory.path().join("changes.geojson");
    let output = Command::new(env!("CARGO_BIN_EXE_panoptes"))
        .arg("change")
        .arg("--before")
        .arg(&pair.first)
        .arg("--after")
        .arg(&pair.second)
        .arg("--output")
        .arg(&output_path)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("4x4") && stderr.contains("2x2"), "{stderr}");
    assert!(!output_path.exists());
}
