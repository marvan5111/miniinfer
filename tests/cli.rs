//! The command-line `logits` dump, end to end: run the real binary and compare with the numpy reference.

use serde::Deserialize;
use std::path::PathBuf;
use std::process::Command;

#[derive(Deserialize)]
struct Dump {
    ids: Vec<u32>,
    logits: Vec<Vec<f32>>,
}

#[test]
fn logits_command_matches_the_numpy_reference() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/f32_basic");
    let exp: Dump = serde_json::from_str(
        &std::fs::read_to_string(dir.join("expected.json"))
            .unwrap()
            .replace("\"tokens\"", "\"ids\""),
    )
    .unwrap();
    let out = std::env::temp_dir().join("miniinfer_cli_logits.json");
    let ids: Vec<String> = exp.ids.iter().map(|i| i.to_string()).collect();
    let status = Command::new(env!("CARGO_BIN_EXE_miniinfer"))
        .args(["--threads", "2", "logits", "--model"])
        .arg(&dir)
        .args(["--ids", &ids.join(","), "--out"])
        .arg(&out)
        .status()
        .unwrap();
    assert!(status.success());
    let got: Dump = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(got.ids, exp.ids);
    let worst = got
        .logits
        .iter()
        .zip(&exp.logits)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
        .fold(0f32, f32::max);
    assert!(worst < 2e-3, "max diff {worst}");
}
