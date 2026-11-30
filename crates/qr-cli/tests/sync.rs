use serde_json::Value;
use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Output},
};
fn setup(root: &Path) -> (std::path::PathBuf, std::path::PathBuf) {
    let calendar = root.join("calendar.json");
    let map = root.join("map.toml");
    let sessions = serde_json::json!({"trading":true,"sessions":[{"session":"main","start":"09:00","end":"18:50"},{"session":"evening","start":"19:00","end":"23:59","note":"относится к следующему торговому дню"}]});
    let mut days = serde_json::Map::new();
    for date in ["2025-11-05", "2025-11-06", "2025-11-07"] {
        days.insert(date.into(),serde_json::json!({"weekday":"workday","day_type":"workday","sections":{"futures":sessions}}));
    }
    days.insert("2025-11-08".into(),serde_json::json!({"weekday":"Sat","day_type":"weekend","sections":{"futures":{"trading":false,"sessions":[]}}}));
    fs::write(
        &calendar,
        serde_json::to_vec(&serde_json::json!({"meta":{},"days":days})).unwrap(),
    )
    .unwrap();
    fs::write(&map, include_bytes!("../../../config/instruments-map.toml")).unwrap();
    (calendar, map)
}
fn invoke(root: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_qr"))
        .args(["sync", "--raw"])
        .arg(root.join("raw"))
        .arg("--store")
        .arg(root.join("store"))
        .arg("--calendar")
        .arg(root.join("calendar.json"))
        .arg("--section-map")
        .arg(root.join("map.toml"))
        .args(extra)
        .output()
        .unwrap()
}
fn success(out: Output) -> String {
    assert!(
        out.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}
fn forts(dates: &[&str]) -> String {
    let mut text = format!("#{}\n", qr_typea::FORTS_HEADER);
    for (i, ts) in dates.iter().enumerate() {
        text += &format!(
            "SiZ5,F,{},{}{},1,100,1,,\n",
            if i % 2 == 0 { 'B' } else { 'S' },
            ts,
            format_args!(",{}", 1892950215158136833u64 + i as u64)
        );
    }
    text
}
fn manifest(root: &Path, relative: &str) -> Value {
    serde_json::from_slice(
        &fs::read(
            root.join("store/_manifest")
                .join(format!("{relative}.json")),
        )
        .unwrap(),
    )
    .unwrap()
}
#[test]
fn zip_market_plan_skip_changed_missing_force_and_features() {
    let root = tempfile::tempdir().unwrap();
    setup(root.path());
    let year = root.path().join("raw/fx/2025");
    fs::create_dir_all(&year).unwrap();
    let path = year.join("OrderLog20250106.zip");
    let mut zip = zip::ZipWriter::new(fs::File::create(&path).unwrap());
    zip.start_file(
        "OrderLog20250106.txt",
        zip::write::SimpleFileOptions::default(),
    )
    .unwrap();
    zip.write_all(include_bytes!("../../../tests/fixtures/stock.csv"))
        .unwrap();
    zip.finish().unwrap();
    assert!(success(invoke(root.path(), &["--dry-run"])).contains("PLAN\tnew\tfx/2025/"));
    assert!(!root.path().join("store").exists());
    let extra = ["--book", "--features", "1s"];
    assert!(
        success(invoke(root.path(), &extra))
            .contains("SUMMARY\tfx/2025/OrderLog20250106.zip\tdone\t1\t5\t")
    );
    let m = manifest(root.path(), "fx/2025/OrderLog20250106.zip");
    assert_eq!(m["partitions"][0]["market"], "fx");
    assert!(m["partitions"][0]["files"].as_array().unwrap().len() >= 5);
    let before = fs::read(
        root.path()
            .join("store/_manifest/fx/2025/OrderLog20250106.zip.json"),
    )
    .unwrap();
    assert!(success(invoke(root.path(), &extra)).contains("PLAN\tdone\tfx/2025/"));
    assert_eq!(
        before,
        fs::read(
            root.path()
                .join("store/_manifest/fx/2025/OrderLog20250106.zip.json")
        )
        .unwrap()
    );
    assert!(
        success(invoke(
            root.path(),
            &["--book", "--features", "1s", "--force", "--dry-run"]
        ))
        .contains("PLAN\tchanged\t")
    );
    let feature = root
        .path()
        .join("store/features/bar=1s/market=fx/date=2025-01-06/part-0.parquet");
    fs::remove_file(&feature).unwrap();
    assert!(
        success(invoke(
            root.path(),
            &["--book", "--features", "1s", "--dry-run"]
        ))
        .contains("PLAN\tpartial\t")
    );
    success(invoke(root.path(), &extra));
    assert!(feature.is_file());
    let mut file = fs::OpenOptions::new().append(true).open(&path).unwrap();
    file.write_all(b"\n").unwrap();
    drop(file);
    assert!(
        success(invoke(
            root.path(),
            &["--book", "--features", "1s", "--dry-run"]
        ))
        .contains("PLAN\tchanged\t")
    );
    success(invoke(root.path(), &extra));
    assert!(
        success(invoke(root.path(), &["--market", "stock", "--dry-run"])).contains("sources=0")
    );
}
#[test]
fn calendar_multiday_and_changed_source_removes_obsolete_outputs() {
    let root = tempfile::tempdir().unwrap();
    setup(root.path());
    let year = root.path().join("raw/futures/2025");
    fs::create_dir_all(&year).unwrap();
    let path = year.join("month.csv");
    fs::write(
        &path,
        forts(&[
            "20251105100000000",
            "20251105110000000",
            "20251105185800000",
            "20251106100000000",
            "20251106120000000",
            "20251106190000000",
            "20251107100000000",
            "20251107120000000",
        ]),
    )
    .unwrap();
    success(invoke(root.path(), &["--book"]));
    let m = manifest(root.path(), "futures/2025/month.csv");
    assert_eq!(
        m["partitions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["rows"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        [2, 3, 3]
    );
    assert_eq!(m["partitions"][1]["date"], "2025-11-06");
    let report = root
        .path()
        .join("store/reports/market=futures/date=2025-11-07/report.json");
    assert!(report.exists());
    fs::write(&path, forts(&["20251105100000000"])).unwrap();
    success(invoke(root.path(), &["--book"]));
    assert!(!report.exists());
    assert_eq!(
        manifest(root.path(), "futures/2025/month.csv")["partitions"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
}
#[cfg(unix)]
#[test]
fn fallback_sevenzip_partial_resume_and_continue_after_failure() {
    use std::os::unix::fs::PermissionsExt;
    let root = tempfile::tempdir().unwrap();
    setup(root.path());
    let year = root.path().join("raw/futures/2022");
    fs::create_dir_all(&year).unwrap();
    let input = year.join("month.7z");
    let exe = root.path().join("fake sevenzip");
    fs::write(
        &input,
        forts(&[
            "20221102100000000",
            "20221102110000000",
            "20221102184500000",
            "20221104100000000",
            "20221104185800000",
            "20221107100000000",
        ]),
    )
    .unwrap();
    fs::write(
        &exe,
        "#!/bin/sh\nfor file do :; done\nhead -n 6 -- \"$file\"\nexit 9\n",
    )
    .unwrap();
    fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
    let args = ["--sevenzip", exe.to_str().unwrap()];
    let first = invoke(root.path(), &args);
    assert!(!first.status.success());
    let m = manifest(root.path(), "futures/2022/month.7z");
    assert_eq!(m["status"], "partial");
    assert_eq!(m["partitions"].as_array().unwrap().len(), 2);
    let first_day = root
        .path()
        .join("store/reports/market=futures/date=2022-11-02/report.json");
    let modified = fs::metadata(&first_day).unwrap().modified().unwrap();
    fs::write(&exe, "#!/bin/sh\nfor file do :; done\ncat -- \"$file\"\n").unwrap();
    let bad = root.path().join("raw/fx/2025");
    fs::create_dir_all(&bad).unwrap();
    fs::write(bad.join("OrderLog20250106.txt"), "bad header\n").unwrap();
    let resumed = invoke(root.path(), &args);
    assert!(!resumed.status.success());
    assert!(String::from_utf8_lossy(&resumed.stderr).contains("resume skip futures 2022-11-02"));
    let m = manifest(root.path(), "futures/2022/month.7z");
    assert_eq!(m["status"], "done");
    assert_eq!(
        m["partitions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["rows"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        [2, 2, 2]
    );
    assert_eq!(
        modified,
        fs::metadata(first_day).unwrap().modified().unwrap()
    );
    assert!(
        success(invoke(
            root.path(),
            &["--market", "futures", "--sevenzip", exe.to_str().unwrap()]
        ))
        .contains("PLAN\tdone\t")
    );
}
fn forts_ids(events: &[(&str, u64)]) -> String {
    let mut text = format!("#{}\n", qr_typea::FORTS_HEADER);
    for (i, (ts, id)) in events.iter().enumerate() {
        text += &format!(
            "SiZ5,F,{},{},{},1,100,1,,\n",
            if i % 2 == 0 { 'B' } else { 'S' },
            ts,
            id
        );
    }
    text
}
fn boundary_manifests(root: &Path) -> (Value, Value) {
    let out = success(invoke(root, &[]));
    assert!(out.contains("SUMMARY\tfutures/2025/a.csv\tdone"), "{out}");
    assert!(out.contains("SUMMARY\tfutures/2025/b.csv\tdone"), "{out}");
    (
        manifest(root, "futures/2025/a.csv"),
        manifest(root, "futures/2025/b.csv"),
    )
}
fn date_rows(m: &Value) -> Vec<(String, u64)> {
    m["partitions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            (
                p["date"].as_str().unwrap().to_owned(),
                p["rows"].as_u64().unwrap(),
            )
        })
        .collect()
}
/// The evening of the last trading day stored in the previous month's file is
/// attributed to the next trading day. The following source adopts the stored
/// partition fragment and merges it instead of failing on ownership.
#[test]
fn month_boundary_partition_is_adopted_and_merged() {
    let root = tempfile::tempdir().unwrap();
    setup(root.path());
    let year = root.path().join("raw/futures/2025");
    fs::create_dir_all(&year).unwrap();
    fs::write(
        year.join("a.csv"),
        forts_ids(&[
            ("20251105100000000", 1),
            ("20251105120000000", 2),
            ("20251105190000000", 3),
            ("20251105230000000", 4),
        ]),
    )
    .unwrap();
    fs::write(
        year.join("b.csv"),
        forts_ids(&[
            ("20251106100000000", 5),
            ("20251106110000000", 6),
            ("20251106190000000", 7),
            ("20251107100000000", 8),
        ]),
    )
    .unwrap();
    let (a, b) = boundary_manifests(root.path());
    assert_eq!(date_rows(&a), [("2025-11-05".into(), 2)]);
    assert_eq!(
        date_rows(&b),
        [("2025-11-06".into(), 4), ("2025-11-07".into(), 2)]
    );
    // Merged events stay in original order: the adopted evening precedes the
    // new source's stream even though its stored sequence values are higher.
    let file = fs::File::open(
        root.path()
            .join("store/raw_events/market=futures/date=2025-11-06/part-0.parquet"),
    )
    .unwrap();
    let batches = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let ts: Vec<i64> = batches
        .iter()
        .flat_map(|b| {
            b.column_by_name("ts_ns")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::TimestampNanosecondArray>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect();
    assert_eq!(ts.len(), 4);
    assert!(
        ts.windows(2).all(|w| w[0] <= w[1]),
        "merged partition is not chronological: {ts:?}"
    );
    // An unchanged rerun keeps both sources done and neither manifest
    // duplicates the adopted partition.
    let out = success(invoke(root.path(), &[]));
    assert!(out.contains("PLAN\tdone\tfutures/2025/a.csv"));
    assert!(out.contains("PLAN\tdone\tfutures/2025/b.csv"));
    assert_eq!(
        date_rows(&manifest(root.path(), "futures/2025/a.csv")),
        [("2025-11-05".into(), 2)]
    );
    // A forced rerun reproduces the same merged partition without duplicates.
    success(invoke(root.path(), &["--force"]));
    assert_eq!(
        date_rows(&manifest(root.path(), "futures/2025/b.csv")),
        [("2025-11-06".into(), 4), ("2025-11-07".into(), 2)]
    );
}
/// When archives overlap at the boundary evening, duplicated events are
/// skipped so the merged partition is still written once.
#[test]
fn overlapping_month_boundary_archives_deduplicate() {
    let root = tempfile::tempdir().unwrap();
    setup(root.path());
    let year = root.path().join("raw/futures/2025");
    fs::create_dir_all(&year).unwrap();
    fs::write(
        year.join("a.csv"),
        forts_ids(&[
            ("20251105100000000", 1),
            ("20251105120000000", 2),
            ("20251105190000000", 3),
            ("20251105230000000", 4),
        ]),
    )
    .unwrap();
    // The same boundary evening (ids 3,4) also appears in this archive.
    fs::write(
        year.join("b.csv"),
        forts_ids(&[
            ("20251105190000000", 3),
            ("20251105230000000", 4),
            ("20251106100000000", 5),
            ("20251106110000000", 6),
            ("20251106190000000", 7),
            ("20251107100000000", 8),
        ]),
    )
    .unwrap();
    let (a, b) = boundary_manifests(root.path());
    assert_eq!(date_rows(&a), [("2025-11-05".into(), 2)]);
    assert_eq!(
        date_rows(&b),
        [("2025-11-06".into(), 4), ("2025-11-07".into(), 2)]
    );
}
#[test]
fn only_filter_restricts_scanned_sources() {
    let root = tempfile::tempdir().unwrap();
    setup(root.path());
    let year = root.path().join("raw/futures/2025");
    fs::create_dir_all(&year).unwrap();
    fs::write(year.join("a.csv"), forts(&["20251105100000000"])).unwrap();
    fs::write(year.join("b.csv"), forts(&["20251106100000000"])).unwrap();
    let out = success(invoke(root.path(), &["--only", "b.csv", "--dry-run"]));
    assert!(out.contains("PLAN\tnew\tfutures/2025/b.csv"), "{out}");
    assert!(!out.contains("a.csv"), "{out}");
    success(invoke(root.path(), &["--only", "b.csv"]));
    assert_eq!(
        date_rows(&manifest(root.path(), "futures/2025/b.csv")),
        [("2025-11-06".into(), 1)]
    );
}
#[test]
fn unresolved_fallback_eof_retains_completed_days() {
    let root = tempfile::tempdir().unwrap();
    setup(root.path());
    let year = root.path().join("raw/futures/2022");
    fs::create_dir_all(&year).unwrap();
    fs::write(
        year.join("month.csv"),
        forts(&["20221102184459999", "20221102184500000"]),
    )
    .unwrap();
    let output = invoke(root.path(), &[]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("unresolved evening"));
    let m = manifest(root.path(), "futures/2022/month.csv");
    assert_eq!(m["status"], "partial");
    assert_eq!(m["partitions"].as_array().unwrap().len(), 1);
}
