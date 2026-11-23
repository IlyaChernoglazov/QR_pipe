use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Output},
};
fn qr(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_qr"))
        .args(args)
        .output()
        .unwrap()
}
fn ingest(input: &Path, out: &Path, extra: &[&str]) -> Output {
    let mut args = vec![
        "ingest",
        input.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ];
    args.extend(extra);
    qr(&args)
}
#[test]
fn plain_gzip_forts_report_and_failure() {
    let root = tempfile::tempdir().unwrap();
    let input = root.path().join("OrderLog20221102.csv");
    fs::write(&input, include_bytes!("../../../tests/fixtures/stock.csv")).unwrap();
    let out = root.path().join("out");
    let result = ingest(&input, &out, &[]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report = out.join("reports/market=stock/date=2022-11-02/report.json");
    let result = qr(&["report", report.to_str().unwrap()]);
    assert!(result.status.success());
    assert!(String::from_utf8_lossy(&result.stdout).contains("rows=5 symbols=2"));
    let before = fs::read(&report).unwrap();
    let gz = root.path().join("orders.gz");
    let mut gzip = flate2::write::GzEncoder::new(
        fs::File::create(&gz).unwrap(),
        flate2::Compression::default(),
    );
    gzip.write_all(include_bytes!("../../../tests/fixtures/stock.csv"))
        .unwrap();
    gzip.finish().unwrap();
    let result = ingest(&gz, &out, &["--date", "2022-11-02"]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(before, fs::read(&report).unwrap());
    fs::write(&input, "NO,INVALID\n").unwrap();
    assert!(!ingest(&input, &out, &[]).status.success());
    assert_eq!(before, fs::read(&report).unwrap());
    let forts = root.path().join("forts.csv");
    fs::write(&forts, include_bytes!("../../../tests/fixtures/forts.csv")).unwrap();
    let result = ingest(&forts, &out, &[]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(
        out.join("reports/market=futures/date=2011-05-31/report.json")
            .exists()
    );
    assert!(
        !ingest(&forts, &out, &["--market", "stock"])
            .status
            .success()
    );
    assert!(
        !ingest(&forts, &out, &["--date", "2022-11-02"])
            .status
            .success()
    );
    fs::write(&input, format!("{}\n", qr_typea::STOCK_HEADER)).unwrap();
    assert!(ingest(&input, &out, &["--market", "fx"]).status.success());
    fs::write(&gz, b"not gzip").unwrap();
    assert!(
        !ingest(&gz, &out, &["--date", "2022-11-02"])
            .status
            .success()
    );
    assert!(
        !qr(&["report", root.path().join("missing").to_str().unwrap()])
            .status
            .success()
    );
}

#[test]
fn book_one_pass_raw_replay_and_errors() {
    let root = tempfile::tempdir().unwrap();
    let input = root.path().join("OrderLog20221102.csv");
    fs::write(&input, include_bytes!("../../../tests/fixtures/stock.csv")).unwrap();
    let out = root.path().join("onepass");
    let result = ingest(
        &input,
        &out,
        &["--book", "--levels", "2", "--snapshot-ms", "1000"],
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report_path = out.join("reports/market=stock/date=2022-11-02/report.json");
    let report = qr_store::read_report(&report_path).unwrap();
    assert_eq!(report.lob["MVID"].market_unfilled, 1);
    assert_eq!(report.lob["MVID"].hidden_fills, 1);
    assert_eq!(report.lob["MOEX"].hidden_fills, 1);
    let replay = root.path().join("replay");
    let result = qr(&[
        "book",
        out.join("raw_events").to_str().unwrap(),
        "--out",
        replay.to_str().unwrap(),
        "--levels",
        "2",
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let replay_report =
        qr_store::read_report(&replay.join("reports/market=stock/date=2022-11-02/report.json"))
            .unwrap();
    for name in ["MVID", "MOEX"] {
        assert_eq!(report.lob[name].events, replay_report.lob[name].events);
        assert_eq!(
            report.lob[name].hidden_fills,
            replay_report.lob[name].hidden_fills
        );
        assert_eq!(report.lob[name].top_rows, replay_report.lob[name].top_rows);
        assert_eq!(
            report.lob[name].snapshot_rows,
            replay_report.lob[name].snapshot_rows
        );
    }
    let direct = root.path().join("direct");
    let result = qr(&[
        "book",
        input.to_str().unwrap(),
        "--out",
        direct.to_str().unwrap(),
        "--levels",
        "2",
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(!direct.join("raw_events").exists());
    let before = fs::read(&report_path).unwrap();
    for args in [
        ["--snapshot-ms", "0"],
        ["--levels", "0"],
        ["--snapshot-ms", "18446744073709551615"],
    ] {
        let result = ingest(&input, &out, &["--book", args[0], args[1]]);
        assert!(!result.status.success());
        assert_eq!(before, fs::read(&report_path).unwrap());
    }
    let empty = root.path().join("empty");
    fs::create_dir(&empty).unwrap();
    assert!(
        !qr(&[
            "book",
            empty.to_str().unwrap(),
            "--out",
            out.to_str().unwrap()
        ])
        .status
        .success()
    );
}

#[test]
fn calendar_cli_maps_outside_coverage_and_raw_replay() {
    let root = tempfile::tempdir().unwrap();
    let calendar = root.path().join("schedule.json");
    let mut json = Vec::new();
    std::io::Read::read_to_end(
        &mut flate2::read::GzDecoder::new(
            &include_bytes!("../../../tests/fixtures/moex_schedule.json.gz")[..],
        ),
        &mut json,
    )
    .unwrap();
    fs::write(&calendar, json).unwrap();
    let input = root.path().join("OrderLog20251105.csv");
    fs::write(&input,format!("{}\n1,SBER,B,095500000000,1,1,100,1,,\n2,SBER,S,095500000000,2,1,90,1,,\n3,SU26238RMFS4,B,095500000000,3,1,100,1,,\n4,SU26238RMFS4,S,095500000000,4,1,90,1,,\n",qr_typea::STOCK_HEADER)).unwrap();
    let out = root.path().join("default");
    let result = ingest(&input, &out, &["--calendar", calendar.to_str().unwrap()]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let path = out.join("reports/market=stock/date=2025-11-05/report.json");
    let report = qr_store::read_report(&path).unwrap();
    assert_eq!(report.lob["SBER"].crossed_by_phase["opening_auction"], 1);
    assert_eq!(report.lob["SBER"].crossed_continuous_batches, 0);
    assert_eq!(report.lob["SU26238RMFS4"].crossed_continuous_batches, 1);
    let map = root.path().join("instruments.json");
    fs::write(&map, r#"{"symbols":{"SBER":"bonds"}}"#).unwrap();
    let custom = root.path().join("custom");
    let result = qr(&[
        "book",
        out.join("raw_events").to_str().unwrap(),
        "--out",
        custom.to_str().unwrap(),
        "--calendar",
        calendar.to_str().unwrap(),
        "--section-map",
        map.to_str().unwrap(),
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report =
        qr_store::read_report(&custom.join("reports/market=stock/date=2025-11-05/report.json"))
            .unwrap();
    assert_eq!(report.lob["SBER"].crossed_continuous_batches, 1);
    let old = root.path().join("OrderLog20221102.csv");
    fs::write(&old, include_bytes!("../../../tests/fixtures/stock.csv")).unwrap();
    let result = ingest(&old, &out, &["--calendar", calendar.to_str().unwrap()]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(String::from_utf8_lossy(&result.stderr).contains("outside calendar coverage"));
    assert!(String::from_utf8_lossy(&result.stderr).contains("phase=Unknown"));
    assert!(
        !ingest(&input, &out, &["--section-map", map.to_str().unwrap()])
            .status
            .success()
    );
}

#[test]
fn pipeline_keeps_packets_across_batches_and_preserves_outputs_on_failure() {
    let root = tempfile::tempdir().unwrap();
    let input = root.path().join("OrderLog20221102.csv");
    let out = root.path().join("out");
    let mut csv = format!("{}\n", qr_typea::STOCK_HEADER);
    for seq in 1..8192 {
        csv.push_str(&format!("{seq},X,B,100000001272,{seq},1,10,1,,\n"));
    }
    csv.push_str("8192,X,S,100000001272,8192,1,9,1,,\n8193,X,S,100000001272,8192,2,9,1,7,9\n8194,X,B,100000001272,1,2,10,1,7,9\n8195,Y,B,100000001272,1,1,5,1,,\n");
    fs::write(&input, &csv).unwrap();
    let result = ingest(&input, &out, &["--book"]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report_path = out.join("reports/market=stock/date=2022-11-02/report.json");
    let report = qr_store::read_report(&report_path).unwrap();
    assert_eq!(report.rows, 8195);
    assert_eq!(report.lob["X"].crossed_batches, 0);
    assert_eq!(report.lob["X"].orders_live, 8190);
    assert_eq!(report.lob["Y"].orders_live, 1);
    assert_eq!(report.lob["X"].top_rows, 1);
    assert!(report.anomalies.is_empty());
    let saved: Vec<_> = ["raw_events", "top_of_book", "lob_snapshots", "reports"]
        .into_iter()
        .map(|kind| {
            let name = if kind == "reports" {
                "report.json"
            } else {
                "part-0.parquet"
            };
            let path = out
                .join(kind)
                .join("market=stock/date=2022-11-02")
                .join(name);
            let bytes = fs::read(&path).unwrap();
            (path, bytes)
        })
        .collect();
    fs::write(&input, format!("{csv}invalid\n")).unwrap();
    let result = ingest(&input, &out, &["--book"]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("line 8197"));
    for (path, bytes) in &saved {
        assert_eq!(&fs::read(path).unwrap(), bytes);
    }
    let overflow = csv.replacen(
        "1,X,B,100000001272,1,1,10,1,,",
        "1,X,B,100000001272,1,1,10,9223372036854775807,,",
        1,
    );
    fs::write(&input, overflow).unwrap();
    let result = ingest(&input, &out, &["--book"]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("level quantity overflow"));
    for (path, bytes) in &saved {
        assert_eq!(&fs::read(path).unwrap(), bytes);
    }
    fs::write(&input, format!("{}\n", qr_typea::STOCK_HEADER)).unwrap();
    let result = ingest(&input, &out, &["--book"]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report = qr_store::read_report(&report_path).unwrap();
    assert_eq!(report.rows, 0);
    assert!(report.lob.is_empty());
}
