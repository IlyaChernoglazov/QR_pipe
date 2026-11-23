use super::*;
use std::io::Write;
#[test]
fn zip_single_member_hash_header_u64_and_rejection() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("forts.zip");
    let text = format!(
        "#{FORTS_HEADER}\nSiZ5,F,B,20241230185805503,1892950215158136833,1,101001.00000,1,,\n"
    );
    {
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
        zip.start_file(
            "nested/202501_fut_log.csv",
            zip::write::SimpleFileOptions::default(),
        )
        .unwrap();
        zip.write_all(text.as_bytes()).unwrap();
        zip.finish().unwrap();
    }
    let mut parser = open(&path, None).unwrap();
    let row = parser.next_event().unwrap().unwrap();
    assert_eq!(row.order_id, 1892950215158136833);
    assert_eq!(row.system, Some('F'));
    assert!(parser.next_event().unwrap().is_none());
    for count in [0, 2] {
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
        for i in 0..count {
            zip.start_file(format!("{i}.txt"), zip::write::SimpleFileOptions::default())
                .unwrap();
            zip.write_all(text.as_bytes()).unwrap();
        }
        zip.finish().unwrap();
        assert!(open(&path, None).is_err());
    }
    std::fs::write(&path, "not a zip").unwrap();
    assert!(open(&path, None).is_err());
}
#[cfg(unix)]
#[test]
fn sevenzip_stream_status_and_early_drop() {
    use std::os::unix::fs::PermissionsExt;
    let root = tempfile::tempdir().unwrap();
    let input = root.path().join("with spaces.7z");
    let exe = root.path().join("fake 7z");
    std::fs::write(
        &input,
        format!(
            "#{FORTS_HEADER}\nSiZ5,F,B,20241230185805503,1892950215158136833,1,101001.00000,1,,\n"
        ),
    )
    .unwrap();
    for status in [0, 7] {
        std::fs::write(
            &exe,
            format!("#!/bin/sh\nfor file do :; done\ncat -- \"$file\"\nexit {status}\n"),
        )
        .unwrap();
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut p = open_with_sevenzip(&input, None, &exe).unwrap();
        assert!(p.next_event().unwrap().is_some());
        let result = p.next_event();
        if status == 0 {
            assert!(result.unwrap().is_none());
        } else {
            assert!(format!("{:#}", result.unwrap_err()).contains("7z failed"));
        }
        drop(open_with_sevenzip(&input, None, &exe).unwrap());
    }
    assert!(open_with_sevenzip(&input, None, &root.path().join("missing")).is_err());
}
