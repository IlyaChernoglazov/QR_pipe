use anyhow::{Context, Result};
use std::{fs, path::Path};

pub fn publish(source: &Path, destination: &Path) -> Result<()> {
    fs::OpenOptions::new()
        .write(true)
        .open(source)
        .with_context(|| format!("open for sync {}", source.display()))?
        .sync_all()
        .with_context(|| format!("sync {}", source.display()))?;
    fs::rename(source, destination)
        .with_context(|| format!("publish {} -> {}", source.display(), destination.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn read_only_sync_is_access_denied() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("read-only-sync");
        fs::write(&path, b"data").unwrap();
        let error = fs::File::open(path).unwrap().sync_all().unwrap_err();
        assert_eq!(error.raw_os_error(), Some(5));
    }

    #[test]
    fn replaces_file_and_preserves_destination_on_error() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("source");
        let destination = dir.path().join("destination");
        fs::write(&source, b"new").unwrap();
        fs::write(&destination, b"old").unwrap();
        publish(&source, &destination).unwrap();
        assert_eq!(fs::read(&destination).unwrap(), b"new");
        assert!(!source.exists());
        assert!(publish(&source, &destination).is_err());
        assert_eq!(fs::read(&destination).unwrap(), b"new");
        fs::write(&source, b"keep").unwrap();
        assert!(publish(&source, dir.path()).is_err());
        assert_eq!(fs::read(&source).unwrap(), b"keep");
    }
}
