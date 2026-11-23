use anyhow::{Context, Result, ensure};
use flate2::read::MultiGzDecoder;
use std::{
    fs::File,
    io::{self, Read},
    path::Path,
    process::{Child, ChildStdout, Command, Stdio},
    sync::mpsc::{self, Receiver},
    thread::{self, JoinHandle},
};

struct Process {
    child: Child,
    stdout: Option<ChildStdout>,
    finished: bool,
}
impl Read for Process {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.finished {
            return Ok(0);
        }
        let n = self.stdout.as_mut().unwrap().read(buf)?;
        if n == 0 {
            self.stdout.take();
            self.finished = true;
            let status = self.child.wait()?;
            if !status.success() {
                return Err(io::Error::other(format!("7z failed: {status}")));
            }
        }
        Ok(n)
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        if !self.finished {
            self.stdout.take();
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}
struct ZipStream {
    rx: Option<Receiver<io::Result<Vec<u8>>>>,
    worker: Option<JoinHandle<()>>,
    block: std::io::Cursor<Vec<u8>>,
}
impl Read for ZipStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            let n = self.block.read(buf)?;
            if n > 0 {
                return Ok(n);
            }
            match self.rx.as_ref().unwrap().recv() {
                Ok(Ok(block)) => self.block = std::io::Cursor::new(block),
                Ok(Err(error)) => return Err(error),
                Err(_) => {
                    if self.worker.take().is_some_and(|w| w.join().is_err()) {
                        return Err(io::Error::other("ZIP worker panicked"));
                    }
                    return Ok(0);
                }
            }
        }
    }
}
impl Drop for ZipStream {
    fn drop(&mut self) {
        self.rx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
pub(super) fn open(path: &Path, sevenzip: &Path) -> Result<Box<dyn Read>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "7z" {
        let mut child = Command::new(sevenzip)
            .args(["e", "-so", "-bd", "-y", "--"])
            .arg(path)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .context("spawn sevenzip")?;
        let stdout = child.stdout.take();
        return Ok(Box::new(Process {
            child,
            stdout,
            finished: false,
        }));
    }
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    if ext == "gz" {
        return Ok(Box::new(MultiGzDecoder::new(file)));
    }
    if ext == "zip" {
        let mut archive = zip::ZipArchive::new(file)?;
        let mut members = Vec::new();
        for i in 0..archive.len() {
            if !archive.by_index(i)?.is_dir() {
                members.push(i);
            }
        }
        ensure!(members.len() == 1, "ZIP must contain exactly one file");
        let index = members[0];
        let (tx, rx) = mpsc::sync_channel(2);
        let worker = thread::spawn(move || {
            let result = (|| -> Result<()> {
                let mut member = archive.by_index(index)?;
                loop {
                    let mut block = vec![0; 256 * 1024];
                    let n = member.read(&mut block)?;
                    if n == 0 {
                        break;
                    }
                    block.truncate(n);
                    if tx.send(Ok(block)).is_err() {
                        return Ok(());
                    }
                }
                Ok(())
            })();
            if let Err(error) = result {
                let _ = tx.send(Err(io::Error::other(format!("{error:#}"))));
            }
        });
        return Ok(Box::new(ZipStream {
            rx: Some(rx),
            worker: Some(worker),
            block: std::io::Cursor::new(Vec::new()),
        }));
    }
    ensure!(
        matches!(ext.as_str(), "txt" | "csv"),
        "unsupported input container: {ext}"
    );
    Ok(Box::new(file))
}
