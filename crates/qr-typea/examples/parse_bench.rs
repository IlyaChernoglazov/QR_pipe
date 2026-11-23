use anyhow::{Context, Result};
fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("usage: parse_bench <input>")?;
    let start = std::time::Instant::now();
    let mut parser = qr_typea::open(std::path::Path::new(&path), None)?;
    let mut rows = 0u64;
    while parser.next_event()?.is_some() {
        rows += 1;
    }
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "rows={rows} elapsed={elapsed:.6}s rows/s={:.0} symbols={}",
        rows as f64 / elapsed,
        parser.symbols.names().len()
    );
    Ok(())
}
