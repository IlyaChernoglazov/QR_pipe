use anyhow::{Context, Result, bail, ensure};
use chrono::{NaiveDate, NaiveDateTime};
use qr_core::{Event, PRICE_SCALE, Symbols};
use std::{
    io::{BufRead, BufReader, Read},
    path::Path,
};
mod container;
#[cfg(test)]
mod container_tests;

pub const STOCK_HEADER: &str =
    "NO,SECCODE,BUYSELL,TIME,ORDERNO,ACTION,PRICE,VOLUME,TRADENO,TRADEPRICE";
pub const FORTS_HEADER: &str =
    "SYMBOL,SYSTEM,TYPE,MOMENT,ID,ACTION,PRICE,VOLUME,ID_DEAL,PRICE_DEAL";

pub fn price(s: &str) -> Result<i64> {
    let (negative, s) = match s.strip_prefix('-') {
        Some(s) => (true, s),
        None => (false, s),
    };
    let (whole, fraction) = s.split_once('.').unwrap_or((s, ""));
    ensure!(
        !whole.is_empty() && whole.bytes().all(|b| b.is_ascii_digit()),
        "invalid price"
    );
    ensure!(
        fraction.len() <= 8 && fraction.bytes().all(|b| b.is_ascii_digit()),
        "invalid price precision (maximum 8)"
    );
    let whole: i128 = whole.parse()?;
    let fractional: i128 = if fraction.is_empty() {
        0
    } else {
        fraction.parse()?
    };
    let value = whole
        .checked_mul(PRICE_SCALE as i128)
        .and_then(|v| v.checked_add(fractional * 10_i128.pow(8 - fraction.len() as u32)))
        .context("price overflow")?;
    Ok(i64::try_from(if negative { -value } else { value })?)
}

pub fn time_ns(date: NaiveDate, value: &str) -> Result<i64> {
    ensure!(
        matches!(value.len(), 9 | 12) && value.bytes().all(|b| b.is_ascii_digit()),
        "invalid TIME"
    );
    let h: u32 = value[0..2].parse()?;
    let m: u32 = value[2..4].parse()?;
    let s: u32 = value[4..6].parse()?;
    let fraction: u32 = value[6..].parse()?;
    let nanos = fraction * if value.len() == 9 { 1_000_000 } else { 1_000 };
    utc_ns(
        date.and_hms_nano_opt(h, m, s, nanos)
            .context("invalid clock time")?,
    )
}
fn utc_ns(dt: NaiveDateTime) -> Result<i64> {
    dt.and_utc()
        .timestamp_nanos_opt()
        .and_then(|n| n.checked_sub(3 * 3600 * 1_000_000_000))
        .context("timestamp out of range")
}
pub fn filename_date(path: &Path) -> Option<NaiveDate> {
    let name = path.file_name()?.to_str()?;
    let start = name.find("OrderLog")? + 8;
    NaiveDate::parse_from_str(name.get(start..start + 8)?, "%Y%m%d").ok()
}
pub trait Adapter: Send {
    fn parse(&self, fields: [&str; 10], line: u64, symbols: &mut Symbols) -> Result<Event>;
    fn has_sequence(&self) -> bool;
}
pub struct StockAdapter {
    pub date: NaiveDate,
}
pub struct FortsAdapter;
fn optional<T: std::str::FromStr>(s: &str) -> Result<Option<T>>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    if s.is_empty() {
        Ok(None)
    } else {
        Ok(Some(s.parse()?))
    }
}
fn optional_price(s: &str) -> Result<Option<i64>> {
    if s.is_empty() {
        Ok(None)
    } else {
        Ok(Some(price(s)?))
    }
}
fn side(s: &str) -> char {
    let mut chars = s.chars();
    let first = chars.next().unwrap_or('\0');
    if chars.next().is_some() { '\0' } else { first }
}
impl Adapter for StockAdapter {
    fn has_sequence(&self) -> bool {
        true
    }
    fn parse(&self, f: [&str; 10], line: u64, symbols: &mut Symbols) -> Result<Event> {
        Ok(Event {
            seq: f[0].parse()?,
            symbol: symbols.intern(f[1])?,
            side: side(f[2]),
            ts_ns: time_ns(self.date, f[3])?,
            order_id: f[4].parse()?,
            action: f[5].parse()?,
            price: price(f[6])?,
            volume: f[7].parse()?,
            trade_id: optional(f[8])?,
            trade_price: optional_price(f[9])?,
            system: None,
            flags: 0,
            line,
        })
    }
}
impl Adapter for FortsAdapter {
    fn has_sequence(&self) -> bool {
        false
    }
    fn parse(&self, f: [&str; 10], line: u64, symbols: &mut Symbols) -> Result<Event> {
        ensure!(f[3].len() == 17 && f[3].is_ascii(), "invalid MOMENT");
        ensure!(matches!(f[1], "F" | "C" | "P"), "invalid SYSTEM");
        let date = NaiveDate::parse_from_str(&f[3][..8], "%Y%m%d")?;
        Ok(Event {
            seq: line,
            symbol: symbols.intern(f[0])?,
            side: side(f[2]),
            ts_ns: time_ns(date, &f[3][8..])?,
            order_id: f[4].parse()?,
            action: f[5].parse()?,
            price: price(f[6])?,
            volume: f[7].parse()?,
            trade_id: optional(f[8])?,
            trade_price: optional_price(f[9])?,
            system: f[1].chars().next(),
            flags: 0,
            line,
        })
    }
}
fn fields(line: &str) -> Result<[&str; 10]> {
    let mut fields = [""; 10];
    let mut split = line.split(',');
    for field in &mut fields {
        *field = split.next().context("expected 10 CSV fields")?;
    }
    ensure!(split.next().is_none(), "expected 10 CSV fields");
    Ok(fields)
}
pub struct Parser<R> {
    reader: R,
    adapter: Box<dyn Adapter>,
    buffer: String,
    line: u64,
    pub symbols: Symbols,
}
impl<R: BufRead> Parser<R> {
    pub fn new(mut reader: R, date: Option<NaiveDate>) -> Result<Self> {
        let mut header = String::new();
        ensure!(reader.read_line(&mut header)? > 0, "empty input");
        let adapter: Box<dyn Adapter> = match header
            .trim_end_matches(['\r', '\n'])
            .trim_start_matches('\u{feff}')
            .trim_start_matches('#')
        {
            STOCK_HEADER => Box::new(StockAdapter {
                date: date
                    .context("stock/fx schema requires --date or OrderLogYYYYMMDD filename")?,
            }),
            FORTS_HEADER => Box::new(FortsAdapter),
            _ => bail!("unsupported Type A header"),
        };
        Ok(Self {
            reader,
            adapter,
            buffer: String::new(),
            line: 1,
            symbols: Symbols::default(),
        })
    }
    pub fn has_sequence(&self) -> bool {
        self.adapter.has_sequence()
    }
    pub fn next_event(&mut self) -> Result<Option<Event>> {
        self.buffer.clear();
        if self.reader.read_line(&mut self.buffer)? == 0 {
            return Ok(None);
        }
        self.line += 1;
        let result = fields(self.buffer.trim_end_matches(['\r', '\n']))
            .and_then(|f| self.adapter.parse(f, self.line, &mut self.symbols));
        result
            .map(Some)
            .with_context(|| format!("line {}", self.line))
    }
}
pub fn open(path: &Path, date: Option<NaiveDate>) -> Result<Parser<BufReader<Box<dyn Read>>>> {
    open_with_sevenzip(path, date, Path::new("7z"))
}
pub fn open_with_sevenzip(
    path: &Path,
    date: Option<NaiveDate>,
    sevenzip: &Path,
) -> Result<Parser<BufReader<Box<dyn Read>>>> {
    let reader = container::open(path, sevenzip)?;
    Parser::new(
        BufReader::with_capacity(1024 * 1024, reader),
        date.or_else(|| filename_date(path)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prices() {
        assert_eq!(price("176.1").unwrap(), 17_610_000_000);
        assert_eq!(price("0.000001").unwrap(), 100);
        assert_eq!(price("-1.00000001").unwrap(), -100_000_001);
        for s in ["1.123456789", "", "1e2", "92233720369", "1.2.3"] {
            assert!(price(s).is_err(), "{s}");
        }
    }
    #[test]
    fn times() {
        let d = NaiveDate::from_ymd_opt(2022, 11, 2).unwrap();
        assert_eq!(
            time_ns(d, "100000001272").unwrap(),
            1_667_372_400_001_272_000
        );
        assert_eq!(time_ns(d, "100000001").unwrap(), 1_667_372_400_001_000_000);
        for s in ["240000000", "10000000", "236000000", "abcdefghijkx"] {
            assert!(time_ns(d, s).is_err());
        }
    }
    #[test]
    fn schemas_and_errors() {
        let d = NaiveDate::from_ymd_opt(2022, 11, 2).unwrap();
        let mut p = Parser::new(
            std::io::Cursor::new(include_str!("../../../tests/fixtures/stock.csv")),
            Some(d),
        )
        .unwrap();
        let e = p.next_event().unwrap().unwrap();
        assert_eq!(e.seq, 1);
        assert_eq!(e.price, 160 * PRICE_SCALE);
        let mut p = Parser::new(
            std::io::Cursor::new(include_str!("../../../tests/fixtures/forts.csv")),
            None,
        )
        .unwrap();
        let e = p.next_event().unwrap().unwrap();
        assert_eq!(e.seq, 2);
        assert_eq!(e.system, Some('F'));
        assert_eq!(e.ts_ns, 1_306_857_600_900_000_000);
        assert!(Parser::new(std::io::Cursor::new(""), Some(d)).is_err());
        assert!(Parser::new(std::io::Cursor::new("NO,PRICE\n"), Some(d)).is_err());
        let input = format!("{STOCK_HEADER}\n1,X,B,100000000,1,1,1.123456789,1,,\n");
        let mut p = Parser::new(std::io::Cursor::new(input), Some(d)).unwrap();
        assert!(format!("{:#}", p.next_event().unwrap_err()).contains("line 2"));
    }
}
