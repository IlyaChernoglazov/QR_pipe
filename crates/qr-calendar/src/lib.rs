use anyhow::{Context, Result, ensure};
use chrono::{DateTime, NaiveDate, Timelike, Utc};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt, fs::File, io::BufReader, path::Path, sync::Arc};

pub mod instruments;
pub use instruments::InstrumentsMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Section {
    Shares,
    Bonds,
    Money,
    Fx,
    Metals,
    Futures,
}
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    #[default]
    Unknown,
    Closed,
    OpeningAuction,
    Continuous(Arc<str>),
    ClosingAuction,
    Clearing,
    Break,
}
impl Phase {
    pub fn is_tradable(&self) -> bool {
        matches!(self, Self::Continuous(_))
    }
    pub fn label(&self) -> String {
        match self {
            Self::Unknown => "unknown".into(),
            Self::Closed => "closed".into(),
            Self::OpeningAuction => "opening_auction".into(),
            Self::ClosingAuction => "closing_auction".into(),
            Self::Clearing => "clearing".into(),
            Self::Break => "break".into(),
            Self::Continuous(name) => format!("continuous:{name}"),
        }
    }
}
pub fn is_tradable(phase: &Phase) -> bool {
    phase.is_tradable()
}
#[derive(Debug, Deserialize)]
pub struct SessionBreak {
    pub name: String,
    pub start: String,
    pub end: String,
    #[serde(skip)]
    pub unknown_time: bool,
    #[serde(skip)]
    range: Option<(u32, u32)>,
}
#[derive(Debug, Deserialize)]
pub struct Session {
    pub session: String,
    pub start: String,
    pub end: String,
    #[serde(default)]
    pub breaks: Vec<SessionBreak>,
    pub note: Option<String>,
    #[serde(skip)]
    pub unknown_time: bool,
    #[serde(skip)]
    range: Option<(u32, u32)>,
    #[serde(skip)]
    phase: Phase,
}
#[derive(Debug, Deserialize)]
pub struct SectionSessions {
    pub trading: bool,
    pub session_type: Option<String>,
    #[serde(default)]
    pub sessions: Vec<Session>,
    pub note: Option<String>,
}
#[derive(Debug, Deserialize)]
pub struct Day {
    pub weekday: String,
    pub day_type: String,
    pub sections: BTreeMap<Section, SectionSessions>,
}
#[derive(Debug)]
pub struct Calendar {
    pub meta: serde_json::Value,
    days: BTreeMap<NaiveDate, Day>,
    clearing_boundaries: BTreeMap<Section, Vec<i64>>,
    min: NaiveDate,
    max: NaiveDate,
}
fn clearing_boundaries(mut intervals: Vec<(i64, i64)>) -> Vec<i64> {
    intervals.sort_unstable();
    let mut edges = Vec::new();
    for (start, end) in intervals {
        match edges.last_mut() {
            Some(last_end) if start <= *last_end => *last_end = (*last_end).max(end),
            _ => edges.extend([start, end]),
        }
    }
    edges
}
#[derive(Debug, PartialEq, Eq)]
pub enum LookupError {
    OutsideCoverage {
        date: NaiveDate,
        min: NaiveDate,
        max: NaiveDate,
    },
    MissingDate(NaiveDate),
    MissingSection {
        date: NaiveDate,
        section: Section,
    },
    NoNextTradingDay(NaiveDate),
}
impl fmt::Display for LookupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutsideCoverage { date, min, max } => {
                write!(f, "date {date} outside calendar coverage {min}..{max}")
            }
            Self::MissingDate(date) => write!(f, "date {date} missing from calendar"),
            Self::MissingSection { date, section } => {
                write!(f, "section {section:?} missing on {date}")
            }
            Self::NoNextTradingDay(date) => write!(
                f,
                "next trading day after {date} is outside available calendar"
            ),
        }
    }
}
impl std::error::Error for LookupError {}
pub fn msk_date(ts_ns: i64) -> NaiveDate {
    (DateTime::<Utc>::from_timestamp_nanos(ts_ns) + chrono::Duration::hours(3)).date_naive()
}
fn clock(value: &str) -> Option<u32> {
    let mut parts = value.split(':');
    let hour = parts.next()?;
    let minute = parts.next()?;
    let second = parts.next();
    if hour.len() != 2
        || minute.len() != 2
        || second.is_some_and(|s| s.len() != 2)
        || parts.next().is_some()
    {
        return None;
    }
    if !value.bytes().all(|b| b.is_ascii_digit() || b == b':') {
        return None;
    }
    let h: u32 = hour.parse().ok()?;
    let m: u32 = minute.parse().ok()?;
    let s: u32 = second.unwrap_or("00").parse().ok()?;
    if h == 24 && m == 0 && s == 0 {
        return Some(86400);
    }
    (h < 24 && m < 60 && s < 60).then_some(h * 3600 + m * 60 + s)
}
fn range(start: &str, end: &str) -> Option<(u32, u32)> {
    let a = clock(start)?;
    let b = clock(end)?;
    (a < b).then_some((a, b))
}
fn maybe_contains(start: &str, end: &str, second: u32) -> bool {
    second >= clock(start).unwrap_or(0) && second < clock(end).unwrap_or(86400)
}
fn session_phase(name: &str) -> Phase {
    if name.contains("opening_auction") {
        Phase::OpeningAuction
    } else if name.contains("closing_auction") {
        Phase::ClosingAuction
    } else if name.contains("clearing") {
        Phase::Clearing
    } else if name.contains("break") {
        Phase::Break
    } else if matches!(
        name,
        "main" | "morning" | "evening" | "weekend_session" | "negotiated_and_OTC_CCP"
    ) {
        Phase::Continuous(Arc::from(name))
    } else {
        Phase::Unknown
    }
}
fn priority(phase: &Phase) -> u8 {
    match phase {
        Phase::Clearing | Phase::Break => 50,
        Phase::OpeningAuction | Phase::ClosingAuction => 40,
        Phase::Unknown => 30,
        Phase::Continuous(_) => 10,
        Phase::Closed => 0,
    }
}
fn choose<'a>(best: &mut Option<(&'a str, Phase)>, name: &'a str, phase: Phase) {
    if best.as_ref().is_none_or(|(n, p)| {
        priority(&phase) > priority(p) || (priority(&phase) == priority(p) && name < *n)
    }) {
        *best = Some((name, phase));
    }
}
fn session_rank(session: &Session) -> (std::cmp::Reverse<u8>, &str) {
    let phase = if session.unknown_time {
        &Phase::Unknown
    } else {
        &session.phase
    };
    (std::cmp::Reverse(priority(phase)), session.session.as_str())
}
fn next_day_note(note: Option<&str>) -> bool {
    note.is_some_and(|s| s.contains("следующ") && s.contains("торгов"))
}
fn current_day_note(note: Option<&str>) -> bool {
    note.is_some_and(|s| s.contains("текущ") && s.contains("торгов"))
}
impl Calendar {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_reader(BufReader::new(
            File::open(path.as_ref())
                .with_context(|| format!("open calendar {}", path.as_ref().display()))?,
        ))
    }
    pub fn from_reader(reader: impl std::io::Read) -> Result<Self> {
        #[derive(Deserialize)]
        struct Source {
            meta: serde_json::Value,
            days: BTreeMap<String, Day>,
        }
        let source: Source = serde_json::from_reader(reader)?;
        let mut days = BTreeMap::new();
        let mut clearings: BTreeMap<Section, Vec<(i64, i64)>> = BTreeMap::new();
        for (date, mut day) in source.days {
            let date = NaiveDate::parse_from_str(&date, "%Y-%m-%d")?;
            let midnight = date.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp() - 3 * 3600;
            for (&section, schedule) in &mut day.sections {
                for session in &mut schedule.sessions {
                    session.range = range(&session.start, &session.end);
                    session.unknown_time = session.range.is_none();
                    session.phase = session_phase(&session.session);
                    if schedule.trading
                        && session.phase == Phase::Clearing
                        && let Some((start, end)) = session.range
                    {
                        clearings
                            .entry(section)
                            .or_default()
                            .push((midnight + i64::from(start), midnight + i64::from(end)));
                    }
                    for pause in &mut session.breaks {
                        pause.range = range(&pause.start, &pause.end);
                        pause.unknown_time = pause.range.is_none();
                        if schedule.trading
                            && pause.name.contains("clearing")
                            && let Some((start, end)) = pause.range
                        {
                            clearings
                                .entry(section)
                                .or_default()
                                .push((midnight + i64::from(start), midnight + i64::from(end)));
                        }
                    }
                }
            }
            days.insert(date, day);
        }
        ensure!(!days.is_empty(), "calendar has no days");
        let min = *days.first_key_value().unwrap().0;
        let max = *days.last_key_value().unwrap().0;
        Ok(Self {
            meta: source.meta,
            days,
            clearing_boundaries: clearings
                .into_iter()
                .map(|(section, intervals)| (section, clearing_boundaries(intervals)))
                .collect(),
            min,
            max,
        })
    }
    pub fn coverage(&self) -> (NaiveDate, NaiveDate) {
        (self.min, self.max)
    }
    pub fn sessions(
        &self,
        date: NaiveDate,
        section: Section,
    ) -> std::result::Result<&SectionSessions, LookupError> {
        if date < self.min || date > self.max {
            return Err(LookupError::OutsideCoverage {
                date,
                min: self.min,
                max: self.max,
            });
        }
        self.days
            .get(&date)
            .ok_or(LookupError::MissingDate(date))?
            .sections
            .get(&section)
            .ok_or(LookupError::MissingSection { date, section })
    }
    /// Calculation segment changes at both ends of a scheduled clearing, even without events.
    pub fn clearing_segment(
        &self,
        section: Section,
        ts_ns: i64,
    ) -> std::result::Result<usize, LookupError> {
        self.sessions(msk_date(ts_ns), section)?;
        let second = ts_ns.div_euclid(1_000_000_000);
        Ok(self
            .clearing_boundaries
            .get(&section)
            .map_or(0, |edges| edges.partition_point(|&edge| edge <= second)))
    }
    /// Exclusive endpoint of the known scheduled segment containing this timestamp.
    pub fn calculation_segment_end(
        &self,
        section: Section,
        ts_ns: i64,
    ) -> std::result::Result<Option<i64>, LookupError> {
        let local = DateTime::<Utc>::from_timestamp_nanos(ts_ns) + chrono::Duration::hours(3);
        let schedule = self.sessions(local.date_naive(), section)?;
        if !schedule.trading {
            return Ok(None);
        }
        let sec = local.num_seconds_from_midnight();
        let bounds = |start: &str, end: &str, range: Option<(u32, u32)>| {
            range.unwrap_or((clock(start).unwrap_or(0), clock(end).unwrap_or(86400)))
        };
        let pauses = schedule.sessions.iter().flat_map(|s| s.breaks.iter());
        if pauses.clone().any(|p| {
            let (a, b) = bounds(&p.start, &p.end, p.range);
            a <= sec && sec < b
        }) {
            return Ok(None);
        }
        let session = schedule
            .sessions
            .iter()
            .filter(|s| {
                let (a, b) = bounds(&s.start, &s.end, s.range);
                a <= sec && sec < b
            })
            .min_by(|a, b| session_rank(a).cmp(&session_rank(b)));
        let Some(session) = session else {
            return Ok(None);
        };
        if matches!(
            session.phase,
            Phase::Clearing | Phase::Break | Phase::Unknown
        ) {
            return Ok(None);
        }
        let Some((_, mut end)) = session.range else {
            return Ok(None);
        };
        for other in &schedule.sessions {
            let (start, _) = bounds(&other.start, &other.end, other.range);
            if start > sec && session_rank(other) <= session_rank(session) {
                end = end.min(start);
            }
        }
        for pause in pauses {
            let (start, _) = bounds(&pause.start, &pause.end, pause.range);
            if start > sec {
                end = end.min(start);
            }
        }
        let end =
            (i128::from(ts_ns.div_euclid(1_000_000_000)) + i128::from(end - sec)) * 1_000_000_000;
        Ok(i64::try_from(end).ok())
    }
    pub fn phase(&self, section: Section, ts_ns: i64) -> std::result::Result<Phase, LookupError> {
        let local = DateTime::<Utc>::from_timestamp_nanos(ts_ns) + chrono::Duration::hours(3);
        let sessions = self.sessions(local.date_naive(), section)?;
        if !sessions.trading {
            return Ok(Phase::Closed);
        }
        let sec = local.num_seconds_from_midnight();
        let mut best: Option<(&str, Phase)> = None;
        for s in &sessions.sessions {
            if s.range.is_some_and(|(a, b)| a <= sec && sec < b) {
                choose(&mut best, &s.session, s.phase.clone());
            } else if s.unknown_time && maybe_contains(&s.start, &s.end, sec) {
                choose(&mut best, &s.session, Phase::Unknown);
            }
            for pause in &s.breaks {
                if pause.range.is_some_and(|(a, b)| a <= sec && sec < b) {
                    choose(
                        &mut best,
                        &pause.name,
                        if pause.name.contains("clearing") {
                            Phase::Clearing
                        } else {
                            Phase::Break
                        },
                    );
                } else if pause.unknown_time && maybe_contains(&pause.start, &pause.end, sec) {
                    choose(&mut best, &pause.name, Phase::Unknown);
                }
            }
        }
        Ok(best.map_or(Phase::Closed, |(_, p)| p))
    }
    pub fn trading_day(
        &self,
        section: Section,
        ts_ns: i64,
    ) -> std::result::Result<Option<NaiveDate>, LookupError> {
        let date = msk_date(ts_ns);
        let phase = self.phase(section, ts_ns)?;
        let sessions = self.sessions(date, section)?;
        let local = DateTime::<Utc>::from_timestamp_nanos(ts_ns) + chrono::Duration::hours(3);
        let sec = local.num_seconds_from_midnight();
        let ets = sessions
            .sessions
            .iter()
            .any(|s| s.session == "evening" && current_day_note(s.note.as_deref()));
        let futures_next = section == Section::Futures
            && sessions.trading
            && sessions
                .sessions
                .iter()
                .filter_map(|s| {
                    let (start, end) = s.range?;
                    match (ets, s.session.as_str()) {
                        (true, "evening") => Some(end),
                        (false, "main") => Some(end),
                        (false, "evening_clearing" | "evening") => Some(start),
                        _ => None,
                    }
                })
                .min()
                .is_some_and(|cutoff| sec >= cutoff);
        if !futures_next && matches!(phase, Phase::Closed | Phase::Unknown) {
            return Ok(None);
        }
        let next = futures_next
            || next_day_note(sessions.note.as_deref())
            || sessions.sessions.iter().any(|s| {
                s.range.is_some_and(|(a, b)| a <= sec && sec < b)
                    && next_day_note(s.note.as_deref())
            });
        if !next {
            return Ok(Some(date));
        }
        let mut day = date;
        while let Some(d) = day.succ_opt() {
            day = d;
            if day > self.max {
                break;
            }
            let s = self.sessions(day, section)?;
            if s.trading && s.session_type.as_deref() != Some("weekend_session") {
                return Ok(Some(day));
            }
        }
        Err(LookupError::NoNextTradingDay(date))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calculation_segments_follow_clearing_starts_and_ends() {
        let calendar = Calendar::from_reader(
            br#"{"meta":{},"days":{"2025-11-05":{"weekday":"Wed","day_type":"workday",
            "sections":{"futures":{"trading":true,"sessions":[
                {"session":"main","start":"10:00","end":"16:00","breaks":[
                    {"name":"clearing","start":"13:00","end":"13:02"}]},
                {"session":"clearing","start":"13:01","end":"13:03"},
                {"session":"break","start":"14:00","end":"14:05"}]}}}}}"#
                .as_slice(),
        )
        .unwrap();
        let day = NaiveDate::from_ymd_opt(2025, 11, 5).unwrap();
        let start = day
            .and_hms_opt(10, 0, 0)
            .unwrap()
            .and_utc()
            .timestamp_nanos_opt()
            .unwrap();
        for (offset, segment) in [
            (-1, 0),
            (0, 1),
            (60_000_000_000, 1),
            (180_000_000_000 - 1, 1),
            (180_000_000_000, 2),
            (3_600_000_000_000, 2),
        ] {
            assert_eq!(
                calendar
                    .clearing_segment(Section::Futures, start + offset)
                    .unwrap(),
                segment
            );
        }
    }
    fn calendar() -> Calendar {
        Calendar::from_reader(flate2::read::GzDecoder::new(
            &include_bytes!("../../../tests/fixtures/moex_schedule.json.gz")[..],
        ))
        .unwrap()
    }
    fn date(s: &str) -> NaiveDate {
        NaiveDate::parse_from_str(s, "%Y-%m-%d").unwrap()
    }
    fn ts(day: &str, time: &str) -> i64 {
        let dt =
            chrono::NaiveDateTime::parse_from_str(&format!("{day} {time}"), "%Y-%m-%d %H:%M:%S%.f")
                .unwrap();
        dt.and_utc().timestamp_nanos_opt().unwrap() - 3 * 3600 * 1_000_000_000
    }
    #[test]
    fn real_schedule_boundaries_overlap_and_clearing() {
        let c = calendar();
        assert_eq!(c.coverage(), (date("2024-01-01"), date("2026-12-31")));
        for (time, expected) in [
            ("06:49:59", Phase::Closed),
            ("06:50:00", Phase::OpeningAuction),
            ("07:00:00", Phase::Continuous("morning".into())),
            ("09:50:00", Phase::OpeningAuction),
            ("09:59:59", Phase::OpeningAuction),
            ("10:00:00", Phase::Continuous("main".into())),
            ("18:40:00", Phase::ClosingAuction),
            ("18:50:00", Phase::Closed),
            ("19:00:00", Phase::Continuous("evening".into())),
            ("23:50:00", Phase::Closed),
        ] {
            assert_eq!(
                c.phase(Section::Shares, ts("2025-11-05", time)).unwrap(),
                expected,
                "{time}"
            );
        }
        let opening = ts("2025-11-05", "10:00:00");
        assert_eq!(
            c.phase(Section::Shares, opening - 1).unwrap(),
            Phase::OpeningAuction
        );
        assert!(c.phase(Section::Shares, opening).unwrap().is_tradable());
        for (time, expected) in [
            ("13:59:59", Phase::Continuous("main".into())),
            ("14:00:00", Phase::Clearing),
            ("14:04:59", Phase::Clearing),
            ("14:05:00", Phase::Continuous("main".into())),
            ("18:50:00", Phase::Clearing),
            ("19:05:00", Phase::Continuous("evening".into())),
        ] {
            assert_eq!(
                c.phase(Section::Futures, ts("2025-11-05", time)).unwrap(),
                expected,
                "{time}"
            );
        }
        for phase in [
            Phase::OpeningAuction,
            Phase::ClosingAuction,
            Phase::Clearing,
            Phase::Break,
            Phase::Closed,
            Phase::Unknown,
        ] {
            assert!(!is_tradable(&phase));
        }
    }
    #[test]
    fn real_weekends_regime_changes_and_trading_day() {
        let c = calendar();
        for section in [Section::Shares, Section::Futures] {
            assert_eq!(
                c.phase(section, ts("2024-01-06", "12:00:00")).unwrap(),
                Phase::Closed
            );
            assert_eq!(
                c.phase(section, ts("2025-11-08", "12:00:00")).unwrap(),
                Phase::Continuous("weekend_session".into())
            );
        }
        assert_eq!(
            c.phase(Section::Futures, ts("2026-03-23", "14:02:00"))
                .unwrap(),
            Phase::Continuous("main".into())
        );
        assert_eq!(
            c.phase(Section::Futures, ts("2026-03-23", "19:00:00"))
                .unwrap(),
            Phase::Continuous("evening".into())
        );
        for (day, time, expected) in [
            ("2025-11-05", "18:00:00", "2025-11-05"),
            ("2025-11-05", "18:49:59.999999999", "2025-11-05"),
            ("2025-11-05", "18:50:00", "2025-11-06"),
            ("2024-12-30", "18:58:05.503", "2025-01-03"),
            ("2025-11-05", "19:05:00", "2025-11-06"),
            ("2025-11-05", "23:59:00", "2025-11-06"),
            ("2025-11-07", "20:00:00", "2025-11-10"),
            ("2025-11-08", "12:00:00", "2025-11-10"),
            ("2026-03-20", "18:50:00", "2026-03-23"),
            ("2026-03-20", "19:05:00", "2026-03-23"),
            ("2026-03-23", "18:59:59", "2026-03-23"),
            ("2026-03-23", "19:00:00", "2026-03-23"),
            ("2026-03-23", "20:00:00", "2026-03-23"),
            ("2026-03-28", "12:00:00", "2026-03-30"),
            ("2026-03-23", "23:49:59", "2026-03-23"),
            ("2026-03-23", "23:50:00", "2026-03-24"),
            ("2026-04-01", "23:49:59", "2026-04-01"),
            ("2026-04-01", "23:50:00", "2026-04-02"),
            ("2026-04-01", "23:59:59", "2026-04-02"),
        ] {
            assert_eq!(
                c.trading_day(Section::Futures, ts(day, time)).unwrap(),
                Some(date(expected))
            );
        }
        assert_eq!(
            c.trading_day(Section::Shares, ts("2025-11-05", "20:00:00"))
                .unwrap(),
            Some(date("2025-11-05"))
        );
        assert_eq!(
            c.trading_day(Section::Futures, ts("2024-01-06", "12:00:00"))
                .unwrap(),
            None
        );
        assert_eq!(
            c.trading_day(Section::Futures, ts("2026-04-02", "00:30:00"))
                .unwrap(),
            None
        );
    }
    #[test]
    fn futures_main_evening_gap_and_missing_next_day() {
        let data=br#"{"meta":{},"days":{"2025-11-05":{"weekday":"Wed","day_type":"workday","sections":{"futures":{"trading":true,"sessions":[{"session":"main","start":"10:00","end":"18:45"},{"session":"evening_clearing","start":"18:50","end":"19:05"},{"session":"evening","start":"19:05","end":"23:50"}]}}},"2025-11-06":{"weekday":"Thu","day_type":"workday","sections":{"futures":{"trading":true,"sessions":[{"session":"main","start":"10:00","end":"18:45"}]}}}}}"#;
        let c = Calendar::from_reader(&data[..]).unwrap();
        assert_eq!(
            c.phase(Section::Futures, ts("2025-11-05", "18:47:00"))
                .unwrap(),
            Phase::Closed
        );
        for time in ["18:45:00", "18:47:00", "18:50:00", "19:05:00", "23:59:59"] {
            assert_eq!(
                c.trading_day(Section::Futures, ts("2025-11-05", time))
                    .unwrap(),
                Some(date("2025-11-06"))
            );
        }
        assert!(matches!(
            c.trading_day(Section::Futures, ts("2025-11-06", "18:45:00")),
            Err(LookupError::NoNextTradingDay(_))
        ));
    }
    #[test]
    fn unknown_times_coverage_and_load_errors() {
        let c = calendar();
        assert!(
            c.sessions(date("2025-11-05"), Section::Money)
                .unwrap()
                .sessions[0]
                .unknown_time
        );
        assert_eq!(
            c.phase(Section::Money, ts("2025-11-05", "12:00:00"))
                .unwrap(),
            Phase::Unknown
        );
        assert_eq!(
            c.phase(Section::Money, ts("2025-11-05", "19:00:00"))
                .unwrap(),
            Phase::Continuous("evening".into())
        );
        for day in ["2022-11-02", "2027-01-01"] {
            assert!(matches!(
                c.phase(Section::Shares, ts(day, "12:00:00")),
                Err(LookupError::OutsideCoverage { .. })
            ));
            assert!(c.sessions(date(day), Section::Futures).is_err());
            assert!(
                c.trading_day(Section::Futures, ts(day, "12:00:00"))
                    .is_err()
            );
        }
        assert!(Calendar::from_reader(&br#"{"meta":{},"days":{}}"#[..]).is_err());
        assert!(Calendar::from_reader(&b"invalid"[..]).is_err());
        let root = tempfile::tempdir().unwrap();
        assert!(Calendar::load(root.path().join("missing")).is_err());
        let path = root.path().join("schedule.json");
        let mut data = Vec::new();
        std::io::Read::read_to_end(
            &mut flate2::read::GzDecoder::new(
                &include_bytes!("../../../tests/fixtures/moex_schedule.json.gz")[..],
            ),
            &mut data,
        )
        .unwrap();
        std::fs::write(&path, data).unwrap();
        assert_eq!(Calendar::load(path).unwrap().coverage(), c.coverage());
    }
    #[test]
    fn gaps_unknown_names_and_deterministic_priority() {
        let data=br#"{"meta":{},"days":{"2025-11-05":{"weekday":"Wed","day_type":"workday","sections":{"shares":{"trading":true,"sessions":[{"session":"zzz","start":"10:00","end":"12:00"},{"session":"main","start":"09:00","end":"15:00","breaks":[{"name":"lunch","start":"13:00","end":"13:30"}]},{"session":"opening_auction","start":"09:00","end":"10:00"}]}}},"2025-11-07":{"weekday":"Fri","day_type":"workday","sections":{}}}}"#;
        let c = Calendar::from_reader(&data[..]).unwrap();
        assert_eq!(
            c.phase(Section::Shares, ts("2025-11-05", "09:30:00"))
                .unwrap(),
            Phase::OpeningAuction
        );
        assert_eq!(
            c.phase(Section::Shares, ts("2025-11-05", "11:00:00"))
                .unwrap(),
            Phase::Unknown
        );
        assert_eq!(
            c.phase(Section::Shares, ts("2025-11-05", "13:00:00"))
                .unwrap(),
            Phase::Break
        );
        assert!(matches!(
            c.sessions(date("2025-11-06"), Section::Shares),
            Err(LookupError::MissingDate(_))
        ));
        assert!(matches!(
            c.sessions(date("2025-11-07"), Section::Shares),
            Err(LookupError::MissingSection { .. })
        ));
    }
}
