use super::*;
use std::collections::VecDeque;

type Factory = fn(&Config) -> Result<Box<dyn Strategy>>;
pub struct Registry {
    factories: BTreeMap<String, Factory>,
}
impl Default for Registry {
    fn default() -> Self {
        Self::builtin()
    }
}
impl Registry {
    pub fn new() -> Self {
        Self {
            factories: BTreeMap::new(),
        }
    }
    pub fn register(&mut self, name: &str, factory: Factory) {
        self.factories.insert(name.into(), factory);
    }
    pub fn builtin() -> Self {
        let mut registry = Self::new();
        registry.register("passive_mm", |c| Ok(Box::new(Passive::new(c)?)));
        registry.register("ofi_taker", |c| Ok(Box::new(Taker::new(c)?)));
        registry.register("signal", |c| Ok(Box::new(crate::signal::Signal::new(c)?)));
        registry.register("basket", |c| Ok(Box::new(crate::basket::Basket::new(c)?)));
        registry.register("weekday_carry", |c| {
            Ok(Box::new(crate::carry::WeekdayCarry::new(c)?))
        });
        registry.register("pair_twap", |c| {
            Ok(Box::new(crate::pair::PairTwap::new(c)?))
        });
        registry.register("swap_carry", |c| {
            Ok(Box::new(crate::swapcarry::SwapCarry::new(c)?))
        });
        registry.register("mm_baseline", |c| {
            Ok(Box::new(crate::mmbase::MmBaseline::new(c)?))
        });
        registry.register("trap_unload", |c| {
            Ok(Box::new(crate::trap::TrapUnload::new(c)?))
        });
        registry
    }
    pub fn create(&self, config: &Config) -> Result<Box<dyn Strategy>> {
        self.factories
            .get(&config.strategy)
            .context("unregistered strategy")?(config)
    }
}
pub(super) fn parameter(c: &Config, name: &str, default: i64) -> Result<i64> {
    c.params
        .get(name)
        .map(|v| {
            v.as_integer()
                .with_context(|| format!("{name} must be an integer"))
        })
        .unwrap_or(Ok(default))
}
pub(super) fn keys(c: &Config, allowed: &[&str]) -> Result<()> {
    ensure!(
        c.params.keys().all(|k| allowed.contains(&k.as_str())),
        "unknown strategy parameter"
    );
    Ok(())
}
type Top = (Option<Quote>, Option<Quote>);
struct Passive {
    size: i64,
    limit: i64,
    tick: i64,
    skew: i64,
    last: BTreeMap<String, Top>,
}
impl Passive {
    fn new(c: &Config) -> Result<Self> {
        keys(c, &["size", "inventory_limit", "tick_size", "skew_ticks"])?;
        let p = Self {
            size: parameter(c, "size", 1)?,
            limit: parameter(c, "inventory_limit", c.max_position)?,
            tick: parameter(c, "tick_size", 1_000_000)?,
            skew: parameter(c, "skew_ticks", 0)?,
            last: BTreeMap::new(),
        };
        ensure!(
            p.size > 0
                && p.size <= c.max_order_qty
                && p.limit > 0
                && p.limit <= c.max_position
                && p.tick > 0
                && p.skew >= 0,
            "invalid passive_mm params"
        );
        Ok(p)
    }
}
impl Strategy for Passive {
    fn on_start_day(&mut self, _ctx: &mut Ctx<'_>, _day: NaiveDate) -> Result<()> {
        self.last.clear();
        Ok(())
    }
    fn on_fill(&mut self, _ctx: &mut Ctx<'_>, fill: &Fill) -> Result<()> {
        self.last.remove(&fill.symbol);
        Ok(())
    }
    fn on_packet(&mut self, ctx: &mut Ctx<'_>, symbol: &str, book: &BookView) -> Result<()> {
        if !book.phase.is_tradable() {
            return Ok(());
        }
        let (Some(bid), Some(ask)) = (book.bid, book.ask) else {
            return Ok(());
        };
        if bid.price >= ask.price {
            return Ok(());
        }
        let orders = ctx
            .open_orders()
            .into_iter()
            .filter(|o| o.symbol == symbol)
            .collect::<Vec<_>>();
        let top = (book.bid, book.ask);
        if self.last.get(symbol) == Some(&top) && !orders.is_empty() {
            return Ok(());
        }
        for o in orders {
            ctx.cancel(o.id)?;
        }
        let position = ctx.position(symbol);
        let offset = i128::from(position) * i128::from(self.skew) * i128::from(self.tick);
        let buy = i128::from(bid.price) - offset;
        let sell = i128::from(ask.price) - offset;
        if position + self.size <= self.limit && buy > 0 && buy <= i128::from(i64::MAX) {
            let _ = ctx.submit_limit(symbol, Side::Buy, buy as i64, self.size);
        }
        if position - self.size >= -self.limit && sell > 0 && sell <= i128::from(i64::MAX) {
            let _ = ctx.submit_limit(symbol, Side::Sell, sell as i64, self.size);
        }
        self.last.insert(symbol.into(), top);
        Ok(())
    }
}
struct Taker {
    size: i64,
    threshold: i64,
    window: i64,
    hold: i64,
    last: BTreeMap<String, BookView>,
    history: BTreeMap<String, VecDeque<(i64, i64)>>,
    expires: BTreeMap<String, i64>,
}
impl Taker {
    fn new(c: &Config) -> Result<Self> {
        keys(c, &["size", "threshold", "window_ns", "hold_seconds"])?;
        let t = Self {
            size: parameter(c, "size", 1)?,
            threshold: parameter(c, "threshold", 1000)?,
            window: parameter(c, "window_ns", SECOND)?,
            hold: parameter(c, "hold_seconds", 5)?
                .checked_mul(SECOND)
                .context("hold overflow")?,
            last: BTreeMap::new(),
            history: BTreeMap::new(),
            expires: BTreeMap::new(),
        };
        ensure!(
            t.size > 0
                && t.size <= c.max_order_qty
                && t.threshold >= 0
                && t.window > 0
                && t.hold > 0,
            "invalid ofi_taker params"
        );
        Ok(t)
    }
}
impl Strategy for Taker {
    fn on_start_day(&mut self, _ctx: &mut Ctx<'_>, _day: NaiveDate) -> Result<()> {
        self.last.clear();
        self.history.clear();
        self.expires.clear();
        Ok(())
    }
    fn on_packet(&mut self, ctx: &mut Ctx<'_>, symbol: &str, book: &BookView) -> Result<()> {
        let flow = self.last.get(symbol).map_or(0, |old| book.ofi(old));
        self.last.insert(symbol.into(), book.clone());
        let history = self.history.entry(symbol.into()).or_default();
        history.push_back((ctx.now(), flow));
        while history
            .front()
            .is_some_and(|(ts, _)| *ts < ctx.now() - self.window)
        {
            history.pop_front();
        }
        let total: i128 = history.iter().map(|(_, flow)| i128::from(*flow)).sum();
        if !book.phase.is_tradable()
            || ctx.position(symbol) != 0
            || ctx.open_orders().iter().any(|o| o.symbol == symbol)
        {
            return Ok(());
        }
        if !book
            .bid
            .zip(book.ask)
            .is_some_and(|(b, a)| b.price < a.price)
        {
            return Ok(());
        }
        if total.abs() > i128::from(self.threshold) {
            let _ = ctx.submit_market(
                symbol,
                if total > 0 { Side::Buy } else { Side::Sell },
                self.size,
            );
        }
        Ok(())
    }
    fn on_fill(&mut self, ctx: &mut Ctx<'_>, fill: &Fill) -> Result<()> {
        if ctx.position(&fill.symbol) == 0 {
            self.expires.remove(&fill.symbol);
        } else {
            self.expires.entry(fill.symbol.clone()).or_insert(
                ctx.now()
                    .checked_add(self.hold)
                    .context("hold timestamp overflow")?,
            );
        }
        Ok(())
    }
    fn on_timer(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        for (symbol, end) in self.expires.clone() {
            let position = ctx.position(&symbol);
            if ctx.now() >= end
                && position != 0
                && !ctx.open_orders().iter().any(|o| o.symbol == symbol)
            {
                let _ = ctx.submit_market(
                    &symbol,
                    if position > 0 { Side::Sell } else { Side::Buy },
                    position.abs(),
                );
            }
        }
        Ok(())
    }
}
