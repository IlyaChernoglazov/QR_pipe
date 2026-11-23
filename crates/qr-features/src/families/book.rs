use super::event::{DEPTH_COLUMNS, DEPTH_START};
use crate::Row;
use anyhow::Result;
use qr_lob::{Depth, Quote};

pub(crate) fn write_depth(row: &mut Row, depth: &Depth) {
    row.event.resize(DEPTH_START + DEPTH_COLUMNS, None);
    for (side, levels) in [&depth.bids, &depth.asks].into_iter().enumerate() {
        for level in 0..5 {
            let column = DEPTH_START + level * 4 + side * 2;
            row.event[column] = levels.get(level).map(|q| q.price as f64);
            row.event[column + 1] = levels.get(level).map(|q| q.qty as f64);
        }
    }
}

fn ofi_side(old: Option<&Quote>, new: Option<&Quote>, bid: bool) -> i128 {
    match (old, new) {
        (Some(a), Some(b)) => {
            let improves = if bid {
                b.price >= a.price
            } else {
                b.price <= a.price
            };
            let worsens = if bid {
                b.price <= a.price
            } else {
                b.price >= a.price
            };
            let change =
                i128::from(b.qty) * i128::from(improves) - i128::from(a.qty) * i128::from(worsens);
            if bid { change } else { -change }
        }
        (None, Some(b)) => {
            if bid {
                i128::from(b.qty)
            } else {
                -i128::from(b.qty)
            }
        }
        (Some(a), None) => {
            if bid {
                -i128::from(a.qty)
            } else {
                i128::from(a.qty)
            }
        }
        (None, None) => 0,
    }
}
pub(crate) fn ofi(old: &Depth, new: &Depth, levels: usize) -> Result<i64> {
    let value: i128 = (0..levels)
        .map(|i| {
            ofi_side(old.bids.get(i), new.bids.get(i), true)
                + ofi_side(old.asks.get(i), new.asks.get(i), false)
        })
        .sum();
    Ok(i64::try_from(value)?)
}
