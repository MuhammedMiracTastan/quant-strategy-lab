"""Instrument-level transaction cost & swap rollover model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InstrumentCostSpec:
    """Broker cost specification for a single instrument.

    Conventions
    -----------
    point_size : float
        Price increment corresponding to 1 "point" (e.g. 0.01 for XAUUSD,
        0.001 for USDJPY, 0.1 for DEUIDXEUR).
    spread_pts : float
        Typical bid-ask spread in points.
    slippage_pts : float
        One-way slippage in points (applied on both entry and exit).
    commission : float
        Round-trip commission as a fraction of entry notional (e.g. 0.00007 = 0.7 bps).
    swap_long_daily : float
        Daily overnight swap for Long positions as a signed fraction of entry price.
        Negative values are costs paid; positive values are credits earned.
    swap_short_daily : float
        Daily overnight swap for Short positions as a signed fraction of entry price.
    swap_3x_weekday : int
        Broker server weekday (0=Mon .. 6=Sun) that accrues 3x rollover swap.
        Default is 2 (Wednesday, standard FX/CFD T+2 weekend rollover).
    """

    symbol: str
    point_size: float
    spread_pts: float
    slippage_pts: float
    commission: float
    swap_long_daily: float
    swap_short_daily: float
    swap_3x_weekday: int = 2

    def scaled(self, multiplier: float) -> "InstrumentCostSpec":
        """Return a new cost spec scaled by ``multiplier`` (e.g. 0.0, 1.0, 1.5, 2.0)."""
        if multiplier < 0.0:
            raise ValueError(f"Cost multiplier must be non-negative, got {multiplier}.")
        return InstrumentCostSpec(
            symbol=self.symbol,
            point_size=self.point_size,
            spread_pts=self.spread_pts * multiplier,
            slippage_pts=self.slippage_pts * multiplier,
            commission=self.commission * multiplier,
            swap_long_daily=self.swap_long_daily * multiplier,
            swap_short_daily=self.swap_short_daily * multiplier,
            swap_3x_weekday=self.swap_3x_weekday,
        )

    def to_kernel_params(
        self, multiplier: float = 1.0
    ) -> tuple[float, float, float, float, float, int]:
        """Return flat scalar parameters expected by the Numba / C++20 kernel.

        Returns
        -------
        (spread_price, slippage_price, commission_rate,
         swap_long_daily, swap_short_daily, swap_3x_weekday)
        """
        s = self.scaled(multiplier)
        spread_price = s.spread_pts * s.point_size
        slippage_price = s.slippage_pts * s.point_size
        return (
            float(spread_price),
            float(slippage_price),
            float(s.commission),
            float(s.swap_long_daily),
            float(s.swap_short_daily),
            int(s.swap_3x_weekday),
        )


SYMBOL_ALIASES: dict[str, str] = {
    "DE40": "DEUIDXEUR",
    "DAX": "DEUIDXEUR",
    "DAX40": "DEUIDXEUR",
    "GER40": "DEUIDXEUR",
    "DEUIDXEUR": "DEUIDXEUR",
    "GOLD": "XAUUSD",
    "XAUUSD": "XAUUSD",
    "USDJPY": "USDJPY",
    "NQ": "USATECHIDXUSD",
    "NDX": "USATECHIDXUSD",
    "NAS100": "USATECHIDXUSD",
    "USTEC": "USATECHIDXUSD",
    "US100": "USATECHIDXUSD",
    "USATECH": "USATECHIDXUSD",
    "USATECHIDXUSD": "USATECHIDXUSD",
    "SPX": "USA500IDXUSD",
    "SP500": "USA500IDXUSD",
    "SPX500": "USA500IDXUSD",
    "US500": "USA500IDXUSD",
    "USA500": "USA500IDXUSD",
    "USA500IDXUSD": "USA500IDXUSD",
}

DEFAULT_COST_SPECS: dict[str, InstrumentCostSpec] = {
    # DAX 40 CFD: 1.5 index pt spread, 0.5 index pt one-way slippage, no commission
    "DEUIDXEUR": InstrumentCostSpec(
        symbol="DEUIDXEUR",
        point_size=0.1,
        spread_pts=15.0,
        slippage_pts=5.0,
        commission=0.0,
        swap_long_daily=-0.00018,
        swap_short_daily=-0.00005,
        swap_3x_weekday=2,
    ),
    # Gold spot CFD: $0.25 spread, $0.05 one-way slippage, 0.7 bps round-trip comm
    "XAUUSD": InstrumentCostSpec(
        symbol="XAUUSD",
        point_size=0.01,
        spread_pts=25.0,
        slippage_pts=5.0,
        commission=0.00007,
        swap_long_daily=-0.00015,
        swap_short_daily=-0.00005,
        swap_3x_weekday=2,
    ),
    # USD/JPY spot FX: 0.8 pip spread, 0.3 pip one-way slippage, 0.7 bps round-trip comm
    "USDJPY": InstrumentCostSpec(
        symbol="USDJPY",
        point_size=0.001,
        spread_pts=8.0,
        slippage_pts=3.0,
        commission=0.00007,
        swap_long_daily=-0.00005,
        swap_short_daily=-0.00015,
        swap_3x_weekday=2,
    ),
    # Nasdaq 100 CFD: 1.5 index pt spread, 0.5 index pt one-way slippage, no commission
    "USATECHIDXUSD": InstrumentCostSpec(
        symbol="USATECHIDXUSD",
        point_size=0.1,
        spread_pts=15.0,
        slippage_pts=5.0,
        commission=0.0,
        swap_long_daily=-0.00022,
        swap_short_daily=-0.00005,
        swap_3x_weekday=2,
    ),
    # S&P 500 CFD: 0.5 index pt spread, 0.2 index pt one-way slippage, no commission
    "USA500IDXUSD": InstrumentCostSpec(
        symbol="USA500IDXUSD",
        point_size=0.1,
        spread_pts=5.0,
        slippage_pts=2.0,
        commission=0.0,
        swap_long_daily=-0.00022,
        swap_short_daily=-0.00005,
        swap_3x_weekday=2,
    ),
}


def canonical_symbol(symbol: str) -> str:
    """Resolve user symbol alias to canonical Dukascopy symbol."""
    key = symbol.strip().upper().replace("/", "").replace("_", "").replace(".", "").replace("-", "")
    return SYMBOL_ALIASES.get(key, key)


def get_cost_spec(symbol: str) -> InstrumentCostSpec:
    """Look up default InstrumentCostSpec for a symbol or alias."""
    canon = canonical_symbol(symbol)
    if canon not in DEFAULT_COST_SPECS:
        raise KeyError(
            f"No default cost spec for symbol {symbol!r} (canonical={canon!r}). "
            f"Available: {sorted(DEFAULT_COST_SPECS)}"
        )
    return DEFAULT_COST_SPECS[canon]
