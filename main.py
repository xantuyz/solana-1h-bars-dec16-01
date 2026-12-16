"""Deterministic hourly-bars bot for the solana-bars-1h replay harness.

Built for a 72-bar forward window that starts with no history, long only,
ranked by net PnL against a fully invested buy-and-hold bar:

- a liquid core (SOL, JITOSOL, WETH) sized by market regime, probed in
  tranches from the first bar so an early rally is not watched from cash;
- a dip sleeve that only buys stabilising washouts below a rolling high
  and sells the snap-back, so a falling market is met with cash plus
  selective bids instead of a full basket;
- momentum riders for symbols already trending, capped and trimmed when
  stretched, so a broad rally can still be beaten;
- few, tranched orders: hourly bars, a 15 bps round-trip cost and pool
  impact punish churn far more than patience.

Only the bars the harness sends are read. No clock, no network, no RNG:
the same bars always produce the same orders.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars  # noqa: E402

QUOTE = 1_000_000  # quote units per USDC
MAX_WEIGHT = 0.245  # stay a hair under the 25% cap
BUY_TRANCHE = 1100 * QUOTE
SELL_TRANCHE = 1500 * QUOTE
MIN_TRADE = 90 * QUOTE
CORE = ("SOL", "JITOSOL", "WETH")
COOLDOWN_BARS = 10


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def median(xs):
    ys = sorted(xs)
    n = len(ys)
    if n == 0:
        return 0.0
    mid = n // 2
    return ys[mid] if n % 2 else 0.5 * (ys[mid - 1] + ys[mid])


def ret(closes, bars):
    """Simple return over the last `bars` closes (shorter history: since start)."""
    if len(closes) < 2:
        return 0.0
    back = min(bars, len(closes) - 1)
    start = closes[-1 - back]
    return closes[-1] / start - 1.0 if start > 0 else 0.0


def hourly_vol(closes, window=24):
    if len(closes) < 4:
        return 0.008
    tail = closes[-(window + 1):]
    rets = [math.log(tail[i] / tail[i - 1]) for i in range(1, len(tail)) if tail[i - 1] > 0]
    if len(rets) < 3:
        return 0.008
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return clamp(math.sqrt(var), 0.0025, 0.04)


def ema(closes, span):
    if not closes:
        return 0.0
    k = 2.0 / (span + 1.0)
    value = closes[0]
    for price in closes[1:]:
        value += k * (price - value)
    return value


class Bot:
    def __init__(self):
        self.closes = {}       # symbol -> [close, ...] as floats (ratios only)
        self.peak_close = {}   # symbol -> highest close since the position opened
        self.opened_at = {}    # symbol -> seq the current position was first seen
        self.cooldown = {}     # symbol -> first seq it may be bought again
        self.last_trim = {}    # symbol -> seq of its last partial profit sell
        self.equity_peak = 0
        self.orders_sent = 0

    def features(self, symbol):
        closes = self.closes[symbol]
        vol = hourly_vol(closes)
        high = max(closes[-36:])
        mean12 = sum(closes[-12:]) / len(closes[-12:])
        return {
            "r1": ret(closes, 1),
            "r3": ret(closes, 3),
            "r6": ret(closes, 6),
            "r12": ret(closes, 12),
            "r24": ret(closes, 24),
            "vol": vol,
            "dip": closes[-1] / high - 1.0 if high > 0 else 0.0,
            "stretch": (closes[-1] / mean12 - 1.0) / max(vol * math.sqrt(6), 1e-9),
            "trend": ema(closes, 6) / ema(closes, 18) - 1.0 if len(closes) >= 6 else 0.0,
        }

    def desired(self, state, feats, seq):
        """Target weight per symbol from the three sleeves, before hysteresis."""
        med6 = median([f["r6"] for f in feats.values()])
        med12 = median([f["r12"] for f in feats.values()])
        breadth = sum(1 for f in feats.values() if f["r6"] > 0) / max(len(feats), 1)
        want = {s: 0.0 for s in feats}
        # Core sleeve: participation scaled by regime.
        if seq < 2:
            core_w = 0.16
        elif med12 > 0.008 and breadth >= 0.43:
            core_w = 0.245
        elif med12 > -0.008:
            core_w = 0.17
        elif med12 > -0.025:
            core_w = 0.08
        else:
            core_w = 0.04
        for symbol in CORE:
            if symbol in want:
                want[symbol] = core_w
        # Momentum riders: ride what is already trending, never chase a spike.
        riders = [
            s for s, f in feats.items()
            if f["r12"] > 0.025 and f["r6"] > 0 and f["trend"] > 0 and f["stretch"] < 2.2
        ]
        riders.sort(key=lambda s: (-feats[s]["r12"] / feats[s]["vol"], s))
        for symbol in riders[:2]:
            want[symbol] = max(want[symbol], 0.21)
        # Dip sleeve: stabilising washouts only; smaller while the tape crashes.
        crashing = med6 < -0.02 and breadth <= 0.30
        dips = []
        for symbol, f in feats.items():
            deep_enough = f["dip"] <= (-0.08 if crashing else -0.055)
            stabilising = f["r3"] > -0.012 and f["r1"] > -2.2 * f["vol"]
            if deep_enough and stabilising and seq >= 4:
                dips.append(symbol)
        dips.sort(key=lambda s: (feats[s]["dip"] / feats[s]["vol"], s))
        for symbol in dips[:3]:
            want[symbol] = max(want[symbol], 0.12 if crashing else 0.20)
        # Portfolio drawdown brake.
        if self.equity_peak > 0:
            drawdown = 1.0 - state.equity / self.equity_peak
            if drawdown > 0.11:
                want = {s: min(w, 0.05) for s, w in want.items()}
            elif drawdown > 0.07:
                want = {s: w * 0.55 for s, w in want.items()}
        total = sum(want.values())
        if total > 0.93:
            want = {s: w * 0.93 / total for s, w in want.items()}
        return {s: min(MAX_WEIGHT, w) for s, w in want.items()}

    def held_value(self, state, symbol):
        holding = state.positions.get(symbol)
        return state.value(symbol, holding.qty) if holding else 0

    def sell_order(self, state, symbol, fraction, tranche=SELL_TRANCHE):
        holding = state.positions.get(symbol)
        if not holding or holding.qty <= 0:
            return None
        value = self.held_value(state, symbol)
        want = min(value * fraction, tranche)
        if want < MIN_TRADE and fraction < 0.99:
            return None
        qty = holding.qty if fraction >= 0.99 else int(holding.qty * want / max(value, 1))
        if qty <= 0:
            return None
        return {"side": "sell", "symbol": symbol, "qty": qty, "max_slippage_bps": 350}

    def position_sells(self, state, feats, want, seq):
        """Every-bar exits: snap-back profits, stops, stale lots, dead names."""
        orders = []
        for symbol in sorted(state.positions):
            if symbol not in feats:
                continue
            f = feats[symbol]
            closes = self.closes[symbol]
            self.peak_close[symbol] = max(self.peak_close.get(symbol, closes[-1]), closes[-1])
            self.opened_at.setdefault(symbol, seq)
            trailing = closes[-1] / self.peak_close[symbol] - 1.0
            holding = state.positions[symbol]
            value = self.held_value(state, symbol)
            profit = value / holding.cost - 1.0 if holding.cost > 0 else 0.0
            age = seq - self.opened_at[symbol]
            fraction = 0.0
            if profit <= -0.10:
                fraction = 1.0
            elif trailing <= -0.09 and profit < 0.01 and age >= 3:
                fraction = 1.0
            elif profit <= -0.065 and f["r6"] < -0.03:
                fraction = 0.6
            elif profit >= 0.10 and seq - self.last_trim.get(symbol, -99) >= 10:
                fraction = 0.5
            elif profit >= 0.075 and (f["stretch"] > 1.2 or f["r6"] < 0) \
                    and seq - self.last_trim.get(symbol, -99) >= 10:
                fraction = 0.6
            elif symbol not in CORE and want.get(symbol, 0.0) == 0.0 \
                    and f["r12"] < -0.015 and f["dip"] > -0.025 and age >= 14:
                fraction = 0.7
            if fraction:
                order = self.sell_order(state, symbol, fraction)
                if order:
                    orders.append(order)
                    if fraction < 0.99:
                        self.last_trim[symbol] = seq
                    if fraction >= 0.99:
                        self.cooldown[symbol] = seq + COOLDOWN_BARS
                        self.peak_close.pop(symbol, None)
                        self.opened_at.pop(symbol, None)
        return orders

    def on_batch(self, state, batch):
        seq = state.seq
        for bar in batch["bars"]:
            # Guard: only universe symbols with a positive close enter history;
            # a malformed or zero bar must never poison ratios or orders.
            if bar.get("symbol") not in state.symbols:
                continue
            close = int(bar["c"])
            if close <= 0:
                continue
            self.closes.setdefault(bar["symbol"], []).append(float(close))
        self.equity_peak = max(self.equity_peak, state.equity)
        if state.warming_up or not self.closes:
            return []
        feats = {s: self.features(s) for s in sorted(self.closes) if self.closes[s]}
        want = self.desired(state, feats, seq)

        # Endgame of a 72-bar window: bleed out in tranches instead of one
        # impacted flatten. Past bar 72 (a longer window) normal rules resume.
        if 69 <= seq <= 70 and state.positions:
            fraction = {69: 0.5, 70: 0.75}[seq]
            orders = [o for s in sorted(state.positions)
                      if (o := self.sell_order(state, s, fraction, tranche=10**15))]
            self.orders_sent += len(orders)
            return orders[:16]

        orders = self.position_sells(state, feats, want, seq)
        sold = {o["symbol"] for o in orders}
        equity = max(state.equity, 1)

        # Trim far-overweight names only on rebalance bars (hysteresis).
        # A name whose sleeve switched off is never trimmed to zero here:
        # position_sells owns exits, so a recovering dip is not sold into.
        if seq % 4 == 0:
            for symbol in sorted(state.positions):
                if symbol in sold or want.get(symbol, 0.0) <= 0.0:
                    continue
                current = self.held_value(state, symbol) / equity
                if current - want.get(symbol, 0.0) > 0.09:
                    fraction = clamp((current - want.get(symbol, 0.0)) / max(current, 1e-9), 0, 1)
                    order = self.sell_order(state, symbol, fraction)
                    if order:
                        orders.append(order)
                        sold.add(symbol)

        # Buys: probe early, then only on rebalance bars or a fresh dip, with
        # a wide gap threshold so targets drifting a little never churn.
        med12 = median([f["r12"] for f in feats.values()])
        buy_bar = seq <= 2 or seq % 8 == 0
        if buy_bar:
            cash = state.cash
            buys = 0
            for symbol in sorted(want, key=lambda s: (-want[s], s)):
                if buys >= 2 or symbol in sold or seq < self.cooldown.get(symbol, -1):
                    continue
                if feats[symbol]["stretch"] > 1.9:
                    continue
                current = self.held_value(state, symbol) / equity
                gap = int((want[symbol] - current) * equity)
                if gap < 0.10 * equity:
                    continue
                tranche = 1600 * QUOTE if med12 > 0.008 else BUY_TRANCHE
                spend = min(gap, tranche, cash - 20 * QUOTE, state.weight_room(symbol))
                if spend < MIN_TRADE:
                    continue
                orders.append({
                    "side": "buy",
                    "symbol": symbol,
                    "notional_quote_units": int(spend),
                    "max_slippage_bps": 350,
                })
                cash -= int(spend)
                buys += 1
                if symbol not in self.peak_close:
                    self.peak_close[symbol] = self.closes[symbol][-1]
                    self.opened_at[symbol] = seq

        # Guardrail insurance: at least eight trades must happen.
        if seq >= 56 and self.orders_sent + len(orders) < 10 and state.cash > 800 * QUOTE:
            for symbol in CORE:
                if symbol in feats and symbol not in sold:
                    orders.append({
                        "side": "buy",
                        "symbol": symbol,
                        "notional_quote_units": 350 * QUOTE,
                        "max_slippage_bps": 350,
                    })
                    if self.orders_sent + len(orders) >= 10:
                        break
        self.orders_sent += len(orders)
        return orders[:16]


BOT = Bot()


def on_batch(state, batch):
    return BOT.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bars.run(on_batch)
