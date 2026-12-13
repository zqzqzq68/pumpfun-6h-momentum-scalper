"""Momentum scalper for the make.fun Pump.fun 6h Paper Sprint.

Strategy (deterministic, rules-based, no network, no clock, no randomness):

* Watch every newly created bonding curve. A coin becomes a buy candidate
  only while it is young, visibly bought (more buy volume than sell volume,
  several buys already) and already up from the price at its creation.
  That filters out the large majority of fresh coins, which dump straight
  away, and only pays the entry fee on coins other traders are pushing up.
* Buy a fixed stake (0.15 SOL) per coin, capped by the harness size cap
  (1% of the coin's real SOL reserves), never below 0.02 SOL so every round
  trip clears the 0.01 SOL minimum. At most 5 coins open at once.
* Exit every position on one of four rules, whichever fires first:
  take profit at +30% of cost, stop loss at -12% of cost, a trailing exit
  once the position peaked +15% and then fell 10% from that peak, or a
  time exit after 2400 slots (~16 minutes) so stale coins free their slot.
* Trade each mint at most once per run, and stop opening new positions
  while the portfolio is more than 35% below its own peak (the harness
  disqualifies past 50% drawdown, so this keeps a wide safety margin).

The bot speaks agent-fun/replay/v2 through the vendored shim in vendor/:
one JSON line per batch on stdin, one reply per batch on stdout. All
diagnostics go to stderr. Every decision is a pure function of the harness
state and the batch, so two runs on the same data produce the same replies.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402  (after the sys.path line: -P leaves the script directory off sys.path)

SOL = makefun_bot.LAMPORTS_PER_SOL

# --- sizing -----------------------------------------------------------------
TARGET_STAKE_LAMPORTS = 150_000_000       # 0.15 SOL per position
MIN_STAKE_LAMPORTS = 20_000_000           # 0.02 SOL: a round trip must buy >= 0.01 SOL
MIN_REAL_RESERVES_LAMPORTS = 2_000_000_000  # 2 SOL: only then can the size cap allow MIN_STAKE
MAX_SLIPPAGE_BPS = 500                    # 5%: bonding-curve buys move the price

# --- entry filter -----------------------------------------------------------
MAX_ENTRY_AGE_SLOTS = 3600    # ~24 minutes after creation; older coins are not "early" any more
MIN_TRADES = 5                # trades seen on the coin before we trust the momentum
MIN_BUYS = 4                  # of those, at least this many buys
MIN_BUY_DOMINANCE = 1.2       # buy volume must exceed sell volume by this factor
MIN_GAIN_FROM_FIRST = 1.05    # price must be at least 5% above the creation price

# --- exits ------------------------------------------------------------------
TAKE_PROFIT_RATIO = 1.30      # sell when the marked value is +30% over cost
STOP_LOSS_RATIO = 0.88        # sell when the marked value is -12% under cost
TRAIL_TRIGGER_RATIO = 1.15    # arm the trailing exit once the position is +15%
TRAIL_DROP_RATIO = 0.90       # then sell if it falls 10% from its own peak
MAX_HOLD_SLOTS = 2400         # ~16 minutes: free the slot if nothing happened

# --- portfolio guard --------------------------------------------------------
MAX_DRAWDOWN_TO_ENTER = 0.35  # stop new entries past 35% drawdown from the peak


class CoinStats:
    """What we have observed on one mint, in first-seen order."""

    __slots__ = ("first_price", "first_slot", "trades", "buys", "buy_vol", "sell_vol")

    def __init__(self, first_price, first_slot):
        self.first_price = first_price
        self.first_slot = first_slot
        self.trades = 0
        self.buys = 0
        self.buy_vol = 0
        self.sell_vol = 0


class PositionBook:
    """Entry bookkeeping for one open position."""

    __slots__ = ("entry_slot", "peak_ratio")

    def __init__(self, entry_slot):
        self.entry_slot = entry_slot
        self.peak_ratio = 1.0


class Scalper:
    """The strategy state. One instance per run; nothing here reads the clock,
    the environment, or any randomness source."""

    def __init__(self):
        self.stats = {}       # mint -> CoinStats, insertion ordered
        self.traded = set()   # mints already bought (one trade per mint per run)
        self.book = {}        # mint -> PositionBook for open positions
        self.peak_value = 0   # peak portfolio value in lamports
        self.buys_sent = 0
        self.sells_sent = 0
        self.rejected_buys = 0

    # -- observation ---------------------------------------------------------
    def observe(self, batch):
        """Fold this batch's events into the per-mint stats."""
        for e in batch["events"]:
            kind = e["event"]
            mint = e["mint"]
            if kind == "CreateEvent":
                price = self._event_price(e)
                if price > 0.0 and mint not in self.stats:
                    self.stats[mint] = CoinStats(price, e["slot"])
            elif kind == "TradeEvent":
                st = self.stats.get(mint)
                if st is None:
                    price = self._event_price(e)
                    if price <= 0.0:
                        continue
                    st = CoinStats(price, e["slot"])
                    self.stats[mint] = st
                st.trades += 1
                vol = int(e["sol_amount"])
                if e["is_buy"]:
                    st.buys += 1
                    st.buy_vol += vol
                else:
                    st.sell_vol += vol
            # CompleteEvent: nothing to record; the shim marks the curve complete.

    @staticmethod
    def _event_price(e):
        vt = int(e["virtual_token_reserves"])
        vq = int(e["virtual_quote_reserves"])
        if vt <= 0 or vq <= 0:
            return 0.0
        return vq / vt

    # -- fills ----------------------------------------------------------------
    def apply_fills(self, batch):
        """A rejected or failed buy frees its mint for a later retry."""
        for f in batch["fills"]:
            if f["side"] == "buy" and f["status"] in ("rejected", "failed"):
                self.traded.discard(f["mint"])
                self.rejected_buys += 1

    # -- pricing ---------------------------------------------------------------
    @staticmethod
    def mark_price(state, mint):
        curve = state.curves.get(mint)
        if curve is None:
            return 0.0
        vt = curve.virtual_token_reserves
        vq = curve.virtual_quote_reserves
        if vt <= 0 or vq <= 0:
            return 0.0
        return vq / vt

    def portfolio_value(self, state):
        """Cash plus marked value of every open position, in lamports."""
        total = state.cash
        for mint, holding in state.positions.items():
            price = self.mark_price(state, mint)
            if price > 0.0:
                total += int(holding.token_amount * price)
        return total

    # -- decisions -------------------------------------------------------------
    def on_batch(self, state, batch):
        self.observe(batch)
        self.apply_fills(batch)
        orders = []

        # 1. Exits first: every open position is checked against the four rules.
        for mint, holding in state.positions.items():
            book = self.book.get(mint)
            if book is None:
                book = PositionBook(state.slot)
                self.book[mint] = book
            curve = state.curves.get(mint)
            if curve is None or curve.complete:
                continue
            price = self.mark_price(state, mint)
            if price <= 0.0 or holding.cost_lamports <= 0:
                continue
            value = holding.token_amount * price
            ratio = value / holding.cost_lamports
            if ratio > book.peak_ratio:
                book.peak_ratio = ratio
            age = state.slot - book.entry_slot
            if (
                ratio >= TAKE_PROFIT_RATIO
                or ratio <= STOP_LOSS_RATIO
                or (book.peak_ratio >= TRAIL_TRIGGER_RATIO and ratio <= book.peak_ratio * TRAIL_DROP_RATIO)
                or age >= MAX_HOLD_SLOTS
            ):
                orders.append(
                    {
                        "side": "sell",
                        "mint": mint,
                        "token_amount": holding.token_amount,
                        "max_slippage_bps": MAX_SLIPPAGE_BPS,
                    }
                )
                self.sells_sent += 1
        # Drop bookkeeping for positions that are gone (sold, flattened, completed).
        for mint in [m for m in self.book if m not in state.positions]:
            del self.book[mint]

        # 2. Entries: only for mints that traded in this batch, in batch order.
        value = self.portfolio_value(state)
        if value > self.peak_value:
            self.peak_value = value
        drawdown = (self.peak_value - value) / self.peak_value if self.peak_value > 0 else 0.0
        may_enter = drawdown <= MAX_DRAWDOWN_TO_ENTER

        if may_enter:
            caps = state.hello["caps"]
            tx_fee = state.tx_fee_lamports()
            free = state.free_cash_lamports()
            slots = caps["max_open_positions"] - state.committed_position_count()
            seen_this_batch = []
            for e in batch["events"]:
                if e["event"] == "TradeEvent" and e["mint"] not in seen_this_batch:
                    seen_this_batch.append(e["mint"])
            for mint in seen_this_batch:
                if len(orders) >= caps["max_orders_per_batch"] or slots <= 0:
                    break
                if mint in self.traded or mint in state.positions:
                    continue
                curve = state.curves.get(mint)
                if curve is None or curve.complete:
                    continue
                st = self.stats.get(mint)
                if st is None:
                    continue
                if state.slot - st.first_slot > MAX_ENTRY_AGE_SLOTS:
                    continue
                if st.trades < MIN_TRADES or st.buys < MIN_BUYS:
                    continue
                if st.buy_vol < int(st.sell_vol * MIN_BUY_DOMINANCE):
                    continue
                price = self.mark_price(state, mint)
                if price <= 0.0 or price < st.first_price * MIN_GAIN_FROM_FIRST:
                    continue
                if curve.real_quote_reserves < MIN_REAL_RESERVES_LAMPORTS:
                    continue
                cap = state.max_buy_lamports(mint)
                amount = TARGET_STAKE_LAMPORTS if TARGET_STAKE_LAMPORTS < cap else cap
                if amount < MIN_STAKE_LAMPORTS:
                    continue
                if free < amount + tx_fee:
                    continue
                orders.append(
                    {
                        "side": "buy",
                        "mint": mint,
                        "quote_lamports": amount,
                        "max_slippage_bps": MAX_SLIPPAGE_BPS,
                    }
                )
                self.traded.add(mint)
                self.buys_sent += 1
                free -= amount + tx_fee
                slots -= 1

        return orders

    def on_done(self, state, done):
        print(
            "done: buys sent=%d sells sent=%d rejected buys=%d "
            "final cash=%d lamports open positions=%d"
            % (
                self.buys_sent,
                self.sells_sent,
                self.rejected_buys,
                state.cash,
                len(state.positions),
            ),
            file=sys.stderr,
        )


def main():
    scalper = Scalper()
    makefun_bot.run(scalper.on_batch, on_done=scalper.on_done)


if __name__ == "__main__":
    main()
