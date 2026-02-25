import json
from datetime import datetime, timezone
from typing import Optional

from db import PaperPortfolio, PaperPosition, PaperTrade

FEE_PCT = 0.001
SLIP_PCT = 0.0005
FRICTION_PCT = FEE_PCT + SLIP_PCT
DEFAULT_EQUITY = 1000.0


def _now():
    return datetime.now(timezone.utc)


def get_portfolio(session) -> PaperPortfolio:
    portfolio = session.query(PaperPortfolio).first()
    if portfolio is None:
        portfolio = PaperPortfolio(equity=DEFAULT_EQUITY, updated_at=_now())
        session.add(portfolio)
        session.commit()
    return portfolio


def get_position(session, pair: str, timeframe: str) -> Optional[PaperPosition]:
    return session.query(PaperPosition).filter_by(pair=pair, timeframe=timeframe).first()


def _signed_return(side: str, entry_price: float, price: float) -> float:
    if side == "LONG":
        return (price - entry_price) / entry_price
    return (entry_price - price) / entry_price


def _side_from_direction(direction: str, bias: str) -> Optional[str]:
    if direction == "Buy" and bias == "LONG":
        return "LONG"
    if direction == "Sell" and bias == "SHORT":
        return "SHORT"
    return None


def update_position(session, pair: str, timeframe: str, signal: dict, price: float, timestamp: Optional[datetime] = None):
    if price is None:
        return {"event": "SKIP", "reason": "price_missing"}

    now = timestamp or _now()
    state = signal.get("state")
    direction = signal.get("direction")
    bias = signal.get("bias")
    allocation_pct = float(signal.get("allocation_pct") or 0)
    leverage = float(signal.get("leverage") or 0)
    tp_price = signal.get("take_profit_price")
    sl_price = signal.get("stop_price")
    tp_source = signal.get("tp_source")
    sl_source = signal.get("sl_source")
    rationale = signal.get("rationale") or []
    debug_flags = signal.get("debug_flags") or {}
    trail_price = signal.get("trail")
    selected = bool(signal.get("selected_for_alloc"))

    position = get_position(session, pair, timeframe)

    # Entry
    if position is None:
        side = _side_from_direction(direction, bias)
        if selected and allocation_pct > 0 and leverage > 0 and side and tp_price is not None and sl_price is not None:
            portfolio = get_portfolio(session)
            equity_before = portfolio.equity
            notional = equity_before * (allocation_pct / 100.0)
            effective_notional = notional * leverage
            position = PaperPosition(
                    pair=pair,
                    timeframe=timeframe,
                    side=side,
                    direction=direction,
                    entry_time=now,
                    entry_price=price,
                    confidence=signal.get("confidence"),
                    allocation_pct=allocation_pct,
                    leverage=leverage,
                    tp_price=tp_price,
                    sl_price=sl_price,
                    trail_price=trail_price,
                    tp_source=tp_source,
                    sl_source=sl_source,
                    rationale_text="; ".join(rationale),
                    debug_json=json.dumps(debug_flags),
                    notional=notional,
                    effective_notional=effective_notional,
                    last_price=price,
                    unrealized_pnl=-effective_notional * FRICTION_PCT,
                    unrealized_roi_pct=-(FRICTION_PCT * 100.0),
                    last_state=state,
                created_at=now,
                updated_at=now,
            )
            session.add(position)
            return {"event": "OPEN", "position": position}
        return {"event": "SKIP", "reason": "not_selected_or_not_actionable"}

    # Update MTM
    signed_return = _signed_return(position.side, position.entry_price, price)
    gross_pnl = position.effective_notional * signed_return
    unrealized = gross_pnl - position.effective_notional * FRICTION_PCT
    position.last_price = price
    position.unrealized_pnl = unrealized
    position.unrealized_roi_pct = (unrealized / position.effective_notional) * 100.0
    position.updated_at = now

    # Trailing stop update (only move in favorable direction)
    if trail_price is not None:
        if position.trail_price is None:
            position.trail_price = trail_price
        else:
            if position.side == "LONG" and trail_price > position.trail_price:
                position.trail_price = trail_price
            if position.side == "SHORT" and trail_price < position.trail_price:
                position.trail_price = trail_price

    # Exit logic
    exit_reason = None
    if position.tp_price is not None:
        if position.side == "LONG" and price >= position.tp_price:
            exit_reason = "TP_HIT"
        elif position.side == "SHORT" and price <= position.tp_price:
            exit_reason = "TP_HIT"
    if exit_reason is None and position.sl_price is not None:
        if position.side == "LONG" and price <= position.sl_price:
            exit_reason = "SL_HIT"
        elif position.side == "SHORT" and price >= position.sl_price:
            exit_reason = "SL_HIT"
    if exit_reason is None and position.trail_price is not None:
        if position.side == "LONG" and price <= position.trail_price:
            exit_reason = "TRAIL_HIT"
        elif position.side == "SHORT" and price >= position.trail_price:
            exit_reason = "TRAIL_HIT"
    if exit_reason is None and position.last_state == "READY" and state in {"WATCH", "NEUTRAL"}:
        exit_reason = "EXIT_RECOMMENDED"

    position.last_state = state

    if exit_reason:
        portfolio = get_portfolio(session)
        equity_before = portfolio.equity
        signed_return = _signed_return(position.side, position.entry_price, price)
        gross_pnl = position.effective_notional * signed_return
        fees = position.effective_notional * FRICTION_PCT * 2.0
        net_pnl = gross_pnl - fees
        equity_after = equity_before + net_pnl

        trade = PaperTrade(
            pair=position.pair,
            timeframe=position.timeframe,
            side=position.side,
            direction=position.direction,
            entry_time=position.entry_time,
            entry_price=position.entry_price,
            exit_time=now,
            exit_price=price,
            exit_reason=exit_reason,
            confidence=position.confidence,
            allocation_pct=position.allocation_pct,
            leverage=position.leverage,
            tp_price=position.tp_price,
            sl_price=position.sl_price,
            trail_price_final=position.trail_price,
            tp_source=position.tp_source,
            sl_source=position.sl_source,
            gross_return_pct=signed_return * 100.0,
            net_return_pct=(net_pnl / position.effective_notional) * 100.0,
            pnl_amount=net_pnl,
            equity_before=equity_before,
            equity_after=equity_after,
            rationale_text=position.rationale_text,
            debug_json=position.debug_json,
        )

        portfolio.equity = equity_after
        portfolio.updated_at = now

        session.add(trade)
        session.delete(position)
        return {"event": "CLOSE", "trade": trade}

    return {"event": "UPDATE", "position": position}


def reset_paper(session):
    session.query(PaperPosition).delete()
    session.query(PaperTrade).delete()
    session.query(PaperPortfolio).delete()
    session.commit()
