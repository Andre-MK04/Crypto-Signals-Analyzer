from sqlalchemy import Column, Integer, String, Float, DateTime, create_engine, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

Base = declarative_base()
engine = create_engine(
    "sqlite:///signals.db",
    echo=False,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
Session = sessionmaker(bind=engine)
db = Session()


class Signals(Base):
    __tablename__ = "signals"
    id = Column(Integer, primary_key=True)
    pair = Column(String(30))
    price = Column(String(30))
    signal = Column(Integer())
    direction = Column(String(30))
    bias = Column(String(20))
    confidence = Column(Float())
    allocation_pct = Column(Float())
    leverage = Column(Float())
    stop_price = Column(Float())
    take_profit_price = Column(Float())
    ema_retouch_level = Column(Float())
    rationale = Column(String(1000))
    timeframe = Column(String(10))
    ts = Column(DateTime())
    recommended = Column(Integer())
    state = Column(String(20))
    levels_mode = Column(String(20))
    tp_source = Column(String(20))
    sl_source = Column(String(20))
    tp1 = Column(Float())
    tp2 = Column(Float())
    trail = Column(Float())
    profile = Column(String(30))

    @staticmethod
    def get_or_create(pair):
        setup = db.query(Signals).filter(Signals.pair == pair).first()
        if setup is None:
            entry = Signals(pair=pair)
            db.add(entry)
            db.commit()
        setup = db.query(Signals).filter(Signals.pair == pair).first()
        return setup

    @staticmethod
    def find(pair):
        setup = Session().query(Signals).filter_by(pair=pair).first()
        return setup


def _ensure_columns():
    desired = {
        "bias": "TEXT",
        "confidence": "REAL",
        "allocation_pct": "REAL",
        "leverage": "REAL",
        "stop_price": "REAL",
        "take_profit_price": "REAL",
        "ema_retouch_level": "REAL",
        "rationale": "TEXT",
        "timeframe": "TEXT",
        "ts": "TEXT",
        "recommended": "INTEGER",
        "state": "TEXT",
        "levels_mode": "TEXT",
        "tp_source": "TEXT",
        "sl_source": "TEXT",
        "tp1": "REAL",
        "tp2": "REAL",
        "trail": "REAL",
        "profile": "TEXT",
    }
    with engine.begin() as conn:
        rows = conn.execute(text("PRAGMA table_info(signals)")).fetchall()
        existing = {r[1] for r in rows}
        for name, col_type in desired.items():
            if name not in existing:
                conn.execute(text(f"ALTER TABLE signals ADD COLUMN {name} {col_type}"))


class Positions(Base):
    __tablename__ = "positions"
    id = Column(Integer, primary_key=True)
    pair = Column(String(30))
    timeframe = Column(String(10))
    side = Column(String(10))  # LONG/SHORT
    state = Column(String(10))  # PENDING/ACTIVE/CLOSED
    signal_time = Column(DateTime())
    entry_time = Column(DateTime())
    entry_price = Column(Float())
    tp_price = Column(Float())
    sl_price = Column(Float())
    tp_source = Column(String(20))
    sl_source = Column(String(20))
    exit_time = Column(DateTime())
    exit_price = Column(Float())
    exit_reason = Column(String(20))
    last_update = Column(DateTime())


Base.metadata.create_all(engine)
_ensure_columns()


class PaperPortfolio(Base):
    __tablename__ = "paper_portfolio"
    id = Column(Integer, primary_key=True)
    equity = Column(Float())
    updated_at = Column(DateTime())


class PaperPosition(Base):
    __tablename__ = "paper_positions"
    id = Column(Integer, primary_key=True)
    pair = Column(String(30))
    timeframe = Column(String(10))
    side = Column(String(10))  # LONG/SHORT
    direction = Column(String(10))  # BUY/SELL
    entry_time = Column(DateTime())
    entry_price = Column(Float())
    confidence = Column(Float())
    allocation_pct = Column(Float())
    leverage = Column(Float())
    tp_price = Column(Float())
    sl_price = Column(Float())
    trail_price = Column(Float())
    tp_source = Column(String(20))
    sl_source = Column(String(20))
    rationale_text = Column(String(1000))
    debug_json = Column(String(2000))
    notional = Column(Float())
    effective_notional = Column(Float())
    last_price = Column(Float())
    unrealized_pnl = Column(Float())
    unrealized_roi_pct = Column(Float())
    last_state = Column(String(20))
    created_at = Column(DateTime())
    updated_at = Column(DateTime())


class PaperTrade(Base):
    __tablename__ = "paper_trades"
    id = Column(Integer, primary_key=True)
    pair = Column(String(30))
    timeframe = Column(String(10))
    side = Column(String(10))
    direction = Column(String(10))
    entry_time = Column(DateTime())
    entry_price = Column(Float())
    exit_time = Column(DateTime())
    exit_price = Column(Float())
    exit_reason = Column(String(30))
    confidence = Column(Float())
    allocation_pct = Column(Float())
    leverage = Column(Float())
    tp_price = Column(Float())
    sl_price = Column(Float())
    trail_price_final = Column(Float())
    tp_source = Column(String(20))
    sl_source = Column(String(20))
    gross_return_pct = Column(Float())
    net_return_pct = Column(Float())
    pnl_amount = Column(Float())
    equity_before = Column(Float())
    equity_after = Column(Float())
    rationale_text = Column(String(1000))
    debug_json = Column(String(2000))


Base.metadata.create_all(engine)
