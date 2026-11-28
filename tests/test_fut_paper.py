"""atlas_fut_paper — 모의 거래소가 실제 시세로 체결을 흉내 내고, 봇이 그 위에서 실계좌와 같은 경로로 도는지."""

from dataclasses import replace
from decimal import Decimal

import atlas_fut_config as cfg
import atlas_fut_core as core
import atlas_fut_main as fm
from atlas_fut_exchange import BinanceAPIError
from atlas_fut_paper import FUND_PERIOD_MS, MIN_MS, PaperExchange
from tests.test_fut_engine import DAY0, RULES, Clock, _with_breakout

SYM = 'ETHUSDT'


class FakeMD:
    """실제 거래소의 공개 시세 API 흉내 (네트워크 없음)."""
    base_url = 'https://fake'

    def __init__(self, clock):
        self.clock = clock
        self.daily: dict = {}
        self.book: dict = {}
        self.mark: dict = {}
        self.funding: dict = {}
        self.minutes: dict = {}         # symbol → {t: [t, o, h, l, c, v]}
        self.mark_minutes: dict = {}
        self.funding_rows: dict = {}

    def now(self):
        return int(self.clock.ms)

    def sync_time(self):
        return 0

    def exchange_info(self):
        return {}

    def rules(self, symbol):
        return replace(RULES, symbol=symbol)

    def klines(self, symbol, interval, limit=500, start_ms=None):
        if interval == '1d':
            return list(self.daily.get(symbol, []))
        rows = sorted(self.minutes.get(symbol, {}).values())
        return [r for r in rows if (start_ms is None or r[0] >= start_ms) and r[0] <= self.now()][:limit]

    def premium_index(self, symbol=None):
        rows = [{'symbol': s, 'markPrice': str(m), 'lastFundingRate': str(self.funding.get(s, 0.0001))}
                for s, m in self.mark.items()]
        return next(r for r in rows if r['symbol'] == symbol) if symbol else rows

    def book_ticker(self, symbol):
        b, a = self.book[symbol]
        return {'bidPrice': str(b), 'askPrice': str(a)}

    def request(self, method, path, params=None, *, signed=False, retries=0):
        p = params or {}
        if path == '/fapi/v1/markPriceKlines':
            rows = sorted(self.mark_minutes.get(p['symbol'], {}).values())
            return [r for r in rows if r[0] >= p['startTime'] and r[0] <= self.now()][:p['limit']]
        if path == '/fapi/v1/fundingRate':
            return [r for r in self.funding_rows.get(p['symbol'], []) if int(r['fundingTime']) >= p['startTime']]
        raise AssertionError(path)

    # 도우미
    def minute(self, symbol, t, o, h, l, c, mark=None):
        self.minutes.setdefault(symbol, {})[t] = [t, o, h, l, c, 1.0]
        mo, mh, ml, mc = mark or (o, h, l, c)
        self.mark_minutes.setdefault(symbol, {})[t] = [t, mo, mh, ml, mc]


def _paper(equity=10_000.0, clock_ms=DAY0 + 90_000):
    clock = Clock(clock_ms)
    md = FakeMD(clock)
    store = fm.Store(':memory:')
    ex = PaperExchange(md, store, equity, clock=clock)
    return ex, md, store, clock


def _paper_bot(regime='TRENDING_UP'):
    ex, md, store, clock = _paper()
    msgs: list[str] = []
    bot = fm.FuturesBot(ex, store, msgs.append, mode='paper', clock=clock)

    def fixed_regime():
        bot.last_regime = regime
        return regime, core.RegimeInputs(64000, 76000, 33.0, 1.0, 0.04), 30.0

    bot.current_regime = fixed_regime
    return bot, ex, md, store, clock, msgs


def _step(clock, sec=30):
    clock.ms += sec * 1000


def _enter_long(bot, ex, md, store, clock):
    """일봉 돌파 → 지정가 → 다음 1분봉에서 체결 → 손절·익절 등록까지."""
    _with_breakout(md)
    rep = bot.on_day_close()
    e = store.entries()[SYM]
    lp = float(e['price'])
    t1 = (clock.ms // MIN_MS + 1) * MIN_MS                       # 주문을 건 다음 분
    md.minute(SYM, t1, 112.0, 112.1, lp * (1 - cfg.LIMIT_THROUGH) - 0.01, 112.0)
    clock.ms = t1 + 70_000
    bot.poll()
    return rep, lp, store.positions()[SYM]


def test_full_long_trade_stops_out_at_about_one_r():
    bot, ex, md, store, clock, msgs = _paper_bot()
    rep, lp, pos = _enter_long(bot, ex, md, store, clock)
    assert rep['entries'] and float(pos['entry']) == lp and pos['maker'] is True
    assert ex.open_algo_orders() and ex.open_orders()                       # 손절·익절이 모의 거래소에 걸림
    w0 = float(ex.account()['totalWalletBalance'])
    trig = float(ex.open_algo_orders()[0]['triggerPrice'])
    t2 = (clock.ms // MIN_MS + 1) * MIN_MS
    md.minute(SYM, t2, 111.0, 111.2, trig - 1, trig - 0.5, mark=(111.0, 111.2, trig - 0.2, trig - 0.1))
    md.mark[SYM] = trig - 0.1
    md.book[SYM] = (trig - 0.2, trig)
    clock.ms = t2 + 70_000
    bot.poll()
    assert store.positions() == {} and not ex.open_algo_orders() and not ex.open_orders()   # 익절은 같이 만료
    tr = store.trades()[0]
    assert tr['reason'] == 'SL' and -1.25 < tr['net_r'] < -0.95
    delta = float(ex.account()['totalWalletBalance']) - w0            # 진입 수수료는 w0 전에 이미 빠짐
    assert delta < 0 and abs(delta - tr['pnl']) < 1.0                  # 실현손익 - 청산 수수료
    assert any('청산(SL)' in m for m in msgs)


def test_take_profit_fill_records_tp():
    bot, ex, md, store, clock, msgs = _paper_bot()
    _enter_long(bot, ex, md, store, clock)
    tp = float(ex.open_orders()[0]['price'])
    t2 = (clock.ms // MIN_MS + 1) * MIN_MS
    md.minute(SYM, t2, 113.0, tp * (1 + cfg.LIMIT_THROUGH) + 0.05, 112.9, tp)
    clock.ms = t2 + 70_000
    bot.poll()
    tr = store.trades()[0]
    assert tr['reason'] == 'TP' and tr['net_r'] > 1.0 and store.positions() == {}
    assert not ex.open_algo_orders()


def test_same_minute_touching_stop_and_tp_counts_as_stop():
    bot, ex, md, store, clock, msgs = _paper_bot()
    _enter_long(bot, ex, md, store, clock)
    trig = float(ex.open_algo_orders()[0]['triggerPrice'])
    tp = float(ex.open_orders()[0]['price'])
    t2 = (clock.ms // MIN_MS + 1) * MIN_MS
    md.minute(SYM, t2, 112.0, tp * 1.01, trig * 0.99, 112.0)
    clock.ms = t2 + 70_000
    bot.poll()
    assert store.trades()[0]['reason'] == 'SL'


def test_post_only_rejected_when_crossing_book():
    ex, md, store, clock = _paper()
    md.book[SYM] = (100.0, 100.1)
    o = ex.new_order(SYM, 'BUY', 'LIMIT', Decimal('1'), price=Decimal('100.1'), time_in_force='GTX')
    assert o['status'] == 'EXPIRED' and ex.position_risk() == []
    o = ex.new_order(SYM, 'BUY', 'LIMIT', Decimal('1'), price=Decimal('99.9'), time_in_force='GTX')
    assert o['status'] == 'NEW'


def test_limit_ignores_the_minute_it_was_placed_in():
    """건 그 1분봉에는 건 시각 이전 가격이 섞여 있다 — 그걸로 체결시키면 미래 정보로 산 셈이 된다."""
    ex, md, store, clock = _paper(clock_ms=DAY0 + 30_000)
    md.book[SYM] = (100.0, 100.1)
    o = ex.new_order(SYM, 'BUY', 'LIMIT', Decimal('1'), price=Decimal('99.0'), time_in_force='GTX')
    md.minute(SYM, DAY0, 100.0, 100.2, 98.0, 100.0)                  # 건 분: 저가가 지정가 아래였지만 건 시각 이전
    md.minute(SYM, DAY0 + MIN_MS, 100.0, 100.2, 99.0, 100.0)         # 다음 분: 정확히 지정가 — 0.05% 더 뚫어야 체결
    clock.ms = DAY0 + 2 * MIN_MS + 5_000
    ex.tick(force=True)
    assert ex.query_order(SYM, o['orderId'])['status'] == 'NEW'
    md.minute(SYM, DAY0 + 2 * MIN_MS, 100.0, 100.2, 98.9, 99.5)
    clock.ms = DAY0 + 3 * MIN_MS + 5_000
    ex.tick(force=True)
    q = ex.query_order(SYM, o['orderId'])
    assert q['status'] == 'FILLED' and float(q['avgPrice']) == 99.0
    assert ex.user_trades(SYM)[0]['maker'] is True


def test_limit_fills_on_live_book_within_its_minute():
    ex, md, store, clock = _paper(clock_ms=DAY0 + 30_000)
    md.book[SYM] = (100.0, 100.1)
    o = ex.new_order(SYM, 'SELL', 'LIMIT', Decimal('1'), price=Decimal('101.0'), time_in_force='GTX')
    md.book[SYM] = (101.1, 101.2)                                    # 매수호가가 지정가를 넘어옴
    clock.ms += 10_000
    assert ex.query_order(SYM, o['orderId'])['status'] == 'FILLED'
    assert float(ex.position_risk()[0]['positionAmt']) == -1.0


def test_market_order_pays_spread_slippage_and_taker_fee():
    ex, md, store, clock = _paper(equity=1_000.0)
    md.book[SYM] = (100.0, 100.1)
    o = ex.new_order(SYM, 'BUY', 'MARKET', Decimal('2'))
    px = 100.1 * (1 + cfg.slip_for(SYM))
    assert o['status'] == 'FILLED' and abs(float(o['avgPrice']) - px) < 1e-9
    assert abs(float(ex.account()['totalWalletBalance']) - (1_000 - px * 2 * cfg.FUT_TAKER_FEE)) < 1e-9
    md.mark[SYM] = 110.0
    acc = ex.account()
    assert abs(float(acc['totalMarginBalance']) - float(acc['totalWalletBalance']) - 2 * (110.0 - px)) < 1e-9


def test_reduce_only_never_opens_or_flips():
    ex, md, store, clock = _paper()
    md.book[SYM] = (100.0, 100.1)
    o = ex.new_order(SYM, 'SELL', 'MARKET', Decimal('1'), reduce_only=True)
    assert o['status'] == 'EXPIRED' and ex.position_risk() == []
    ex.new_order(SYM, 'BUY', 'MARKET', Decimal('1'))
    ex.new_order(SYM, 'SELL', 'MARKET', Decimal('5'), reduce_only=True)
    assert ex.position_risk() == []


def test_stop_that_would_trigger_immediately_is_rejected():
    ex, md, store, clock = _paper()
    md.mark[SYM] = 100.0
    try:
        ex.new_stop_market(SYM, 'SELL', Decimal('1'), Decimal('100.5'))
        raise AssertionError('should reject')
    except BinanceAPIError as e:
        assert e.code == -2021
    a = ex.new_stop_market(SYM, 'SELL', Decimal('1'), Decimal('99'))
    assert a['algoStatus'] == 'NEW' and ex.cancel_algo_order(a['algoId'])['algoStatus'] == 'CANCELED'
    try:
        ex.cancel_algo_order(a['algoId'])
        raise AssertionError('should refuse second cancel')
    except BinanceAPIError as e:
        assert e.code == -2011


def test_gap_through_stop_fills_at_open_not_trigger():
    """마크가격 봉 시가가 이미 트리거를 넘어 있으면(갭) 트리거가 아니라 시가 근처에서 체결된다."""
    ex, md, store, clock = _paper(clock_ms=DAY0 + 30_000)
    md.book[SYM] = (100.0, 100.1)
    md.mark[SYM] = 100.0
    ex.new_order(SYM, 'BUY', 'MARKET', Decimal('1'))
    ex.new_stop_market(SYM, 'SELL', Decimal('1'), Decimal('95'))
    md.minute(SYM, DAY0 + MIN_MS, 90.0, 91.0, 89.0, 90.5)
    md.mark[SYM] = 90.0
    clock.ms = DAY0 + 2 * MIN_MS + 5_000
    ex.tick(force=True)
    f = ex.user_trades(SYM)[-1]
    assert f['side'] == 'SELL' and abs(float(f['price']) - 90.0 * (1 - cfg.slip_for(SYM) * cfg.STOP_SLIP_MULT)) < 1e-9


def test_funding_is_settled_from_real_records():
    ex, md, store, clock = _paper(equity=1_000.0, clock_ms=DAY0 + 3600_000)
    md.book[SYM] = (100.0, 100.1)
    md.mark[SYM] = 100.0
    ex.new_order(SYM, 'SELL', 'MARKET', Decimal('3'))                # 숏 3개
    w0 = float(ex.account()['totalWalletBalance'])
    ft = DAY0 + FUND_PERIOD_MS
    md.funding_rows[SYM] = [{'fundingTime': ft, 'fundingRate': '0.0001', 'markPrice': '100'}]
    clock.ms = ft + 2 * MIN_MS
    ex.tick(force=True)
    assert abs(float(ex.account()['totalWalletBalance']) - w0 - 3 * 100 * 0.0001) < 1e-9   # 플러스 펀딩 → 숏이 받음
    assert ex.income(income_type='FUNDING_FEE', symbol=SYM)[0]['time'] == ft


def test_state_survives_restart_and_ignores_new_start_equity():
    ex, md, store, clock = _paper(equity=1_000.0)
    md.book[SYM] = (100.0, 100.1)
    o = ex.new_order(SYM, 'BUY', 'LIMIT', Decimal('1'), price=Decimal('99'), time_in_force='GTX',
                     client_id='atlE1')
    ex2 = PaperExchange(md, store, 5_000.0, clock=clock)
    assert float(ex2.account()['totalWalletBalance']) == 1_000.0
    assert ex2.query_order(SYM, client_id='atlE1')['orderId'] == o['orderId']
    try:
        ex2.query_order(SYM, client_id='nope')
        raise AssertionError('should be -2013')
    except BinanceAPIError as e:
        assert e.code == -2013


def test_load_settings_paper_uses_real_prices_and_no_keys():
    s = fm.load_settings({'FUT_MODE': 'paper', 'FUT_API_KEY': 'demo', 'FUT_API_SECRET': 'x',
                          'FUT_BASE_URL': 'https://demo-fapi.binance.com'})
    assert s.trading and s.api_key == '' and s.api_secret == '' and s.base_url == cfg.FUT_LIVE_BASE_URL
    assert str(s.db_file).endswith('atlas_fut_paper.db') and s.paper_equity == 1000.0
    assert fm.load_settings({'FUT_MODE': 'paper', 'FUT_PAPER_EQUITY': '700'}).paper_equity == 700.0
    assert str(fm.load_settings({'FUT_MODE': 'testnet', 'FUT_API_KEY': 'k', 'FUT_API_SECRET': 's'}).db_file).endswith('atlas_fut.db')


def test_check_report_shows_paper_record():
    bot, ex, md, store, clock, msgs = _paper_bot()
    md.mark.update(dict.fromkeys(cfg.FUT_UNIVERSE, 100.0))
    lines = fm.check_report(bot)
    assert any('모의' in ln for ln in lines) and any(ln.startswith('거래 기록(paper): 0건') for ln in lines)


def test_closing_position_expires_leftover_reduce_only_orders():
    """봇이 꺼져 있어도 포지션이 닫히면 남은 익절·손절이 거래소에서 만료된다 (실거래 데모에서 관측한 동작)."""
    ex, md, store, clock = _paper()
    md.book[SYM] = (100.0, 100.1)
    md.mark[SYM] = 100.0
    ex.new_order(SYM, 'BUY', 'MARKET', Decimal('1'))
    tp = ex.new_order(SYM, 'SELL', 'LIMIT', Decimal('1'), price=Decimal('120'), time_in_force='GTC', reduce_only=True)
    sl = ex.new_stop_market(SYM, 'SELL', Decimal('1'), Decimal('90'))
    ex.new_order(SYM, 'SELL', 'MARKET', Decimal('1'), reduce_only=True)
    assert ex.query_order(SYM, tp['orderId'])['status'] == 'EXPIRED'
    assert ex.query_algo_order(sl['algoId'])['algoStatus'] == 'EXPIRED'
    assert ex.open_orders() == [] and ex.open_algo_orders() == []
