"""
ATLAS Futures — 모의 거래소 (paper)
==================================
실제 바이낸스 시세(공개 API, 키 불필요)로 주문 체결을 흉내 내는 가상 거래소.
FuturesREST 와 같은 메서드를 가져서, 봇(FuturesBot)은 **실계좌와 똑같은 코드 경로**로 돈다
(메이커 지정가·거부 후 재주문·4시간 뒤 시장가 전환·조건부 손절·익절·재시작 대조까지).

왜 필요한가: testnet 은 데모 거래소 시세로 신호를 계산해서 실제 시장과 진입이 다르고(2026-11-20 BTC 숏은
실제 시세로는 신호가 없었다), 호가가 얇아 비현실적 체결이 나온다. 그래서 testnet 손익은 판단 근거가 못 된다.
이 모드는 신호·체결을 실제 시세로 계산하므로 "실계좌였으면 얼마였나"를 돈 없이 쌓는다.

체결 규칙 (백테스트와 같은 가정):
  · 지정가: 1분봉이 지정가를 0.05%(LIMIT_THROUGH) 더 뚫고 지나가야 체결, 체결가는 지정가, 메이커 수수료.
    거는 순간 호가를 건너면 메이커 전용(GTX)은 거부(EXPIRED) — 실거래와 같다.
    주문을 건 그 1분봉은 건 시각 이전 가격이 섞여 있어 보지 않고, 대신 매 점검 때 현재 호가로 확인한다.
  · 시장가: 현재 호가(매수는 매도1호가) + 종목별 슬리피지, 테이커 수수료.
  · 손절(STOP_MARKET, 마크가격 기준): 1분 마크가격 봉이 트리거에 닿으면 발동. 체결 기준가는 트리거와 그 1분 체결가 봉 종가 중
    불리한 쪽(봉 시가가 이미 넘어가 있으면 시가) ± 슬리피지 × 1.5, 테이커 수수료. 마크가격은 체결가보다 늦게 움직여서,
    급락 중엔 트리거에 닿을 때 실제 호가가 이미 더 아래에 있다. 손절은 **건 그 1분봉부터** 본다(보수적 — 지정가와 반대).
    거는 순간 이미 넘어가 있으면 -2021 거부.
  · 같은 1분봉에서 손절·익절이 다 닿으면 손절로 본다(보수적).
  · 포지션이 0이 되면 남은 reduceOnly 주문은 만료(EXPIRED) — 실거래 데모에서 관측한 동작.
  · 펀딩비: 실제 정산 기록(/fapi/v1/fundingRate)으로 보유 중 정산분을 지갑에 반영. 정산 주기가 종목·시기마다 바뀔 수 있어
    (8·4·1시간) 매 정시마다 확인하고, 포지션을 줄이거나 닫기 직전에도 밀린 정산을 먼저 반영한다.
  · 주문 규격: reduceOnly 인데 줄일 포지션이 없으면 -2022, 수량·가격 단위가 틀리면 -1111, 최소 주문 금액 미달은 -4164 —
    실거래와 같이 거부해서 봇의 거부 처리 경로도 시험된다.
  · 체결 시각은 그 1분봉 시각으로 기록한다(재시작 뒤 몰아서 판정해도 시각·펀딩이 맞게).
  · 증거금 부족·강제청산은 흉내 내지 않는다 (명목가 상한 × 동시 보유 ÷ 레버리지 < 자산, 청산 거리 > 손절폭 상한 —
    tests/test_fut_core.py 의 설정 일관성 테스트가 지킨다. 위험 1.5%면 명목가 합계 ≤ 150%, 격리 3배 증거금 ≤ 50%)
  · 입출금 없음. 시작 자산은 FUT_PAPER_EQUITY (처음 기동 때만 쓰인다 — 바꾸려면 모의 DB를 지운다).

한계: 호가 깊이·부분 체결·체결 지연은 흉내 내지 않는다. 소액이라 영향은 작지만 실계좌보다 조금 낙관적일 수 있다.
"""

from __future__ import annotations

import json
import logging
import time
from decimal import Decimal
from typing import Any, Callable, Optional

import atlas_fut_config as cfg
from atlas_fut_exchange import BinanceAPIError, FuturesREST, SymbolRules, fmt_dec

log = logging.getLogger('atlas_fut')

MIN_MS = 60_000
FUND_CHECK_MS = 3600_000              # 펀딩 정산 확인 간격 (주기가 8·4·1시간으로 바뀔 수 있어 정시마다)
STATE_KEY = 'paper_ex'
KEEP_FILLS_MS = 30 * 86_400_000
KEEP_DONE_ORDERS_MS = 7 * 86_400_000


class PaperExchange:
    """FuturesREST 대체품. 시세 조회는 실제 거래소(md)에 넘기고, 계좌·주문은 Store 에 JSON 으로 보관한다."""

    def __init__(self, md: FuturesREST, store: Any, equity0: float, *, clock: Callable[[], float] = time.time):
        self.md = md
        self.store = store
        self.clock = clock
        raw = store.get_state(STATE_KEY, '')
        if raw:
            self.s: dict = json.loads(raw)
        else:
            self.s = {'wallet': float(equity0), 'equity0': float(equity0), 'next_id': 1, 'orders': {},
                      'algos': {}, 'pos': {}, 'fills': [], 'income': [], 'fund_ms': {}, 'fund_try': {},
                      'started_ms': self._now()}
            self._save()
        self._last_tick = 0.0
        self._dirty = False

    # ── 기본 ────────────────────────────────────────────────
    @property
    def base_url(self) -> str:
        return f'paper+{self.md.base_url}'

    def _now(self) -> int:
        return int(self.clock() * 1000)

    def _id(self) -> int:
        self.s['next_id'] += 1
        return int(self.s['next_id'])

    def _save(self) -> None:
        now = self._now()
        self.s['fills'] = [f for f in self.s['fills'] if now - int(f['time']) <= KEEP_FILLS_MS]
        self.s['income'] = [x for x in self.s['income'] if now - int(x['time']) <= 2 * KEEP_FILLS_MS]
        for book, key in (('orders', 'status'), ('algos', 'algoStatus')):
            self.s[book] = {k: v for k, v in self.s[book].items()
                            if v[key] == 'NEW' or now - int(v.get('updateTime', v.get('time', now))) <= KEEP_DONE_ORDERS_MS}
        self.store.set_state(STATE_KEY, json.dumps(self.s))

    @staticmethod
    def _pub(o: dict) -> dict:
        return {k: v for k, v in o.items() if k != 'checked_ms'}

    # ── 시세 (실제 거래소로 넘김) ───────────────────────────
    def sync_time(self) -> int:
        return self.md.sync_time()

    def exchange_info(self) -> dict:
        return self.md.exchange_info()

    def rules(self, symbol: str) -> SymbolRules:
        return self.md.rules(symbol)

    def klines(self, symbol: str, interval: str, limit: int = 500, start_ms: Optional[int] = None) -> list[list]:
        return self.md.klines(symbol, interval, limit=limit, start_ms=start_ms)

    def premium_index(self, symbol: Optional[str] = None) -> Any:
        return self.md.premium_index(symbol)

    def book_ticker(self, symbol: str) -> dict:
        return self.md.book_ticker(symbol)

    def _marks(self) -> dict[str, float]:
        return {x['symbol']: float(x['markPrice']) for x in (self.md.premium_index() or [])}

    # ── 계좌 ────────────────────────────────────────────────
    def account(self) -> dict:
        self.tick()
        marks = self._marks() if self.s['pos'] else {}
        upnl = sum(amt * (marks.get(sym, entry) - entry) for sym, (amt, entry) in self.s['pos'].items())
        w = float(self.s['wallet'])
        return {'totalWalletBalance': str(w), 'totalUnrealizedProfit': str(upnl), 'totalMarginBalance': str(w + upnl)}

    def position_risk(self, symbol: Optional[str] = None) -> list[dict]:
        self.tick()
        return [{'symbol': sym, 'positionAmt': str(amt), 'entryPrice': str(entry)}
                for sym, (amt, entry) in self.s['pos'].items() if symbol in (None, sym)]

    def get_position_mode(self) -> bool:
        return False

    def set_position_mode(self, hedge: bool) -> dict:
        return {}

    def get_multi_assets(self) -> bool:
        return False

    def set_leverage(self, symbol: str, leverage: int) -> dict:
        return {'symbol': symbol, 'leverage': leverage}

    def set_margin_type(self, symbol: str, margin_type: str) -> dict:
        return {}

    def income(self, income_type: Optional[str] = None, symbol: Optional[str] = None,
               start_ms: Optional[int] = None, limit: int = 1000) -> list[dict]:
        self.tick()
        rows = [x for x in self.s['income'] if income_type in (None, x['incomeType']) and symbol in (None, x['symbol'])
                and (start_ms is None or int(x['time']) >= start_ms)]
        return rows[-limit:]

    def user_trades(self, symbol: str, start_ms: Optional[int] = None, limit: int = 500) -> list[dict]:
        self.tick()
        since = start_ms if start_ms is not None else self._now() - 7 * 86_400_000
        return [f for f in self.s['fills'] if f['symbol'] == symbol and int(f['time']) >= since][-limit:]

    # ── 주문 ────────────────────────────────────────────────
    def new_order(self, symbol: str, side: str, order_type: str, quantity: Decimal, *,
                  price: Optional[Decimal] = None, time_in_force: Optional[str] = None,
                  reduce_only: bool = False, client_id: Optional[str] = None) -> dict:
        self.tick(force=True)                 # 주문 직전 상태를 최신으로 (취소·체결 경합을 실거래처럼)
        self._validate(symbol, side, order_type, quantity, price, reduce_only)
        now = self._now()
        oid = self._id()
        o = {'orderId': oid, 'clientOrderId': client_id or f'paper_{oid}', 'symbol': symbol, 'side': side,
             'type': order_type, 'origQty': fmt_dec(Decimal(str(quantity))),
             'price': fmt_dec(Decimal(str(price))) if price is not None else '0', 'status': 'NEW',
             'executedQty': '0', 'avgPrice': '0', 'cumQuote': '0', 'reduceOnly': bool(reduce_only),
             'timeInForce': time_in_force, 'time': now, 'updateTime': now, 'checked_ms': now // MIN_MS * MIN_MS + MIN_MS}
        qty = float(quantity)
        if order_type == 'MARKET':
            bt = self.md.book_ticker(symbol)
            sign = 1 if side == 'BUY' else -1
            px = float(bt['askPrice'] if side == 'BUY' else bt['bidPrice']) * (1 + sign * cfg.slip_for(symbol))
            self._fill(o, px, qty, maker=False)
        elif order_type == 'LIMIT':
            if price is None:
                raise BinanceAPIError(400, -1102, 'Mandatory parameter price was not sent (paper)', '/fapi/v1/order')
            bt = self.md.book_ticker(symbol)
            bid, ask, lp = float(bt['bidPrice']), float(bt['askPrice']), float(price)
            crosses = (side == 'BUY' and lp >= ask) or (side == 'SELL' and lp <= bid)
            if crosses and time_in_force == 'GTX':
                o['status'] = 'EXPIRED'                     # 메이커 전용이 호가를 건너면 거래소가 바로 만료시킨다
            elif crosses:
                sign = 1 if side == 'BUY' else -1
                self._fill(o, (ask if side == 'BUY' else bid) * (1 + sign * cfg.slip_for(symbol)), qty, maker=False)
        else:
            raise BinanceAPIError(400, -1116, f'Invalid orderType {order_type} (paper)', '/fapi/v1/order')
        self.s['orders'][str(oid)] = o
        self._save()
        return self._pub(o)

    def _validate(self, symbol: str, side: str, order_type: str, quantity: Decimal,
                  price: Optional[Decimal], reduce_only: bool) -> None:
        """실거래가 거부하는 주문은 여기서도 거부한다 — 그래야 봇의 거부 처리 경로가 시험된다."""
        r = self.md.rules(symbol)
        q = Decimal(str(quantity))
        step = r.market_step if order_type == 'MARKET' else r.step
        if q <= 0 or (step > 0 and q % step != 0) or q < (r.market_min_qty if order_type == 'MARKET' else r.min_qty):
            raise BinanceAPIError(400, -1111, f'Quantity {q} invalid for step {step} (paper)', '/fapi/v1/order')
        if price is not None and r.tick > 0 and Decimal(str(price)) % r.tick != 0:
            raise BinanceAPIError(400, -1111, f'Price {price} invalid for tick {r.tick} (paper)', '/fapi/v1/order')
        amt = self.s['pos'].get(symbol, [0.0, 0.0])[0]
        if reduce_only:
            if amt == 0 or (amt > 0) == (side == 'BUY'):
                raise BinanceAPIError(400, -2022, 'ReduceOnly Order is rejected.', '/fapi/v1/order')
            return
        if price is not None:
            ref = float(price)
        else:
            ref = float(self.md.book_ticker(symbol)['askPrice' if side == 'BUY' else 'bidPrice'])
        if q * Decimal(str(ref)) < r.min_notional:
            raise BinanceAPIError(400, -4164, f"Order's notional must be no smaller than {r.min_notional} (paper)",
                                  '/fapi/v1/order')

    def _find_order(self, order_id: Optional[int], client_id: Optional[str]) -> dict:
        if order_id is not None and str(order_id) in self.s['orders']:
            return self.s['orders'][str(order_id)]
        for o in self.s['orders'].values():
            if client_id and o['clientOrderId'] == client_id:
                return o
        raise BinanceAPIError(400, -2013, 'Order does not exist.', '/fapi/v1/order')

    def query_order(self, symbol: str, order_id: Optional[int] = None, client_id: Optional[str] = None) -> dict:
        self.tick()
        return self._pub(self._find_order(order_id, client_id))

    def cancel_order(self, symbol: str, order_id: Optional[int] = None, client_id: Optional[str] = None) -> dict:
        self.tick(force=True)                 # 취소 직전에 체결됐으면 실거래처럼 -2011
        o = self._find_order(order_id, client_id)
        if o['status'] not in ('NEW', 'PARTIALLY_FILLED'):
            raise BinanceAPIError(400, -2011, 'Unknown order sent.', '/fapi/v1/order')
        o.update(status='CANCELED', updateTime=self._now())
        self._save()
        return self._pub(o)

    def open_orders(self, symbol: Optional[str] = None) -> list[dict]:
        self.tick()
        return [self._pub(o) for o in self.s['orders'].values()
                if o['status'] in ('NEW', 'PARTIALLY_FILLED') and symbol in (None, o['symbol'])]

    def new_stop_market(self, symbol: str, side: str, quantity: Decimal, trigger: Decimal, *,
                        working_type: str = 'MARK_PRICE', client_algo_id: Optional[str] = None) -> dict:
        self.tick(force=True)
        trig = float(trigger)
        mark = self._marks().get(symbol, 0.0)
        if mark and ((side == 'BUY' and mark >= trig) or (side == 'SELL' and mark <= trig)):
            raise BinanceAPIError(400, -2021, 'Order would immediately trigger.', '/fapi/v1/algoOrder')
        now = self._now()
        aid = self._id()
        a = {'algoId': aid, 'clientAlgoId': client_algo_id or f'paper_{aid}', 'algoType': 'CONDITIONAL',
             'orderType': 'STOP_MARKET', 'symbol': symbol, 'side': side, 'quantity': fmt_dec(Decimal(str(quantity))),
             'triggerPrice': fmt_dec(Decimal(str(trigger))), 'workingType': working_type, 'reduceOnly': True,
             'algoStatus': 'NEW', 'createTime': now, 'updateTime': now, 'checked_ms': now // MIN_MS * MIN_MS}
        self.s['algos'][str(aid)] = a
        self._save()
        return self._pub(a)

    def _find_algo(self, algo_id: Optional[int], client_algo_id: Optional[str]) -> dict:
        if algo_id is not None and str(algo_id) in self.s['algos']:
            return self.s['algos'][str(algo_id)]
        for a in self.s['algos'].values():
            if client_algo_id and a['clientAlgoId'] == client_algo_id:
                return a
        raise BinanceAPIError(400, -2013, 'Order does not exist.', '/fapi/v1/algoOrder')

    def query_algo_order(self, algo_id: Optional[int] = None, client_algo_id: Optional[str] = None) -> dict:
        self.tick()
        return self._pub(self._find_algo(algo_id, client_algo_id))

    def cancel_algo_order(self, algo_id: Optional[int] = None, client_algo_id: Optional[str] = None) -> dict:
        self.tick(force=True)
        a = self._find_algo(algo_id, client_algo_id)
        if a['algoStatus'] != 'NEW':
            raise BinanceAPIError(400, -2011, 'Unknown order sent.', '/fapi/v1/algoOrder')
        a.update(algoStatus='CANCELED', updateTime=self._now())
        self._save()
        return self._pub(a)

    def open_algo_orders(self, symbol: Optional[str] = None) -> list[dict]:
        self.tick()
        return [self._pub(a) for a in self.s['algos'].values() if a['algoStatus'] == 'NEW' and symbol in (None, a['symbol'])]

    # ── 체결 ────────────────────────────────────────────────
    def _fill(self, o: dict, px: float, qty: float, maker: bool, algo: bool = False,
              at_ms: Optional[int] = None) -> None:
        sym = o['symbol']
        sign = 1 if o['side'] == 'BUY' else -1
        amt, entry = self.s['pos'].get(sym, [0.0, 0.0])
        now = at_ms if at_ms is not None else self._now()
        status_key = 'algoStatus' if algo else 'status'
        if o.get('reduceOnly'):
            qty = 0.0 if (amt == 0 or (amt > 0) == (sign > 0)) else min(qty, abs(amt))
        if qty <= 0:
            o.update({status_key: 'EXPIRED', 'updateTime': now})
            return
        if amt != 0 and (amt > 0) != (sign > 0):
            self._settle_symbol(sym, amt, now)         # 줄이거나 닫기 전에 밀린 펀딩부터 (닫히면 다시 못 센다)
        realized = 0.0
        if amt == 0 or (amt > 0) == (sign > 0):
            new = amt + sign * qty
            entry = (abs(amt) * entry + qty * px) / abs(new)
            if amt == 0:
                self.s['fund_ms'][sym] = now
        else:
            realized = min(qty, abs(amt)) * (px - entry) * (1 if amt > 0 else -1)
            new = amt + sign * qty
            if abs(new) > 1e-12 and (new > 0) != (amt > 0):
                entry = px                                  # 반대로 넘어감 (봇은 이렇게 주문하지 않는다)
        new = round(new, 10)
        fee = px * qty * (cfg.FUT_MAKER_FEE if maker else cfg.FUT_TAKER_FEE)
        self.s['wallet'] = float(self.s['wallet']) + realized - fee
        if new == 0:
            self.s['pos'].pop(sym, None)
        else:
            self.s['pos'][sym] = [new, entry]
        ref = o.get('orderId') if not algo else o.get('algoId')
        self.s['fills'].append({'symbol': sym, 'side': o['side'], 'price': str(px), 'qty': str(qty),
                                'realizedPnl': str(realized), 'commission': str(fee), 'commissionAsset': 'USDT',
                                'time': now, 'orderId': ref, 'maker': maker})
        self._dirty = True
        o.update({status_key: 'FINISHED' if algo else 'FILLED', 'executedQty': fmt_dec(Decimal(str(qty))),
                  'avgPrice': str(px), 'cumQuote': str(px * qty), 'updateTime': now})
        if new == 0:
            self._expire_reduce_only(sym)

    def _expire_reduce_only(self, sym: str) -> None:
        now = self._now()
        for o in self.s['orders'].values():
            if o['symbol'] == sym and o['status'] == 'NEW' and o.get('reduceOnly'):
                o.update(status='EXPIRED', updateTime=now)
        for a in self.s['algos'].values():
            if a['symbol'] == sym and a['algoStatus'] == 'NEW':
                a.update(algoStatus='EXPIRED', updateTime=now)

    def _stop_px(self, a: dict, ref_px: float) -> float:
        sign = 1 if a['side'] == 'BUY' else -1
        return ref_px * (1 + sign * cfg.slip_for(a['symbol']) * cfg.STOP_SLIP_MULT)

    def _try_stop(self, a: dict, hi: float, lo: float, open_px: float, trade_open: float, trade_ref: float,
                  at_ms: Optional[int] = None) -> bool:
        """hi/lo/open_px 는 마크가격, trade_open/trade_ref 는 체결가(봉 시가, 그리고 봉 종가 또는 지금 호가)."""
        trig = float(a['triggerPrice'])
        if a['side'] == 'BUY' and hi >= trig:
            base = max(trade_open, trig) if open_px >= trig else max(trig, trade_ref)
        elif a['side'] == 'SELL' and lo <= trig:
            base = min(trade_open, trig) if open_px <= trig else min(trig, trade_ref)
        else:
            return False
        self._fill(a, self._stop_px(a, base), float(a['quantity']), maker=False, algo=True, at_ms=at_ms)
        return True

    def _try_limit(self, o: dict, hi: float, lo: float, at_ms: Optional[int] = None) -> bool:
        lp = float(o['price'])
        if (o['side'] == 'BUY' and lo <= lp * (1 - cfg.LIMIT_THROUGH)) or \
           (o['side'] == 'SELL' and hi >= lp * (1 + cfg.LIMIT_THROUGH)):
            self._fill(o, lp, float(o['origQty']), maker=True, at_ms=at_ms)
            return True
        return False

    def tick(self, force: bool = False) -> None:
        """걸린 주문을 실제 시세로 체결 판정한다. 봇이 거래소를 부를 때마다 불리고, PAPER_TICK_SEC 마다 한 번만 돈다."""
        wall = self.clock()
        if not force and wall - self._last_tick < cfg.PAPER_TICK_SEC:
            return
        self._last_tick = wall
        now = self._now()
        pend: dict[str, list[dict]] = {}
        for o in self.s['orders'].values():
            if o['status'] == 'NEW' and o['type'] == 'LIMIT':
                pend.setdefault(o['symbol'], []).append(o)
        for a in self.s['algos'].values():
            if a['algoStatus'] == 'NEW':
                pend.setdefault(a['symbol'], []).append(a)
        changed = False
        try:
            marks = self._marks() if any(any('algoId' in it for it in v) for v in pend.values()) else {}
            for sym, items in pend.items():
                changed |= self._replay(sym, items, now)
                changed |= self._check_now(sym, items, marks)
            changed |= self._settle_funding(now)
        finally:
            # 중간 종목에서 네트워크 오류가 나도 앞 종목의 체결은 저장한다 — 안 그러면 재시작 때 체결이 사라지거나 두 번 된다
            if changed or self._dirty:
                self._save()
                self._dirty = False

    def _replay(self, sym: str, items: list[dict], now: int) -> bool:
        """주문을 건 다음 1분봉부터 지금까지: 손절(마크가격 봉) 먼저, 그다음 지정가(체결가 봉)."""
        start = min(int(it['checked_ms']) for it in items)
        if start > now:
            return False
        changed = False
        cur = start
        while cur <= now:
            trade = self.md.klines(sym, '1m', limit=1500, start_ms=cur) or []
            if not trade:
                break
            mk = self.md.request('GET', '/fapi/v1/markPriceKlines',
                                 {'symbol': sym, 'interval': '1m', 'startTime': cur, 'limit': 1500}, retries=2) or []
            mark_by_t = {int(k[0]): k for k in mk}
            for k in trade:
                t = int(k[0])
                if t > now:
                    break
                to, th, tl, tc = float(k[1]), float(k[2]), float(k[3]), float(k[4])
                m = mark_by_t.get(t)
                mo, mh, ml = (float(m[1]), float(m[2]), float(m[3])) if m else (to, th, tl)
                for it in items:
                    if 'algoId' in it and it['algoStatus'] == 'NEW' and int(it['checked_ms']) <= t:
                        changed |= self._try_stop(it, mh, ml, mo, to, tc, at_ms=t)
                for it in items:
                    if 'orderId' in it and it['status'] == 'NEW' and int(it['checked_ms']) <= t:
                        changed |= self._try_limit(it, th, tl, at_ms=t)
                if t + MIN_MS <= now:                         # 다 끝난 봉만 '확인 완료'로 넘긴다
                    for it in items:
                        if int(it['checked_ms']) <= t:
                            it['checked_ms'] = t + MIN_MS
                            changed = True
            last = int(trade[-1][0])
            if len(trade) < 1500 or last + MIN_MS > now:
                break
            cur = last + MIN_MS
        return changed

    def _check_now(self, sym: str, items: list[dict], marks: dict[str, float]) -> bool:
        """지금 이 순간의 마크가격·호가로 확인 (주문을 건 그 1분 안의 움직임을 놓치지 않으려고)."""
        changed = False
        mark = marks.get(sym, 0.0)
        stops = [a for a in items if 'algoId' in a and a['algoStatus'] == 'NEW']
        limits = [o for o in items if 'orderId' in o and o['status'] == 'NEW']
        if not (limits or (stops and mark)):
            return False
        bt = self.md.book_ticker(sym)
        bid, ask = float(bt['bidPrice']), float(bt['askPrice'])
        if mark:
            for a in stops:
                changed |= self._try_stop(a, mark, mark, mark, mark, ask if a['side'] == 'BUY' else bid)
        if limits:
            for o in limits:
                changed |= self._try_limit(o, bid, ask)       # 매도 지정가는 매수호가가, 매수 지정가는 매도호가가 넘어와야
        return changed

    def _settle_symbol(self, sym: str, amt: float, upto: int) -> None:
        """(마지막 반영 시각, upto] 사이의 실제 펀딩 정산을 지갑에 반영한다."""
        last = int(self.s['fund_ms'].get(sym, upto))
        if upto // FUND_CHECK_MS * FUND_CHECK_MS <= last:
            return                                   # 그 사이에 정시가 없었다 — 정산이 있을 수 없음
        rows = self.md.request('GET', '/fapi/v1/fundingRate',
                               {'symbol': sym, 'startTime': last + 1, 'limit': 1000}, retries=2) or []
        for r in sorted(rows, key=lambda x: int(x['fundingTime'])):
            ft = int(r['fundingTime'])
            if ft <= last or ft > upto:
                continue
            mark = float(r.get('markPrice') or 0) or self._marks().get(sym, 0.0)
            amount = -amt * mark * float(r['fundingRate'])
            self.s['wallet'] = float(self.s['wallet']) + amount
            self.s['income'].append({'symbol': sym, 'incomeType': 'FUNDING_FEE', 'income': str(amount),
                                     'asset': 'USDT', 'time': ft})
            last = ft
            self._dirty = True
        self.s['fund_ms'][sym] = last

    def _settle_funding(self, now: int) -> bool:
        changed = False
        for sym, (amt, _entry) in list(self.s['pos'].items()):
            last = int(self.s['fund_ms'].get(sym, now))
            nxt = (last // FUND_CHECK_MS + 1) * FUND_CHECK_MS
            if now < nxt + MIN_MS or now - int(self.s['fund_try'].get(sym, 0)) < 600_000:
                continue
            self.s['fund_try'][sym] = now
            self._settle_symbol(sym, amt, now)
            changed = True
        return changed
