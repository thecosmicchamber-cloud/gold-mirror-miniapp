import asyncio
import os
import urllib.parse
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd
import pytz
import yfinance as yf
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI(title="Gold Mirror Signal Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
LAST_ALERT_KEY = ""


def send_telegram_message(text: str):
    if not BOT_TOKEN or not CHAT_ID:
        return False, "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in Render Environment"
    try:
        url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
        payload = urllib.parse.urlencode({
            "chat_id": CHAT_ID,
            "text": text,
            "parse_mode": "HTML",
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            return True, resp.read().decode("utf-8")
    except Exception as exc:
        return False, str(exc)


@app.get("/")
def serve_home():
    return FileResponse("index.html")


@app.get("/api/test-alert")
def test_alert():
    gmt = pytz.timezone("GMT")
    now_str = datetime.now(gmt).strftime("%H:%M GMT")
    msg = (
        f"👑 <b>Gold Mirror BOT — Alert System Active!</b>\n"
        f"🕒 Time: <b>{now_str}</b> (Ghana Time)\n"
        f"🔥 Monitoring London (08:00–11:30) &amp; NY (14:30–16:30) Killzones.\n"
        f"✅ You will receive instant BUY/SELL alerts when all mirrors align."
    )
    ok, detail = send_telegram_message(msg)
    return {"sent": ok, "detail": detail}


def get_ghana_session():
    gmt = pytz.timezone("GMT")
    now = datetime.now(gmt)
    weekday = now.weekday()
    hour = now.hour
    minute = now.minute
    total_mins = hour * 60 + minute

    if weekday == 5 or (weekday == 4 and hour >= 22) or (weekday == 6 and hour < 22):
        return {
            "is_open": False,
            "is_killzone": False,
            "name": "Weekend (Opens Sun 22:00 GMT)",
            "time_gmt": now.strftime("%H:%M GMT"),
        }

    if 0 <= total_mins <= 420:
        return {
            "is_open": True,
            "is_killzone": False,
            "name": "Asian Range (00:00–07:00 GMT)",
            "time_gmt": now.strftime("%H:%M GMT"),
        }

    if 480 <= total_mins <= 690:
        return {
            "is_open": True,
            "is_killzone": True,
            "name": "London Killzone (08:00–11:30 GMT)",
            "time_gmt": now.strftime("%H:%M GMT"),
        }

    if 870 <= total_mins <= 990:
        return {
            "is_open": True,
            "is_killzone": True,
            "name": "NY Open Spike (14:30–16:30 GMT)",
            "time_gmt": now.strftime("%H:%M GMT"),
        }

    return {
        "is_open": True,
        "is_killzone": False,
        "name": "Off-Peak / Mid-Session",
        "time_gmt": now.strftime("%H:%M GMT"),
    }


def fetch_clean_df(ticker: str, interval: str = "15m", period: str = "5d"):
    df = yf.download(ticker, interval=interval, period=period, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("GMT")
    else:
        df.index = df.index.tz_convert("GMT")
    return df


def compute_indicators(df: pd.DataFrame):
    df = df.copy()
    df["Date"] = df.index.date
    vol = df["Volume"] if "Volume" in df.columns else pd.Series(1.0, index=df.index)
    vol = vol.fillna(1.0)
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    tp_vol = tp * vol
    cum_tp_vol = tp_vol.groupby(df["Date"]).cumsum()
    cum_vol = vol.groupby(df["Date"]).cumsum().replace(0, 1.0)
    df["VWAP"] = cum_tp_vol / cum_vol
    df["Log_Ret"] = np.log(df["Close"] / df["Close"].shift(1))
    df["EWMA_Vol"] = df["Log_Ret"].ewm(span=20, adjust=False).std() * 100.0
    return df


def fallback_payload(timeframe: str, session: dict, reason: str):
    return {
        "asset": "XAU/USD",
        "timeframe": timeframe,
        "signal": "WAIT",
        "confidence": 0,
        "session": session,
        "levels": {"entry": 0.0, "stop_loss": None, "take_profit": None},
        "checks": [
            {"id": "session", "label": "Session Window", "passed": session["is_killzone"], "detail": session["name"]},
            {"id": "gold", "label": "Gold (C vs O)", "passed": False, "detail": reason},
            {"id": "dxy", "label": "DXY Mirror", "passed": False, "detail": "Awaiting live feed"},
            {"id": "yields", "label": "US10Y Yield", "passed": False, "detail": "Awaiting live feed"},
            {"id": "asian", "label": "Asian Range", "passed": False, "detail": "00:00–07:00 GMT"},
            {"id": "smt", "label": "Silver SMT", "passed": False, "detail": "XAG correlation"},
            {"id": "vwap", "label": "Session VWAP", "passed": False, "detail": "Equilibrium check"},
            {"id": "ewma", "label": "EWMA Volatility", "passed": False, "detail": "Filter active"},
        ],
    }


@app.get("/api/signal")
def generate_gold_signal(timeframe: str = "15m"):
    session = get_ghana_session()
    try:
        gold = fetch_clean_df("GC=F", interval=timeframe, period="5d")
        dxy = fetch_clean_df("DX-Y.NYB", interval=timeframe, period="5d")
        us10y = fetch_clean_df("^TNX", interval=timeframe, period="5d")
        silver = fetch_clean_df("SI=F", interval=timeframe, period="5d")

        if gold.empty or len(gold) < 5 or dxy.empty:
            return fallback_payload(timeframe, session, "Weekend / Feed paused")

        gold = compute_indicators(gold)
        last_gold = gold.iloc[-1]
        last_dxy = dxy.iloc[-1]

        gold_bull = float(last_gold["Close"]) > float(last_gold["Open"])
        gold_bear = float(last_gold["Close"]) < float(last_gold["Open"])
        dxy_bull = float(last_dxy["Close"]) > float(last_dxy["Open"])
        dxy_bear = float(last_dxy["Close"]) < float(last_dxy["Open"])

        mirror_buy = gold_bull and dxy_bear
        mirror_sell = gold_bear and dxy_bull

        yield_ok = True
        yield_detail = "Neutral"
        if not us10y.empty:
            last_y = us10y.iloc[-1]
            y_down = float(last_y["Close"]) < float(last_y["Open"])
            if mirror_buy:
                yield_ok = y_down
                yield_detail = "Yields falling (Bullish Gold)" if y_down else "Yields rising (Conflict)"
            elif mirror_sell:
                yield_ok = not y_down
                yield_detail = "Yields rising (Bearish Gold)" if not y_down else "Yields falling (Conflict)"

        today_date = gold.index[-1].date()
        today_bars = gold[gold.index.date == today_date]
        asian_bars = today_bars[(today_bars.index.hour >= 0) & (today_bars.index.hour < 7)]
        if not asian_bars.empty:
            asian_high = float(asian_bars["High"].max())
            asian_low = float(asian_bars["Low"].min())
        else:
            asian_high = float(gold["High"].tail(28).max())
            asian_low = float(gold["Low"].tail(28).min())

        entry_price = round(float(last_gold["Close"]), 2)
        vwap_val = round(float(last_gold["VWAP"]), 2)
        ewma_val = round(float(last_gold["EWMA_Vol"]) if pd.notna(last_gold["EWMA_Vol"]) else 0.15, 3)

        sweep_ok = (entry_price <= asian_low * 1.001) or (entry_price >= asian_high * 0.999)
        vwap_ok = (mirror_buy and entry_price >= vwap_val) or (mirror_sell and entry_price <= vwap_val)
        vol_ok = 0.03 <= ewma_val <= 0.85

        smt_ok = True
        smt_detail = "Aligned with Gold"
        if not silver.empty:
            last_ag = silver.iloc[-1]
            ag_bull = float(last_ag["Close"]) > float(last_ag["Open"])
            smt_ok = (gold_bull == ag_bull)
            smt_detail = "Silver confirms trend" if smt_ok else "SMT Divergence spotted"

        checks = [
            {"id": "session", "label": "Session Window", "passed": session["is_killzone"], "detail": session["name"]},
            {"id": "gold", "label": "Gold (C vs O)", "passed": gold_bull or gold_bear, "detail": f"Close {entry_price} vs Open {round(float(last_gold['Open']), 2)}"},
            {"id": "dxy", "label": "DXY Mirror", "passed": mirror_buy or mirror_sell, "detail": "Inverse Sync OK" if (mirror_buy or mirror_sell) else "DXY & Gold Same Side (Wait)"},
            {"id": "yields", "label": "US10Y Yield", "passed": yield_ok, "detail": yield_detail},
            {"id": "asian", "label": "Asian Range", "passed": sweep_ok, "detail": f"H:{round(asian_high, 1)} L:{round(asian_low, 1)}"},
            {"id": "smt", "label": "Silver SMT", "passed": smt_ok, "detail": smt_detail},
            {"id": "vwap", "label": "Session VWAP", "passed": vwap_ok, "detail": f"VWAP: {vwap_val}"},
            {"id": "ewma", "label": "EWMA Volatility", "passed": vol_ok, "detail": f"Vol: {ewma_val}%"},
        ]

        passed_count = sum(1 for c in checks if c["passed"])
        confidence = int((passed_count / len(checks)) * 100)

        signal = "WAIT"
        sl = None
        tp = None
        if session["is_open"] and session["is_killzone"] and (mirror_buy or mirror_sell) and yield_ok and vol_ok:
            if mirror_buy:
                signal = "BUY"
                sl = round(min(float(last_gold["Low"]), asian_low) - 1.5, 2)
                risk = max(entry_price - sl, 3.0)
                tp = round(entry_price + (risk * 2.0), 2)
            elif mirror_sell:
                signal = "SELL"
                sl = round(max(float(last_gold["High"]), asian_high) + 1.5, 2)
                risk = max(sl - entry_price, 3.0)
                tp = round(entry_price - (risk * 2.0), 2)

        return {
            "asset": "XAU/USD",
            "timeframe": timeframe,
            "signal": signal,
            "confidence": confidence,
            "session": session,
            "levels": {"entry": entry_price, "stop_loss": sl, "take_profit": tp},
            "checks": checks,
        }
    except Exception as exc:
        return fallback_payload(timeframe, session, f"Safe fallback ({type(exc).__name__})")


async def killzone_alert_worker():
    global LAST_ALERT_KEY
    while True:
        try:
            gmt = pytz.timezone("GMT")
            now = datetime.now(gmt)
            if now.minute in (0, 15, 30, 45) and now.second < 15:
                result = generate_gold_signal("15m")
                sig = result.get("signal")
                if sig in ("BUY", "SELL"):
                    alert_key = f"{now.strftime('%Y-%m-%d %H:%M')}_{sig}"
                    if alert_key != LAST_ALERT_KEY:
                        LAST_ALERT_KEY = alert_key
                        lvl = result["levels"]
                        emoji = "🟢" if sig == "BUY" else "🔴"
                        msg = (
                            f"{emoji} <b>XAU/USD {sig} SIGNAL ({result['confidence']}% Sync)</b>\n"
                            f"🕒 <b>{result['session']['name']}</b> ({result['session']['time_gmt']})\n\n"
                            f"🎯 <b>Entry:</b> {lvl['entry']}\n"
                            f"🛑 <b>Stop Loss:</b> {lvl['stop_loss']}\n"
                            f"✅ <b>Take Profit:</b> {lvl['take_profit']}\n\n"
                            f"<i>Open Gold Scanner in Telegram to calculate your Exness lot size!</i>"
                        )
                        send_telegram_message(msg)
                        await asyncio.sleep(20)
        except Exception:
            pass
        await asyncio.sleep(10)


@app.on_event("startup")
async def start_background_tasks():
    asyncio.create_task(killzone_alert_worker())
