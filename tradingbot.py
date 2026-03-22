"""
📈 Telegram Trading Signal Bot — Auto Scan Version
====================================================
Crypto  : CoinGecko Free API (no API key needed)
Stocks  : yfinance (NSE/BSE)
Signals : RSI, MACD, Moving Averages, Candlestick Patterns
Auto    : Har 5 minute mein scan — BUY/SELL alert bhejta hai
"""

import logging
import asyncio
import requests
import pandas as pd
import numpy as np
from datetime import datetime
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes,
)

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
BOT_TOKEN     = "8720728380:AAGJNIm7k_oLQdtZKbDD-35rmMrbJDkWaIw"
SCAN_INTERVAL = 5 * 60          # 5 minutes (seconds mein)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
#  GLOBAL STATE
# ─────────────────────────────────────────────
# chat_id → {"active": bool, "alert_only": bool, "last_signals": {symbol: signal}}
subscribed_chats: dict[int, dict] = {}

# ─────────────────────────────────────────────
#  SYMBOLS
# ─────────────────────────────────────────────
CRYPTO_SYMBOLS = {
    "BTC/USDT": "bitcoin",
    "ETH/USDT": "ethereum",
    "BNB/USDT": "binancecoin",
    "SOL/USDT": "solana",
    "XRP/USDT": "ripple",
}

INDIAN_STOCKS = {
    "RELIANCE":  "RELIANCE.NS",
    "TCS":       "TCS.NS",
    "INFOSYS":   "INFY.NS",
    "HDFC BANK": "HDFCBANK.NS",
    "NIFTY 50":  "^NSEI",
    "SENSEX":    "^BSESN",
}

HEADERS = {"User-Agent": "Mozilla/5.0 (TradingSignalBot/3.0)"}


# ─────────────────────────────────────────────
#  DATA FETCHING
# ─────────────────────────────────────────────

def fetch_crypto_ohlc(coingecko_id: str) -> pd.DataFrame | None:
    try:
        url = (
            f"https://api.coingecko.com/api/v3/coins/{coingecko_id}"
            "/ohlc?vs_currency=usd&days=90"
        )
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        raw = resp.json()
        if not raw or len(raw) < 20:
            return None
        df = pd.DataFrame(raw, columns=["ts", "Open", "High", "Low", "Close"])
        df["ts"] = pd.to_datetime(df["ts"], unit="ms")
        df.set_index("ts", inplace=True)
        df = df.astype(float)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return df
    except Exception as e:
        logger.error(f"CoinGecko OHLC [{coingecko_id}]: {e}")
        return None


def fetch_crypto_price(coingecko_id: str) -> tuple[float | None, float]:
    try:
        url = (
            "https://api.coingecko.com/api/v3/simple/price"
            f"?ids={coingecko_id}&vs_currencies=usd&include_24hr_change=true"
        )
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        data   = resp.json()
        price  = float(data[coingecko_id]["usd"])
        change = round(float(data[coingecko_id].get("usd_24h_change", 0)), 2)
        return price, change
    except Exception as e:
        logger.error(f"Price fetch [{coingecko_id}]: {e}")
        return None, 0.0


def fetch_stock_data(ticker: str) -> pd.DataFrame | None:
    try:
        import yfinance as yf
        df = yf.download(ticker, period="6mo", interval="1d",
                         progress=False, auto_adjust=True)
        if df.empty or len(df) < 30:
            return None
        return df
    except Exception as e:
        logger.error(f"yfinance [{ticker}]: {e}")
        return None


# ─────────────────────────────────────────────
#  TECHNICAL INDICATORS
# ─────────────────────────────────────────────

def calc_rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / (loss + 1e-9)
    rsi   = 100 - (100 / (1 + rs))
    val   = rsi.iloc[-1]
    return round(float(val), 2) if not np.isnan(val) else 50.0


def calc_macd(close: pd.Series) -> tuple[float, float, float]:
    ema12  = close.ewm(span=12, adjust=False).mean()
    ema26  = close.ewm(span=26, adjust=False).mean()
    macd   = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist   = macd - signal
    return (
        round(float(macd.iloc[-1]),   4),
        round(float(signal.iloc[-1]), 4),
        round(float(hist.iloc[-1]),   4),
    )


def calc_mas(close: pd.Series, price: float) -> dict:
    result = {}
    for n in [20, 50, 200]:
        if len(close) >= n:
            result[f"MA{n}"] = round(float(close.rolling(n).mean().iloc[-1]), 4)
        else:
            result[f"MA{n}"] = None
    return result


def detect_pattern(df: pd.DataFrame) -> str:
    df = df.tail(5)
    o  = df["Open"].values.astype(float)
    h  = df["High"].values.astype(float)
    l  = df["Low"].values.astype(float)
    c  = df["Close"].values.astype(float)
    body         = abs(c[-1] - o[-1])
    wick         = h[-1] - l[-1] + 1e-9
    lower_shadow = min(o[-1], c[-1]) - l[-1]
    upper_shadow = h[-1] - max(o[-1], c[-1])
    if body / wick < 0.1:                                             return "🕯️ Doji"
    if lower_shadow > 2*body and upper_shadow < body and c[-1]>o[-1]: return "🔨 Hammer (Bullish)"
    if upper_shadow > 2*body and lower_shadow < body and c[-1]<o[-1]: return "⭐ Shooting Star (Bearish)"
    if len(c)>=2:
        if c[-2]<o[-2] and c[-1]>o[-1] and c[-1]>o[-2] and o[-1]<c[-2]: return "🟢 Bullish Engulfing"
        if c[-2]>o[-2] and c[-1]<o[-1] and c[-1]<o[-2] and o[-1]>c[-2]: return "🔴 Bearish Engulfing"
    if len(c)>=3:
        if c[-3]<o[-3] and abs(c[-2]-o[-2])<body*0.3 and c[-1]>o[-1]: return "🌅 Morning Star (Bullish)"
        if c[-3]>o[-3] and abs(c[-2]-o[-2])<body*0.3 and c[-1]<o[-1]: return "🌇 Evening Star (Bearish)"
    return "➖ No Pattern"


def final_signal(rsi, macd_v, macd_s, price, mas) -> tuple[str, str]:
    score = 0
    if rsi < 30:   score += 2
    elif rsi > 70: score -= 2
    score += 1 if macd_v > macd_s else -1
    for k in ["MA20", "MA50", "MA200"]:
        if mas.get(k) and price > mas[k]: score += 1
    if score >= 3:  return "🟢 BUY",  "Strong bullish momentum"
    if score <= -2: return "🔴 SELL", "Strong bearish pressure"
    return "🟡 HOLD", "Mixed signals"


# ─────────────────────────────────────────────
#  MESSAGE BUILDER
# ─────────────────────────────────────────────

def build_message(name: str, price: float, change: float,
                  df: pd.DataFrame, is_alert: bool = False) -> str:
    close = df["Close"].squeeze()
    rsi   = calc_rsi(close)
    mv, ms, mh = calc_macd(close)
    mas   = calc_mas(close, price)
    pat   = detect_pattern(df)
    sig, reason = final_signal(rsi, mv, ms, price, mas)

    arrow = "📈" if change >= 0 else "📉"
    sign  = "+" if change >= 0 else ""

    def ma_line(k):
        v = mas.get(k)
        if v is None: return f"  {k:<6}: `N/A`\n"
        return f"  {k:<6}: `{v}` {'✅' if price > v else '❌'}\n"

    header = "🚨 *AUTO ALERT*\n" if is_alert else ""

    return (
        f"{header}"
        "━━━━━━━━━━━━━━━━━━━━━\n"
        f"📊 *{name}*\n"
        "━━━━━━━━━━━━━━━━━━━━━\n"
        f"💰 Price  : `{price:,.4f}` {arrow} `{sign}{change}%`\n\n"
        f"🎯 *Signal: {sig}*\n"
        f"📝 _{reason}_\n\n"
        "📐 *Indicators*\n"
        f"  RSI    : `{rsi}` "
        f"{'🔥 Oversold' if rsi<30 else ('⚠️ Overbought' if rsi>70 else '✅ Neutral')}\n"
        f"  MACD   : `{mv}` | Sig `{ms}`\n"
        f"  Hist   : `{mh}` {'↑' if mh>0 else '↓'}\n"
        + ma_line("MA20") + ma_line("MA50") + ma_line("MA200") +
        f"\n🕯️ *Pattern*: {pat}\n"
        f"🕐 {datetime.now().strftime('%d %b %Y  %H:%M')} IST\n"
        "━━━━━━━━━━━━━━━━━━━━━"
    )


def get_crypto_signal(name: str, cg_id: str, is_alert=False):
    df = fetch_crypto_ohlc(cg_id)
    if df is None:
        return None, None
    price, change = fetch_crypto_price(cg_id)
    if price is None:
        price  = float(df["Close"].iloc[-1])
        prev   = float(df["Close"].iloc[-2])
        change = round((price - prev) / prev * 100, 2)
    sig, _ = final_signal(
        calc_rsi(df["Close"].squeeze()),
        *calc_macd(df["Close"].squeeze())[:2],
        price,
        calc_mas(df["Close"].squeeze(), price),
    )
    return build_message(name, price, change, df, is_alert), sig


def get_stock_signal(name: str, ticker: str, is_alert=False):
    df = fetch_stock_data(ticker)
    if df is None:
        return None, None
    close  = df["Close"].squeeze()
    price  = round(float(close.iloc[-1]), 2)
    change = round(float((close.iloc[-1] - close.iloc[-2]) / close.iloc[-2] * 100), 2)
    sig, _ = final_signal(
        calc_rsi(close),
        *calc_macd(close)[:2],
        price,
        calc_mas(close, price),
    )
    return build_message(name, price, change, df, is_alert), sig


# ─────────────────────────────────────────────
#  AUTO SCAN JOB
# ─────────────────────────────────────────────

async def auto_scan_job(context) -> None:
    """
    Runs every SCAN_INTERVAL seconds.
    - Alert-only mode  → sirf BUY/SELL signal pe message bhejo
    - Full scan mode   → har symbol ka signal bhejo
    """
    if not subscribed_chats:
        return

    now = datetime.now().strftime("%H:%M")
    logger.info(f"[{now}] Auto scan running for {len(subscribed_chats)} chat(s)...")

    for chat_id, state in list(subscribed_chats.items()):
        if not state.get("active"):
            continue

        alert_only  = state.get("alert_only", False)
        last_sigs   = state.setdefault("last_signals", {})
        sent_header = False

        async def send(msg):
            try:
                await context.bot.send_message(chat_id, msg, parse_mode="Markdown")
            except Exception as e:
                logger.error(f"Send error [{chat_id}]: {e}")

        # ── Crypto ──────────────────────────────
        for name, gid in CRYPTO_SYMBOLS.items():
            msg, sig = get_crypto_signal(name, gid, is_alert=alert_only)
            if msg is None or sig is None:
                await asyncio.sleep(1)
                continue

            prev_sig = last_sigs.get(name)
            last_sigs[name] = sig
            signal_changed = (prev_sig is not None) and (prev_sig != sig)

            if alert_only:
                # Only send if signal changed TO BUY or SELL
                if signal_changed and sig in ("🟢 BUY", "🔴 SELL"):
                    await send(msg)
            else:
                if not sent_header:
                    await send(
                        f"🔄 *Auto Scan — {now} IST*\n"
                        f"Har {SCAN_INTERVAL//60} minute mein update hota hai.\n"
                        "━━━━━━━━━━━━━━━━━━━━━"
                    )
                    sent_header = True
                await send(msg)

            await asyncio.sleep(1.5)   # CoinGecko rate limit

        # ── Stocks ──────────────────────────────
        for name, ticker in INDIAN_STOCKS.items():
            msg, sig = get_stock_signal(name, ticker, is_alert=alert_only)
            if msg is None or sig is None:
                await asyncio.sleep(0.3)
                continue

            prev_sig = last_sigs.get(name)
            last_sigs[name] = sig
            signal_changed = (prev_sig is not None) and (prev_sig != sig)

            if alert_only:
                if signal_changed and sig in ("🟢 BUY", "🔴 SELL"):
                    await send(msg)
            else:
                await send(msg)

            await asyncio.sleep(0.5)


# ─────────────────────────────────────────────
#  KEYBOARDS
# ─────────────────────────────────────────────

def main_keyboard(chat_id: int) -> InlineKeyboardMarkup:
    state   = subscribed_chats.get(chat_id, {})
    active  = state.get("active", False)
    a_only  = state.get("alert_only", False)

    scan_label = (
        "⏹ Auto Scan BAND Karo" if active
        else "▶️ Auto Scan SHURU Karo (har 5 min)"
    )
    alert_label = (
        f"🔔 Alert Mode: {'SIRF BUY/SELL ✅' if a_only else 'Sabhi Signals 📊'}"
    )
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(scan_label,       callback_data="toggle_scan")],
        [InlineKeyboardButton(alert_label,       callback_data="toggle_alert")],
        [InlineKeyboardButton("🪙 Crypto",       callback_data="menu_crypto"),
         InlineKeyboardButton("📈 Stocks",       callback_data="menu_stocks")],
        [InlineKeyboardButton("🔄 Abhi Scan Karo", callback_data="scan_now")],
        [InlineKeyboardButton("ℹ️ Help",          callback_data="menu_help")],
    ])


# ─────────────────────────────────────────────
#  TELEGRAM HANDLERS
# ─────────────────────────────────────────────

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    if chat_id not in subscribed_chats:
        subscribed_chats[chat_id] = {
            "active":       False,
            "alert_only":   False,
            "last_signals": {},
        }
    await update.message.reply_text(
        "🤖 *Trading Signal Bot v3 — Auto Scan*\n\n"
        "Namaste! Yeh bot har *5 minute* mein automatically scan karta hai.\n\n"
        "📊 *Features:*\n"
        "• RSI • MACD • MA20/50/200 • Candlestick Patterns\n"
        "• BUY / SELL / HOLD Signal\n"
        "• ▶️ Auto Scan — har 5 minute mein signal\n"
        "• 🔔 Alert Mode — sirf BUY/SELL signal change pe notify\n\n"
        "👇 Neeche se choose karein:",
        parse_mode="Markdown",
        reply_markup=main_keyboard(chat_id),
    )


async def button_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q       = update.callback_query
    await q.answer()
    data    = q.data
    chat_id = q.message.chat_id

    # ── Toggle auto scan ────────────────────
    if data == "toggle_scan":
        state  = subscribed_chats.setdefault(chat_id, {"active": False, "alert_only": False, "last_signals": {}})
        state["active"] = not state["active"]
        active = state["active"]
        status = "✅ *Auto Scan SHURU ho gaya!*\nHar 5 minute mein signals aayenge." \
                 if active else \
                 "⏹ *Auto Scan band ho gaya.*\nManually dekhne ke liye buttons use karein."
        await q.edit_message_text(
            status + "\n\n👇 Options:",
            parse_mode="Markdown",
            reply_markup=main_keyboard(chat_id),
        )

    # ── Toggle alert-only mode ───────────────
    elif data == "toggle_alert":
        state = subscribed_chats.setdefault(chat_id, {"active": False, "alert_only": False, "last_signals": {}})
        state["alert_only"] = not state["alert_only"]
        a = state["alert_only"]
        await q.edit_message_text(
            f"🔔 Alert Mode: *{'SIRF BUY/SELL signal change hone par notify karega' if a else 'Har scan mein sabhi symbols ka signal'}*\n\n👇 Options:",
            parse_mode="Markdown",
            reply_markup=main_keyboard(chat_id),
        )

    # ── Manual scan now ──────────────────────
    elif data == "scan_now":
        await q.edit_message_text("⏳ Scan ho raha hai... please wait...")
        now = datetime.now().strftime("%H:%M")
        await context.bot.send_message(
            chat_id,
            f"🔄 *Manual Scan — {now} IST*\n━━━━━━━━━━━━━━━━━━━━━",
            parse_mode="Markdown",
        )
        for name, gid in CRYPTO_SYMBOLS.items():
            msg, _ = get_crypto_signal(name, gid)
            if msg:
                await context.bot.send_message(chat_id, msg, parse_mode="Markdown")
            await asyncio.sleep(1.5)
        for name, ticker in INDIAN_STOCKS.items():
            msg, _ = get_stock_signal(name, ticker)
            if msg:
                await context.bot.send_message(chat_id, msg, parse_mode="Markdown")
            await asyncio.sleep(0.5)
        await context.bot.send_message(
            chat_id, "✅ *Scan complete!*",
            parse_mode="Markdown",
            reply_markup=main_keyboard(chat_id),
        )

    # ── Crypto menu ──────────────────────────
    elif data == "menu_crypto":
        kb = [[InlineKeyboardButton(n, callback_data=f"crypto_{n}")] for n in CRYPTO_SYMBOLS]
        kb.append([InlineKeyboardButton("⬅️ Back", callback_data="back_main")])
        await q.edit_message_text("🪙 *Crypto — Symbol chuniye:*", parse_mode="Markdown",
                                  reply_markup=InlineKeyboardMarkup(kb))

    # ── Stocks menu ──────────────────────────
    elif data == "menu_stocks":
        kb = [[InlineKeyboardButton(n, callback_data=f"stock_{n}")] for n in INDIAN_STOCKS]
        kb.append([InlineKeyboardButton("⬅️ Back", callback_data="back_main")])
        await q.edit_message_text("📈 *Indian Stocks — Symbol chuniye:*", parse_mode="Markdown",
                                  reply_markup=InlineKeyboardMarkup(kb))

    # ── Individual Crypto ────────────────────
    elif data.startswith("crypto_"):
        name = data[7:]
        await q.edit_message_text(f"⏳ *{name}* ka signal aa raha hai...")
        msg, _ = get_crypto_signal(name, CRYPTO_SYMBOLS[name])
        if not msg:
            msg = f"⚠️ *{name}* — Data nahi aaya. Thodi der baad try karein."
        kb = [
            [InlineKeyboardButton("🔄 Refresh",     callback_data=data)],
            [InlineKeyboardButton("⬅️ Crypto List", callback_data="menu_crypto")],
            [InlineKeyboardButton("🏠 Main Menu",    callback_data="back_main")],
        ]
        await context.bot.send_message(chat_id, msg, parse_mode="Markdown",
                                       reply_markup=InlineKeyboardMarkup(kb))

    # ── Individual Stock ─────────────────────
    elif data.startswith("stock_"):
        name = data[6:]
        await q.edit_message_text(f"⏳ *{name}* ka signal aa raha hai...")
        msg, _ = get_stock_signal(name, INDIAN_STOCKS[name])
        if not msg:
            msg = f"⚠️ *{name}* — Data nahi aaya.\nFix: `pip install yfinance`"
        kb = [
            [InlineKeyboardButton("🔄 Refresh",      callback_data=data)],
            [InlineKeyboardButton("⬅️ Stocks List",  callback_data="menu_stocks")],
            [InlineKeyboardButton("🏠 Main Menu",     callback_data="back_main")],
        ]
        await context.bot.send_message(chat_id, msg, parse_mode="Markdown",
                                       reply_markup=InlineKeyboardMarkup(kb))

    # ── Help ─────────────────────────────────
    elif data == "menu_help":
        await q.edit_message_text(
            "📚 *Signals Kaise Padhein*\n\n"
            "🟢 *BUY*  — Majority indicators bullish\n"
            "🔴 *SELL* — Majority indicators bearish\n"
            "🟡 *HOLD* — Mixed — wait karein\n\n"
            "*RSI*\n  < 30 = Oversold 🔥  |  > 70 = Overbought ⚠️\n\n"
            "*MACD*\n  MACD > Signal = Bullish ✅\n"
            "  MACD < Signal = Bearish ❌\n\n"
            "*Moving Averages*\n  Price > MA = Uptrend ✅\n"
            "  Price < MA = Downtrend ❌\n\n"
            "*Auto Scan*\n"
            "  ▶️ = Har 5 min sabhi signals\n"
            "  🔔 Alert Mode = Sirf BUY/SELL change pe notify\n\n"
            "⚠️ _Sirf educational purpose. Apna research karein._",
            parse_mode="Markdown",
            reply_markup=InlineKeyboardMarkup(
                [[InlineKeyboardButton("⬅️ Back", callback_data="back_main")]]))

    # ── Back ─────────────────────────────────
    elif data == "back_main":
        await q.edit_message_text(
            "🤖 *Trading Signal Bot*\n\n👇 Kya karna chahte hain?",
            parse_mode="Markdown",
            reply_markup=main_keyboard(chat_id),
        )


async def signal_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text(
            "Usage: `/signal BTC` ya `/signal RELIANCE`", parse_mode="Markdown")
        return
    sym = context.args[0].upper()
    for name, gid in CRYPTO_SYMBOLS.items():
        if sym in name:
            await update.message.reply_text("⏳ Fetching...")
            msg, _ = get_crypto_signal(name, gid)
            await update.message.reply_text(msg or "⚠️ Data unavailable", parse_mode="Markdown")
            return
    for name, ticker in INDIAN_STOCKS.items():
        if sym in name:
            await update.message.reply_text("⏳ Fetching...")
            msg, _ = get_stock_signal(name, ticker)
            await update.message.reply_text(msg or "⚠️ Data unavailable", parse_mode="Markdown")
            return
    await update.message.reply_text(
        f"❌ `{sym}` nahi mila.\nAvailable: "
        + ", ".join(list(CRYPTO_SYMBOLS.keys()) + list(INDIAN_STOCKS.keys())),
        parse_mode="Markdown")


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    state   = subscribed_chats.get(chat_id, {})
    active  = state.get("active", False)
    a_only  = state.get("alert_only", False)
    await update.message.reply_text(
        f"📊 *Bot Status*\n\n"
        f"Auto Scan : {'✅ Active' if active else '⏹ Inactive'}\n"
        f"Alert Mode: {'🔔 Sirf BUY/SELL' if a_only else '📊 Sabhi Signals'}\n"
        f"Interval  : Har 5 minute\n"
        f"Markets   : Crypto + Indian Stocks",
        parse_mode="Markdown",
        reply_markup=main_keyboard(chat_id),
    )


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

def main():
    app = Application.builder().token(BOT_TOKEN).build()

    # Command handlers
    app.add_handler(CommandHandler("start",  start))
    app.add_handler(CommandHandler("signal", signal_command))
    app.add_handler(CommandHandler("status", status_command))
    app.add_handler(CallbackQueryHandler(button_handler))

    # ── Auto scan job — har 5 minute ──────────
    app.job_queue.run_repeating(
        auto_scan_job,
        interval=SCAN_INTERVAL,
        first=SCAN_INTERVAL,       # pehla scan 5 min baad
    )

    print("🤖 Trading Signal Bot v3 chal raha hai...")
    print(f"⏱️  Auto scan: har {SCAN_INTERVAL//60} minute mein")
    print("👉 Telegram par /start bhejein")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()