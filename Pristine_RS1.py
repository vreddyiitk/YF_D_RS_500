"""
chart_generator.py
==================
Reads scrip symbols from 'Scrips_500.xlsx', downloads ~250 bars of daily
OHLC data from NSE via yfinance, and saves a TradingView-style (Dark theme)
PNG chart for each stock containing:
  - Candlestick price chart
  - 9-day EMA overlay
  - 20-bar recent low annotation
  - RS Line panel (stock*100/Nifty500) with 10 & 50 SMA cloud
  - Bullish (green) / Bearish (red) filled circles at SMA crossovers
    shown BOTH at bottom of price panel AND bottom of RS panel

Requirements:
    pip install yfinance pandas openpyxl matplotlib

Usage:
    Place Scrips_500.xlsx in the same directory and run:
        python chart_generator.py
"""

import os
import warnings
import traceback
from datetime import datetime, timedelta

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import yfinance as yf

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
EXCEL_FILE   = "Scrips_500.xlsx"
SYMBOL_COL   = None
EXCHANGE_SFX = ".NS"
OUTPUT_DIR   = "YF_D_500_RS"
PERIOD_DAYS  = 420

EMA_PERIOD      = 9
RECENT_LOW_BARS = 20

# ── RS Line Parameters ───────────────────────
RS_BENCHMARK  = "^CRSLDX"
RS_SMA_FAST   = 10
RS_SMA_SLOW   = 50

# ── Candle width tuning ──────────────────────
CANDLE_BODY_WIDTH = 0.75
CANDLE_WICK_WIDTH = 0.12

# ── Dark TradingView palette ─────────────────
STYLE = {
    "bg":          "#131722",
    "panel_bg":    "#1E222D",
    "grid":        "#2A2E39",
    "up_candle":   "#26A69A",
    "down_candle": "#EF5350",
    "wick_up":     "#26A69A",
    "wick_down":   "#EF5350",
    "ema_color":   "#FF9800",
    "text":        "#D1D4DC",
    "subtext":     "#787B86",
    "border":      "#2A2E39",
    "recent_low":  "#FFD700",
    "rs_line":     "#2962FF",
    "rs_sma_fast": "#26A69A",
    "rs_sma_slow": "#EF5350",
    "cloud_bull":  "#26A69A",
    "cloud_bear":  "#EF5350",
    "sig_bull":    "#00E676",   # bright green circle
    "sig_bear":    "#FF1744",   # bright red circle
}


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def read_symbols(path, col):
    df = pd.read_excel(path, sheet_name=0)
    if col and col in df.columns:
        return df[col].dropna().astype(str).str.strip().tolist()
    for c in df.columns:
        sample = df[c].dropna().astype(str).str.strip()
        mask   = sample.str.match(r'^[A-Z0-9&\-]{2,20}$')
        if mask.sum() > len(sample) * 0.5:
            print(f"  Auto-detected symbol column: '{c}'")
            return sample[mask].tolist()
    return df.iloc[:, 0].dropna().astype(str).str.strip().tolist()


def ema_calc(series, period):
    return series.ewm(span=period, adjust=False).mean()


def sma_calc(series, period):
    return series.rolling(window=period, min_periods=1).mean()


def compute_rs(stock_df: pd.DataFrame, bench_df: pd.DataFrame) -> pd.DataFrame:
    """
    RS Line = (stock Close * 100) / benchmark Close.
    Benchmark is forward-filled to cover stock holidays → no gaps.
    """
    bench_aligned = (
        bench_df["Close"]
        .reindex(stock_df.index.union(bench_df.index))
        .ffill()
        .reindex(stock_df.index)
    )

    rs     = stock_df["Close"] * 100 / bench_aligned
    sma_f  = sma_calc(rs, RS_SMA_FAST)
    sma_s  = sma_calc(rs, RS_SMA_SLOW)

    fast_above = sma_f > sma_s
    cross_bull = fast_above & ~fast_above.shift(1).fillna(False)
    cross_bear = ~fast_above & fast_above.shift(1).fillna(False)
    cross_bull.iloc[0] = False
    cross_bear.iloc[0] = False

    return pd.DataFrame({
        "rs":         rs,
        "sma_fast":   sma_f,
        "sma_slow":   sma_s,
        "fast_above": fast_above,
        "cross_bull": cross_bull,
        "cross_bear": cross_bear,
    }, index=stock_df.index)


# ─────────────────────────────────────────────
# CHART
# ─────────────────────────────────────────────

def plot_chart(symbol, df, bench_df, output_path):
    s  = STYLE
    n  = len(df)
    xs = np.arange(n)

    ema9  = ema_calc(df["Close"], EMA_PERIOD)
    rs_df = compute_rs(df, bench_df)

    # ── Recent-low ───────────────────────────
    lookback           = min(RECENT_LOW_BARS, n)
    recent_window      = df["Low"].iloc[-lookback:]
    recent_low_price   = recent_window.min()
    recent_low_bar_idx = n - lookback + int(recent_window.values.argmin())
    current_close      = df["Close"].iloc[-1]
    pct_below          = (current_close - recent_low_price) / current_close * 100

    # ── Figure layout ────────────────────────
    fig = plt.figure(figsize=(24, 11), facecolor=s["bg"])
    gs  = gridspec.GridSpec(2, 1, height_ratios=[6, 3],
                            hspace=0.05, top=0.93, bottom=0.08,
                            left=0.05, right=0.96)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    for ax in (ax1, ax2):
        ax.set_facecolor(s["panel_bg"])
        ax.tick_params(colors=s["subtext"], labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(s["border"])
        ax.grid(True, color=s["grid"], linewidth=0.4, alpha=0.6)

    # ════════════════════════════════════════
    #  PRICE PANEL — Candlesticks
    # ════════════════════════════════════════
    for i, (_, row) in enumerate(df.iterrows()):
        o, h, l, c = row["Open"], row["High"], row["Low"], row["Close"]
        is_bull  = c >= o
        body_col = s["up_candle"]  if is_bull else s["down_candle"]
        wick_col = s["wick_up"]    if is_bull else s["wick_down"]
        ax1.bar(i, h - l,      bottom=l,        width=CANDLE_WICK_WIDTH,
                color=wick_col, zorder=2)
        ax1.bar(i, abs(c - o), bottom=min(o, c), width=CANDLE_BODY_WIDTH,
                color=body_col, zorder=3)

    # EMA 9
    ax1.plot(xs, ema9.values, color=s["ema_color"], linewidth=1.6,
             label=f"EMA {EMA_PERIOD}", zorder=4)

    # Recent-low dashed line
    ax1.hlines(recent_low_price, n - lookback, n - 0.5,
               colors=s["recent_low"], linewidths=1.2, linestyles="--", zorder=5)
    ax1.plot(recent_low_bar_idx, recent_low_price,
             marker="D", markersize=5,
             color=s["recent_low"], markeredgecolor=s["bg"],
             markeredgewidth=0.8, zorder=6)
    ax1.annotate(
        f"  {pct_below:.2f}%",
        xy=(n - 1, recent_low_price),
        xytext=(n - 1 + 0.8, recent_low_price),
        color=s["recent_low"], fontsize=7.5, fontweight="bold",
        va="center", ha="left", zorder=7, annotation_clip=False,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=s["panel_bg"],
                  edgecolor=s["recent_low"], alpha=0.85, linewidth=0.8),
    )

    # ── Axes limits (computed before placing circles) ────────
    price_low  = df["Low"].min()
    price_high = df["High"].max()
    price_span = price_high - price_low if price_high != price_low else 1.0
    pad        = price_span * 0.04

    # Reserve extra space at bottom of price panel for circles
    # No extra bottom band needed — circles float just below each bar's low
    ax1.set_xlim(-1, n + 1)
    ax1.set_ylim(price_low - pad * 2.5,  # small extra room so circles aren't clipped
                 price_high + pad)

    # ── Signal circles on PRICE panel — just below each bar's low ───
    circle_offset = price_span * 0.018  # gap between bar low and circle centre

    for i in range(n):
        if rs_df["cross_bull"].iloc[i]:
            bar_low = df["Low"].iloc[i]
            ax1.plot(xs[i], bar_low - circle_offset,
                     marker="D", markersize=9,
                     color=s["sig_bull"],
                     markeredgecolor=s["bg"],
                     markeredgewidth=0.8,
                     zorder=10, linestyle="None")
        elif rs_df["cross_bear"].iloc[i]:
            bar_low = df["Low"].iloc[i]
            ax1.plot(xs[i], bar_low - circle_offset,
                     marker="D", markersize=9,
                     color=s["sig_bear"],
                     markeredgecolor=s["bg"],
                     markeredgewidth=0.8,
                     zorder=10, linestyle="None")

    ax1.set_ylabel("Price (₹)", color=s["text"], fontsize=9)
    ax1.yaxis.set_label_position("right")
    ax1.yaxis.tick_right()

    # Price labels on right y-axis
    last_close = df["Close"].iloc[-1]
    last_ema   = ema9.iloc[-1]
    close_col  = s["up_candle"] if df["Close"].iloc[-1] >= df["Open"].iloc[-1] \
                 else s["down_candle"]
    for val, col, label in [
        (last_close, close_col,      f"₹{last_close:,.2f}"),
        (last_ema,   s["ema_color"], f"₹{last_ema:,.2f}"),
    ]:
        ax1.annotate(label,
                     xy=(1, val), xycoords=("axes fraction", "data"),
                     xytext=(4, 0), textcoords="offset points",
                     fontsize=8, fontweight="bold", color=s["bg"],
                     ha="left", va="center", annotation_clip=False,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor=col,
                               edgecolor="none", alpha=0.95))

    # Price panel legend
    leg1 = [
        mpatches.Patch(facecolor=s["up_candle"],   label="Bullish"),
        mpatches.Patch(facecolor=s["down_candle"], label="Bearish"),
        Line2D([0], [0], color=s["ema_color"], linewidth=1.8,
               label=f"EMA {EMA_PERIOD}"),
        Line2D([0], [0], color=s["recent_low"], linewidth=1.2,
               linestyle="--", label=f"{RECENT_LOW_BARS}-bar Low"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=s["sig_bull"], markersize=8,
               linestyle="None", label="RS Bull Cross"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=s["sig_bear"], markersize=8,
               linestyle="None", label="RS Bear Cross"),
    ]
    ax1.legend(handles=leg1, loc="upper left", fontsize=7.5,
               framealpha=0.6, facecolor=s["bg"],
               edgecolor=s["border"], labelcolor=s["text"], ncol=2)

    # ════════════════════════════════════════
    #  RS LINE PANEL
    # ════════════════════════════════════════
    rs_vals    = rs_df["rs"].values
    fast_vals  = rs_df["sma_fast"].values
    slow_vals  = rs_df["sma_slow"].values
    fast_above = rs_df["fast_above"].values

    ax2.plot(xs, rs_vals,   color=s["rs_line"],     linewidth=2,
             label="RS Line", zorder=4)
    ax2.plot(xs, fast_vals, color=s["rs_sma_fast"], linewidth=1.2,
             label=f"SMA {RS_SMA_FAST}", zorder=3)
    ax2.plot(xs, slow_vals, color=s["rs_sma_slow"], linewidth=1.2,
             label=f"SMA {RS_SMA_SLOW}", zorder=3)

    # MA cloud
    ax2.fill_between(xs, fast_vals, slow_vals,
                     where=fast_above, interpolate=True,
                     color=s["cloud_bull"], alpha=0.50, zorder=2)
    ax2.fill_between(xs, fast_vals, slow_vals,
                     where=~fast_above, interpolate=True,
                     color=s["cloud_bear"], alpha=0.50, zorder=2)

    # ── Signal circles on RS panel ───────────────────────────
    rs_min  = np.nanmin(rs_vals)
    rs_max  = np.nanmax(rs_vals)
    rs_span = rs_max - rs_min if rs_max != rs_min else 1.0

    rs_circle_band = rs_span * 0.06
    rs_circle_y    = rs_min - rs_span * 0.04 - rs_circle_band * 0.40
    ax2.set_ylim(rs_circle_y - rs_circle_band * 0.60,
                 rs_max + rs_span * 0.05)

    for i in range(n):
        if rs_df["cross_bull"].iloc[i]:
            ax2.plot(xs[i], rs_circle_y,
                     marker="o", markersize=9,
                     color=s["sig_bull"],
                     markeredgecolor=s["bg"],
                     markeredgewidth=0.8,
                     zorder=10, linestyle="None")
        elif rs_df["cross_bear"].iloc[i]:
            ax2.plot(xs[i], rs_circle_y,
                     marker="o", markersize=9,
                     color=s["sig_bear"],
                     markeredgecolor=s["bg"],
                     markeredgewidth=0.8,
                     zorder=10, linestyle="None")

    ax2.set_ylabel("RS Line", color=s["text"], fontsize=9)
    ax2.yaxis.set_label_position("right")
    ax2.yaxis.tick_right()

    leg2 = [
        Line2D([0], [0], color=s["rs_line"], linewidth=2, label="RS Line"),
        Line2D([0], [0], color=s["rs_sma_fast"], linewidth=1.2,
               label=f"SMA {RS_SMA_FAST}"),
        Line2D([0], [0], color=s["rs_sma_slow"], linewidth=1.2,
               label=f"SMA {RS_SMA_SLOW}"),
        mpatches.Patch(facecolor=s["cloud_bull"], alpha=0.5, label="Bull Cloud"),
        mpatches.Patch(facecolor=s["cloud_bear"], alpha=0.5, label="Bear Cloud"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=s["sig_bull"], markersize=8,
               linestyle="None", label="RS Bull Cross"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=s["sig_bear"], markersize=8,
               linestyle="None", label="RS Bear Cross"),
    ]
    ax2.legend(handles=leg2, loc="upper left", fontsize=7.5,
               framealpha=0.6, facecolor=s["bg"],
               edgecolor=s["border"], labelcolor=s["text"], ncol=2)

    # ── X-axis date labels ────────────────────
    step = max(n // 12, 1)
    ax2.set_xticks(xs[::step])
    ax2.set_xticklabels(
        [df.index[i].strftime("%d %b '%y") for i in range(0, n, step)],
        rotation=30, ha="right", fontsize=7.5, color=s["subtext"])
    plt.setp(ax1.get_xticklabels(), visible=False)

    # ── Title block ───────────────────────────
    lc   = df["Close"].iloc[-1]
    fc   = df["Close"].iloc[0]
    pct  = (lc - fc) / fc * 100
    sign = "+" if pct >= 0 else ""
    ccol = s["up_candle"] if pct >= 0 else s["down_candle"]

    fig.text(0.05, 0.955, f"{symbol}  |  NSE  |  Daily",
             color=s["text"], fontsize=13, fontweight="bold")
    fig.text(0.05, 0.935, f"₹{lc:,.2f}   {sign}{pct:.2f}%  (1Y)",
             color=ccol, fontsize=10)
    latest_date = df.index[-1].strftime("%d %b %Y")
    fig.text(0.96, 0.955, f"Latest Close: {latest_date}",
             color=s["text"], fontsize=9, ha="right", fontweight="bold")
    fig.text(0.96, 0.935,
             f"RS vs Nifty500  |  SMA({RS_SMA_FAST},{RS_SMA_SLOW})"
             f"  |  EMA {EMA_PERIOD}  |  Bars: {n}",
             color=s["subtext"], fontsize=8, ha="right")

    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=s["bg"], edgecolor="none")
    plt.close(fig)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  Chart Generator  -  NSE  |  RS Line + SMA Cloud Edition")
    print(f"{'='*60}")

    if not os.path.exists(EXCEL_FILE):
        print(f"\n[ERROR] '{EXCEL_FILE}' not found.")
        return

    symbols = read_symbols(EXCEL_FILE, SYMBOL_COL)
    print(f"\n  Loaded {len(symbols)} symbols from '{EXCEL_FILE}'")

    end_date   = datetime.today() + timedelta(days=1)
    start_date = end_date - timedelta(days=PERIOD_DAYS + 1)

    print(f"\n  Downloading benchmark ({RS_BENCHMARK})...")
    try:
        bench_raw = yf.download(RS_BENCHMARK,
                                start=start_date.strftime("%Y-%m-%d"),
                                end=end_date.strftime("%Y-%m-%d"),
                                interval="1d", auto_adjust=True, progress=False)
        if isinstance(bench_raw.columns, pd.MultiIndex):
            bench_raw.columns = bench_raw.columns.get_level_values(0)
        bench_df = bench_raw[["Close"]].dropna()
        bench_df.index = pd.to_datetime(bench_df.index)
        print(f"  ✓ Benchmark bars: {len(bench_df)}")
    except Exception as e:
        print(f"  ✗ Benchmark download failed: {e}")
        return

    success, failed = [], []

    for i, sym in enumerate(symbols, 1):
        ticker = sym if sym.endswith(EXCHANGE_SFX) else sym + EXCHANGE_SFX
        print(f"\n[{i:>3}/{len(symbols)}]  {ticker:<22}", end="", flush=True)
        try:
            df = yf.download(ticker,
                             start=start_date.strftime("%Y-%m-%d"),
                             end=end_date.strftime("%Y-%m-%d"),
                             interval="1d", auto_adjust=True, progress=False)

            min_bars = RS_SMA_SLOW + 10
            if df.empty or len(df) < min_bars:
                print(f"  ✗  Insufficient data ({len(df)} rows, need {min_bars}+)")
                failed.append(sym)
                continue

            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
            df.index = pd.to_datetime(df.index)
            df = df.tail(250)

            out = os.path.join(OUTPUT_DIR, f"{sym}.png")
            plot_chart(sym, df, bench_df, out)
            print(f"  ✔  {len(df)} bars  →  {out}")
            success.append(sym)

        except Exception:
            print(f"  ✗  Exception")
            traceback.print_exc()
            failed.append(sym)

    print(f"\n{'='*60}")
    print(f"  Done!  {len(success)} charts saved to '{OUTPUT_DIR}/'")
    if failed:
        print(f"  Failed ({len(failed)}): {', '.join(failed[:20])}"
              + (" ..." if len(failed) > 20 else ""))
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()