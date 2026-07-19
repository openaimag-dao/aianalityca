# -*- coding: utf-8 -*-
"""
Система анализа корреляций: DXY / нефть / ставка ФРС / S&P500 / Nasdaq / BTC / ETH
Запуск: GitHub Codespaces или Google Colab
Установка: pip install yfinance pandas numpy matplotlib seaborn
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============ НАСТРОЙКИ ============
START = "2019-01-01"          # с 2019 — захватываем цикл ковида, ужесточение 2022, восстановление
ROLLING_WINDOW = 90           # окно скользящей корреляции (дней)
MAX_LAG = 30                  # максимальный лаг для кросс-корреляции (дней)

TICKERS = {
    "DXY":    "DX-Y.NYB",     # индекс доллара
    "OIL":    "BZ=F",         # нефть Brent (CL=F — WTI)
    "US10Y":  "^TNX",         # доходность 10-летних трежерис (прокси ожиданий по ставке ФРС)
    "SP500":  "^GSPC",
    "NASDAQ": "^IXIC",
    "BTC":    "BTC-USD",
    "ETH":    "ETH-USD",
}

# ============ ЗАГРУЗКА ============
print("Загрузка данных...")
frames = {}
for name, ticker in TICKERS.items():
    df = yf.download(ticker, start=START, progress=False, auto_adjust=True)
    if df.empty:
        print(f"  !! {name} ({ticker}) — нет данных, пропускаю")
        continue
    frames[name] = df["Close"].squeeze()
    print(f"  {name}: {len(df)} точек")

prices = pd.DataFrame(frames).dropna(how="all")
# Крипта торгуется 7 дней в неделю, акции — 5. Выравниваем по будням, пропуски тянем вперёд
prices = prices.asfreq("B").ffill().dropna()

# Логарифмические доходности — корреляции считаем ПО НИМ, не по ценам!
# Корреляция цен даёт ложные высокие значения из-за общего тренда.
returns = np.log(prices / prices.shift(1)).dropna()

# ============ 1. ПОЛНАЯ МАТРИЦА КОРРЕЛЯЦИЙ ============
corr_full = returns.corr()
print("\n=== Матрица корреляций (дневные доходности, весь период) ===")
print(corr_full.round(2).to_string())

plt.figure(figsize=(9, 7))
sns.heatmap(corr_full, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            vmin=-1, vmax=1, square=True)
plt.title(f"Корреляции дневных доходностей ({START} — сегодня)")
plt.tight_layout()
plt.savefig("corr_matrix.png", dpi=150)
plt.close()

# ============ 2. СКОЛЬЗЯЩАЯ КОРРЕЛЯЦИЯ С BTC ============
pairs = ["DXY", "NASDAQ", "SP500", "US10Y", "OIL"]
rolling = pd.DataFrame({
    p: returns["BTC"].rolling(ROLLING_WINDOW).corr(returns[p]) for p in pairs
}).dropna()

plt.figure(figsize=(13, 6))
for p in pairs:
    plt.plot(rolling.index, rolling[p], label=f"BTC ~ {p}", linewidth=1.3)
plt.axhline(0, color="black", linewidth=0.7)
plt.legend()
plt.title(f"Скользящая корреляция BTC с макро-активами (окно {ROLLING_WINDOW} дн.)")
plt.ylabel("корреляция")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("rolling_corr_btc.png", dpi=150)
plt.close()

print(f"\n=== Текущая скользящая корреляция BTC (последние {ROLLING_WINDOW} дн.) ===")
print(rolling.iloc[-1].round(2).to_string())

# ============ 3. КРОСС-КОРРЕЛЯЦИЯ С ЛАГАМИ ============
# Вопрос: опережает ли актив X движение BTC на N дней?
# lag > 0 означает: доходность X сегодня коррелирует с доходностью BTC через lag дней
def cross_corr(x, y, max_lag):
    out = {}
    for lag in range(-max_lag, max_lag + 1):
        out[lag] = x.corr(y.shift(-lag))
    return pd.Series(out)

print(f"\n=== Кросс-корреляции с лагами (макс. |corr| и на каком лаге) ===")
for p in pairs:
    cc = cross_corr(returns[p], returns["BTC"], MAX_LAG)
    best_lag = cc.abs().idxmax()
    direction = "X опережает BTC" if best_lag > 0 else ("BTC опережает X" if best_lag < 0 else "синхронно")
    print(f"  {p:7s}: corr={cc[best_lag]:+.2f} на лаге {best_lag:+d} дн. ({direction})")

# ============ 4. РЕЖИМЫ РЫНКА: DXY КАК ФИЛЬТР ============
# Средняя доходность BTC в дни роста/падения доллара
dxy_up = returns.loc[returns["DXY"] > 0, "BTC"]
dxy_dn = returns.loc[returns["DXY"] < 0, "BTC"]
print("\n=== BTC в зависимости от направления DXY (средняя дневная доходность) ===")
print(f"  DXY растёт : BTC {dxy_up.mean()*100:+.3f}% в день (n={len(dxy_up)})")
print(f"  DXY падает : BTC {dxy_dn.mean()*100:+.3f}% в день (n={len(dxy_dn)})")

# ============ 5. СВОДКА ============
returns.to_csv("returns.csv")
corr_full.to_csv("corr_matrix.csv")
rolling.to_csv("rolling_corr_btc.csv")
print("\nГотово. Файлы: corr_matrix.png, rolling_corr_btc.png, *.csv")
print("\nВАЖНО: корреляция — это НЕ прогноз. Она показывает, как активы двигались")
print("вместе в прошлом. Используй как фильтр риска, а не как сигнал входа.")
