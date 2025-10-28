import yfinance as yf

# создаём объект тикера, например, Apple
ticker = yf.Ticker("AAPL")

# получаем исторические данные
data = ticker.history(period="1mo")  # последние 30 дней
print(data.head())
print(data.info())

import matplotlib.pyplot as plt

data = yf.download("TSLA", period="6mo")
data["Close"].plot(title="Tesla Stock Price (6 months)")
plt.show()