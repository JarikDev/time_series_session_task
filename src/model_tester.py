from models import TS_RandomForest, TS_LSTM, TS_AUTO_ARIMA
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
from PIL import Image
from src.models import TS_SARIMAX

ticker = "AAPL"
period = "2y"

data = yf.download(ticker,period=period,interval="1d")
data.columns = data.columns.get_level_values(0)
data.dropna(inplace=True)

##### model_rf
model_rf = TS_RandomForest(ticker, data)
model_name,forecast_series, metrics, plot_buf = model_rf.get_prediction_and_metrics()
print(f"model name: {model_name}")
print(forecast_series)
print(f"model metrics: {metrics}")

# plot_buf — это объект BytesIO, возвращённый get_plot()
image = Image.open(plot_buf)

plt.figure(figsize=(10, 5))
plt.imshow(image)
plt.axis("off")  # убрать оси
plt.show()

##### model_auto_arima
model_auto_arima = TS_AUTO_ARIMA(ticker, data)
model_name,forecast_series, metrics, plot_buf = model_auto_arima.get_prediction_and_metrics()
print(f"model name: {model_name}")
print(forecast_series)
print(f"model metrics: {metrics}")

# plot_buf — это объект BytesIO, возвращённый get_plot()
image = Image.open(plot_buf)
plt.figure(figsize=(10, 5))
plt.imshow(image)
plt.axis("off")  # убрать оси
plt.show()

##### model_sarimax
model_sarimax = TS_SARIMAX(ticker, data)
model_name,forecast_series, metrics, plot_buf= model_sarimax.get_prediction_and_metrics()
print(f"model name: {model_name}")
print(forecast_series)
print(f"model metrics: {metrics}")

# plot_buf — это объект BytesIO, возвращённый get_plot()
image = Image.open(plot_buf)
plt.figure(figsize=(10, 5))
plt.imshow(image)
plt.axis("off")  # убрать оси
plt.show()

##### model_lstm
model_lstm = TS_LSTM(ticker, data)
model_name,forecast_series, metrics, plot_buf= model_lstm.get_prediction_and_metrics()
print(f"model name: {model_name}")
print(forecast_series)
print(f"model metrics: {metrics}")

# plot_buf — это объект BytesIO, возвращённый get_plot()
image = Image.open(plot_buf)
plt.figure(figsize=(10, 5))
plt.imshow(image)
plt.axis("off")  # убрать оси
plt.show()