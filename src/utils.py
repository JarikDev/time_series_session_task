import math
import warnings

warnings.filterwarnings("ignore")

import yfinance as yf

from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io


def is_valid_ticker(ticker_name: str) -> bool:
    try:
        ticker = yf.Ticker(ticker_name)
        data = ticker.history(period="1d")
        return not data.empty
    except Exception:
        return False


def get_current_stock(ticker_name):
    if not is_valid_ticker(ticker_name):
        return f"Неизвестный тикер: {ticker_name}"
    ticker = yf.Ticker(ticker_name)
    price = ticker.history(period="1d")["Close"].iloc[-1]
    return f"Текущая цена {ticker_name}: {price:.2f} USD"


def download_2y_data(ticker_name):
    if not is_valid_ticker(ticker_name):
        raise Exception(f"Неизвестный тикер: {ticker_name}")
    data = yf.download(ticker_name, period="2y", interval="1d")
    data.columns = data.columns.get_level_values(0)
    data.dropna(inplace=True)
    return data


# Загрузка данных для обучения моделй
def load_series(ticker="AAPL", period="2y", column="Close"):
    df = yf.download(ticker, period=period, progress=False)
    if df.empty:
        raise ValueError(f"Не удалось загрузить {ticker}")
    s = df[column].astype(float).dropna()
    s.index = pd.to_datetime(s.index)
    # Приводим к бизнес-дням и закрываем праздники последним значением
    s = s.asfreq("B").ffill()
    s.name = column
    return s

# Делим на трейн тест
def train_test_split_supervised(df, test_size=0.2):
    split_idx = int(len(df) * (1 - test_size))
    return df.iloc[:split_idx], df.iloc[split_idx:]


# Метрики
def get_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return math.sqrt(mean_squared_error(y_true, y_pred))


def get_mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))) * 100.0)


def evaluate_predictions(y_true, y_pred):
    return {"RMSE": get_rmse(y_true, y_pred), "MAPE": get_mape(y_true, y_pred)}

# --------------------------------------------------------
# Предобработка данных для разных моделей
# --------------------------------------------------------

def preprocess_for_ml(series, n_lags=30):
    """
    Предобработка для классической ML-модели (RandomForest, Ridge и т.п.)
    - Создаёт лаговые и скользящие признаки
    - Добавляет лаги лог-доходностей
    """
    # гарантируем частоту и непрерывность
    s = series.asfreq("B").ffill().astype(float)
    r = np.log(s).diff()

    df = pd.DataFrame(index=s.index)
    df["y"] = s

    # лаги уровней и доходностей
    for lag in range(1, n_lags + 1):
        df[f"lag_{lag}"] = s.shift(lag)
        df[f"r_lag_{lag}"] = r.shift(lag)

    # скользящие статистики
    for w in (5, 10, 20):
        df[f"roll_mean_{w}"] = s.shift(1).rolling(w).mean()
        df[f"roll_std_{w}"] = s.shift(1).rolling(w).std()
        df[f"r_roll_mean_{w}"] = r.shift(1).rolling(w).mean()
        df[f"r_roll_std_{w}"] = r.shift(1).rolling(w).std()

    # целевая переменная — цена следующего дня
    df["target"] = s.shift(-1)

    return df.dropna()


def preprocess_for_stat(series):
    """
    Предобработка для статистических моделей (ARIMA, SARIMAX и др.)
    - Логарифмирование для стабилизации дисперсии
    - Приведение к бизнес-дням
    """
    s = series.asfreq("B").ffill().astype(float)
    s_log = np.log(s)
    return s_log


def preprocess_for_nn(series):
    """
    Предобработка для нейросетей (LSTM, GRU, RNN)
    - Логарифмирование
    - Масштабирование в диапазон [0,1]
    """
    # Если подали DataFrame (например, с колонкой 'Close') — берём первый столбец
    if isinstance(series, pd.DataFrame):
        if "Close" in series.columns:
            series = series["Close"]
        else:
            series = series.iloc[:, 0]

    s = series.asfreq("B").ffill().astype(float)
    s_log = np.log(s)
    scaler = MinMaxScaler()
    s_scaled = scaler.fit_transform(s_log.values.reshape(-1, 1)).flatten()
    s_scaled = pd.Series(s_scaled, index=s.index, name=s.name)
    return s_scaled, scaler

# # Лаговые признаки



# Обучение моделей
# RandomForest
def train_random_forest(train_df):
    feat_cols = [c for c in train_df.columns if c not in ('y', 'target')]
    X_train, y_train = train_df[feat_cols].values, train_df['target'].values
    model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model


def evaluate_random_fores(model, test_data):
    feat_cols = [c for c in test_data.columns if c not in ('y', 'target')]
    X_test = test_data[feat_cols].values
    y_true = test_data["target"].values
    y_pred = model.predict(X_test)
    metrics = {"RMSE": get_rmse(y_true, y_pred), "MAPE": get_mape(y_true, y_pred)}
    return metrics, y_true, y_pred


def forecast_random_forest(model, df, series, n_lags=30, forecast_days=30):
    """
    Прогноз RandomForest на N дней вперёд с пересчётом лагов и rolling-фич.
    Совместима с любыми версиями sklearn.
    """
    # Приводим к 1D-массиву
    if isinstance(series, pd.DataFrame):
        series_values = series.iloc[:, 0].values.flatten()
    else:
        series_values = series.values.flatten()

    values = list(series_values[-n_lags:])
    forecast_values = []

    # Берём признаки, использовавшиеся при обучении
    if hasattr(model, "feature_names_in_"):
        feature_cols = list(model.feature_names_in_)
    else:
        feature_cols = [c for c in df.columns if c not in ("target", "y")]

    for _ in range(forecast_days):
        temp = {}

        # Лаги
        for lag in range(1, n_lags + 1):
            temp[f"lag_{lag}"] = values[-lag]

        # Скользящие признаки
        for w in (5, 10, 20):
            vals = np.array(values[-w:]) if len(values) >= w else np.array(values)
            temp[f"roll_mean_{w}"] = float(np.mean(vals))
            temp[f"roll_std_{w}"] = float(np.std(vals))

        # Приводим порядок признаков
        X_pred = pd.DataFrame([temp])
        X_pred = X_pred.reindex(columns=feature_cols, fill_value=0)

        # Предсказание
        y_pred = float(model.predict(X_pred)[0])
        forecast_values.append(y_pred)
        values.append(y_pred)

    # Будущие даты
    future_dates = pd.date_range(start=series.index[-1] + pd.Timedelta(days=1), periods=forecast_days)
    return pd.Series(forecast_values, index=future_dates, name="Forecast")


# ARIMA
def train_arima(train_series):
    """
    Подбор ARIMA(p,d,q) c минимальным AIC.
    ВАЖНО: тренд не используем; если d=1 — разрешаем только константу (drift).
    Это сильно снижает переобучение на уровнях цен.
    """
    y = train_series.astype(float)

    best_aic = np.inf
    best_res, best_order, best_trend = None, None, None

    for p in range(0, 5):           # шире сетка по p,q
        for d in (0, 1, 2):         # небольшая глубина дифференцирования
            for q in range(0, 5):
                # Тренд выбираем осознанно
                trend = 'n' if d == 0 else 'c'  # без тренда на уровнях; drift при d>=1
                try:
                    model = ARIMA(
                        y,
                        order=(p, d, q),
                        trend=trend,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    res = model.fit()
                    if np.isfinite(res.aic) and res.aic < best_aic:
                        best_aic = res.aic
                        best_res = res
                        best_order = (p, d, q)
                        best_trend = trend
                except Exception:
                    continue

    if best_res is None:
        best_res = ARIMA(y, order=(1, 1, 0), trend='c',
                         enforce_stationarity=False,
                         enforce_invertibility=False).fit()
        best_order, best_trend = (1, 1, 0), 'c'

    print(f"[ARIMA] Best order={best_order}, trend={best_trend}, AIC={best_aic:.2f}")
    return best_res



def evaluate_arima(model, test_data):
    """
    Walk-forward оценка ARIMA — прогноз по одному шагу с дообучением.
    """
    y_true = test_data["target"].values.astype(float)
    preds = []

    # извлекаем исходную историю
    y_hist = np.asarray(model.model.endog).flatten()
    full_index = model.model.data.row_labels

    # текущее состояние модели
    cur_model = model

    for t in test_data.index:
        try:
            # прогноз на 1 шаг вперёд
            y_hat = float(cur_model.forecast(steps=1)[-1])
        except Exception:
            y_hat = float(test_data.loc[t, "y"])
        preds.append(y_hat)

        # добавляем новое наблюдение
        try:
            # append требует 1D-массив
            cur_model = cur_model.append(endog=[float(test_data.loc[t, "y"])], refit=False)
        except Exception:
            # резерв — полный refit
            hist = np.concatenate([y_hist, [float(test_data.loc[t, "y"])]])
            hist_index = pd.date_range(start=full_index[0], periods=len(hist), freq="B")
            cur_model = ARIMA(
                pd.Series(hist, index=hist_index),
                order=cur_model.model.order,
                trend=cur_model.model.trend,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit()
            y_hist = hist
            full_index = hist_index

    y_pred = np.array(preds, dtype=float)
    metrics = {
        "RMSE": get_rmse(y_true, y_pred),
        "MAPE": get_mape(y_true, y_pred),
    }
    return metrics, y_true, y_pred


def forecast_arima(model, series, forecast_days=30):
    """
    Прогноз ARIMA на N бизнес-дней вперёд с корректной датой.
    """
    try:
        s = series.astype(float)
        if not isinstance(s.index, pd.DatetimeIndex):
            s.index = pd.to_datetime(s.index)
        if s.index.freq != 'B':
            s = s.asfreq('B').ffill()

        # multi-step прогноз
        forecast = np.asarray(model.forecast(steps=forecast_days)).astype(float).flatten()

        # индекс будущего прогноза — бизнес-дни
        future_index = pd.bdate_range(start=s.index[-1] + pd.tseries.offsets.BDay(1), periods=forecast_days)
        return pd.Series(forecast, index=future_index, name="Forecast")
    except Exception as e:
        print(f"[ARIMA forecast error] {e}")
        last = float(series.iloc[-1])
        future_index = pd.bdate_range(start=series.index[-1] + pd.tseries.offsets.BDay(1), periods=forecast_days)
        return pd.Series(np.full(forecast_days, last, dtype=float), index=future_index, name="Forecast")

# SARIMAX
def train_sarimax(train_series):
    """
    Подбор SARIMAX(p,d,q)(P,D,Q,5) с минимальным AIC.
    5 — недельная сезонность (торговые дни).
    """
    y = train_series.astype(float)
    best_aic = np.inf
    best_model = None
    best_order = None
    best_seasonal = None

    for p in range(0, 3):
        for d in range(0, 2):
            for q in range(0, 3):
                for P in range(0, 2):
                    for D in range(0, 2):
                        for Q in range(0, 2):
                            try:
                                model = SARIMAX(
                                    y,
                                    order=(p, d, q),
                                    seasonal_order=(P, D, Q, 5),
                                    trend="c",
                                    enforce_stationarity=False,
                                    enforce_invertibility=False,
                                )
                                res = model.fit(disp=False)
                                if res.aic < best_aic:
                                    best_aic = res.aic
                                    best_model = res
                                    best_order = (p, d, q)
                                    best_seasonal = (P, D, Q, 5)
                            except Exception:
                                continue

    if best_model is None:
        best_model = SARIMAX(
            y,
            order=(1, 1, 0),
            seasonal_order=(0, 1, 1, 5),
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        best_order, best_seasonal = (1, 1, 0), (0, 1, 1, 5)

    print(f"[SARIMAX] Best order={best_order}, seasonal={best_seasonal}, AIC={best_aic:.2f}")
    return best_model

def evaluate_sarimax(model, test_data):
    """
    Оценка SARIMAX на тестовом наборе через walk-forward прогноз.
    """
    y_true = test_data["target"].values.astype(float)
    preds = []

    cur_model = model
    y_hist = np.asarray(model.model.endog).flatten()

    for t in test_data.index:
        try:
            y_hat = float(cur_model.forecast(steps=1)[-1])
        except Exception:
            y_hat = float(test_data.loc[t, "y"])
        preds.append(y_hat)

        # добавляем одно наблюдение
        try:
            cur_model = cur_model.append(endog=[float(test_data.loc[t, "y"])], refit=False)
        except Exception:
            hist = np.concatenate([y_hist, [float(test_data.loc[t, "y"])]])
            cur_model = SARIMAX(
                hist,
                order=model.model.order,
                seasonal_order=model.model.seasonal_order,
                trend='c',
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit(disp=False)
            y_hist = hist

    y_pred = np.array(preds)
    metrics = {
        "RMSE": get_rmse(y_true, y_pred),
        "MAPE": get_mape(y_true, y_pred),
    }
    return metrics, y_true, y_pred

def forecast_sarimax(model, series, forecast_days=30):
    """Прогноз SARIMAX на N бизнес-дней вперёд."""
    s = series.astype(float)
    s = s.asfreq("B").ffill()

    try:
        forecast = model.forecast(steps=forecast_days)
        forecast = np.asarray(forecast, dtype=float)
    except Exception as e:
        print(f"[SARIMAX forecast error] {e}")
        forecast = np.full(forecast_days, s.iloc[-1])

    future_idx = pd.bdate_range(start=s.index[-1] + pd.tseries.offsets.BDay(1),
                                periods=forecast_days)
    return pd.Series(forecast, index=future_idx, name="Forecast")


# LSTM (PyTorch)
class LSTMDataset(Dataset):
    def __init__(self, data, seq_len=30):
        self.X, self.y = [], []
        for i in range(seq_len, len(data)):
            self.X.append(data[i - seq_len:i])
            self.y.append(data[i])
        self.X = torch.tensor(self.X, dtype=torch.float32).unsqueeze(-1)
        self.y = torch.tensor(self.y, dtype=torch.float32).unsqueeze(-1)

    def __len__(self): return len(self.X)

    def __getitem__(self, idx): return self.X[idx], self.y[idx]


class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out


def train_lstm(series, seq_len=30, train_size=0.8, epochs=25, batch_size=32, lr=1e-3, patience=3):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series.values.reshape(-1, 1)).flatten()

    split_idx = int(len(scaled) * train_size)
    train_data = scaled[:split_idx]
    test_data = scaled[split_idx - seq_len:]

    train_ds = LSTMDataset(train_data, seq_len)
    val_ds = LSTMDataset(test_data, seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMModel().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = np.inf
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(X)
            pred = pred + torch.randn_like(pred) * 0.001  # шум
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_loss = total_loss / len(train_loader)

        # --- валидация ---
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                pred = model(X)
                val_loss += criterion(pred, y).item()
        val_loss /= len(val_loader)

        # --- early stopping ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch + 1}, val_loss={val_loss:.6f}")
            break

    return model, scaler


def evaluate_lstm(model, test_data, scaler, seq_len=30):
    scaled = scaler.transform(test_data["y"].values.reshape(-1, 1)).flatten()
    test_ds = LSTMDataset(scaled, seq_len)
    if len(test_ds) == 0:
        print("[WARN] LSTM test set is empty — skipping evaluation.")
        return {"RMSE": np.nan, "MAPE": np.nan}, np.array([]), np.array([])

    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    device = next(model.parameters()).device
    model.eval()
    preds, reals = [], []

    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            pred = model(X).cpu().numpy()
            preds.extend(pred.flatten())
            reals.extend(y.numpy().flatten())

    if len(reals) == 0:
        print("[WARN] No predictions generated by LSTM.")
        return {"RMSE": np.nan, "MAPE": np.nan}, np.array([]), np.array([])

    y_true = scaler.inverse_transform(np.array(reals).reshape(-1, 1)).ravel()
    y_pred = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).ravel()
    metrics = {"RMSE": get_rmse(y_true, y_pred), "MAPE": get_mape(y_true, y_pred)}
    return metrics, y_true, y_pred


def forecast_lstm(model, series, scaler, n_lags=30, forecast_days=30):
    """Прогноз LSTM на N дней вперёд"""
    last_data = series.values[-n_lags:].reshape(-1, 1)
    scaled_last = scaler.transform(last_data).flatten().tolist()

    device = next(model.parameters()).device
    model.eval()
    preds_scaled = []

    for _ in range(forecast_days):
        seq = torch.tensor(scaled_last[-n_lags:], dtype=torch.float32).view(1, n_lags, 1).to(device)
        with torch.no_grad():
            pred_scaled = model(seq).cpu().numpy().flatten()[0]
        preds_scaled.append(pred_scaled)
        scaled_last.append(pred_scaled)

    forecast = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).ravel()
    future_dates = pd.date_range(start=series.index[-1] + pd.Timedelta(days=1), periods=forecast_days)
    return pd.Series(forecast, index=future_dates, name="Forecast")


def get_model(ticker_name="AAPL"):
    PERIOD = "2y"
    TARGET = "Close"
    N_LAGS = 30
    TEST_SIZE = 0.2

    # --- загрузка ---
    series = load_series(ticker_name, PERIOD, TARGET)

    # --- 1. Классическая ML-модель ---
    df_ml = preprocess_for_ml(series, n_lags=N_LAGS)
    train_df, test_df = train_test_split_supervised(df_ml, TEST_SIZE)
    rf_model = train_random_forest(train_df)
    metrics_rf, *_ = evaluate_random_fores(rf_model, test_df)

    # --- 2. Статистическая модель ---
    s_stat = preprocess_for_stat(series)
    arima_model = train_arima(s_stat.loc[train_df.index])
    sarimax_model = train_sarimax(s_stat.loc[train_df.index])
    metrics_arima, *_ = evaluate_arima(arima_model, test_df)
    metrics_sarimax, *_ = evaluate_sarimax(sarimax_model, test_df)

    # --- 3. Нейросетевая модель ---
    s_nn, scaler = preprocess_for_nn(series)
    lstm_model, _ = train_lstm(s_nn, seq_len=N_LAGS, train_size=1 - TEST_SIZE)
    metrics_lstm, *_ = evaluate_lstm(lstm_model, test_df, scaler, seq_len=N_LAGS)

    # --- результаты ---
    results = {
        "RandomForest": metrics_rf,
        "ARIMA": metrics_arima,
        "SARIMAX": metrics_sarimax,
        "LSTM": metrics_lstm,
    }

    print("\nМетрики моделей:")
    for name, m in results.items():
        print(f"{name:10s}  RMSE={m['RMSE']:.4f}  MAPE={m['MAPE']:.2f}%")

    best_model_name = min(results, key=lambda k: (results[k]["RMSE"], results[k]["MAPE"]))
    print(f"\nЛучшая модель: {best_model_name}")

    # выбор лучшей
    best_model = {
        "RandomForest": rf_model,
        "ARIMA": arima_model,
        "SARIMAX": sarimax_model,
        "LSTM": lstm_model,
    }[best_model_name]

    best_scaler = scaler if best_model_name == "LSTM" else None

    return best_model, best_model_name, series, df_ml, best_scaler, results



# Построение прогноза
def make_forecast(best_model, model_name, series, df, scaler, n_lags=30, forecast_days=30):
    """Строит прогноз на 30 дней вперёд для выбранной модели"""
    if model_name == "ARIMA":
        forecast = forecast_arima(best_model, series, forecast_days=forecast_days)
    elif model_name == "SARIMAX":
        forecast = forecast_sarimax(best_model, series, forecast_days=forecast_days)
    elif model_name == "RandomForest":
        forecast = forecast_random_forest(best_model, df, series, n_lags=n_lags, forecast_days=forecast_days)
    elif model_name == "LSTM":
        forecast = forecast_lstm(best_model, series, scaler, n_lags=n_lags, forecast_days=forecast_days)
    else:
        raise ValueError("Неизвестная модель")
    return forecast


# Визуализация

def plot_forecast(series, forecast, ticker, model_name):
    """Создает график прогноза и возвращает BytesIO-объект"""
    plt.figure(figsize=(10, 5))
    plt.plot(series[-90:], label="Исторические данные", color="blue")
    plt.plot(forecast, label="Прогноз", color="orange")
    plt.axvline(series.index[-1], color="gray", linestyle="--", label="Текущий день")
    plt.title(f"Прогноз цены акции {ticker} на 30 дней ({model_name})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # сохраняем график в буфер
    buffer = io.BytesIO()
    plt.savefig(buffer, format="png")
    buffer.seek(0)
    plt.close()
    return buffer


# Анализ прогноза (рост/падение)
def analyze_forecast(series, forecast):
    """Возвращает изменение цены (%) за период прогноза"""

    # гарантируем, что series — это 1D Series
    series = getattr(series, "squeeze", lambda: series)()

    last_price = series.iloc[-1]
    if isinstance(last_price, pd.Series):
        last_price = last_price.squeeze()

    forecast_end = forecast.iloc[-1]
    if isinstance(forecast_end, pd.Series):
        forecast_end = forecast_end.squeeze()

    change_pct = (forecast_end - last_price) / last_price * 100

    print(f"\nТекущая цена: {float(last_price):.2f}")
    print(f"Прогноз через 30 дней: {float(forecast_end):.2f}")
    print(f"Изменение: {change_pct:+.2f}%")

    return float(change_pct)


# Поиск торговых сигналов
def find_trade_points(forecast, window: int = 5):
    """Определяет дни покупки/продажи по локальным экстремумам и изменениям"""
    arr = forecast.values
    idx_max = argrelextrema(arr, np.greater, order=window)[0]
    idx_min = argrelextrema(arr, np.less, order=window)[0]

    max_dates = forecast.index[idx_max]
    min_dates = forecast.index[idx_min]

    print("\nИнвестиционные рекомендации:")
    if len(min_dates) == 0 and len(max_dates) == 0:
        # fallback — хотя бы одно действие
        if forecast.iloc[-1] > forecast.iloc[0]:
            print("Рекомендуется покупать (рост тренда).")
        else:
            print("Рекомендуется продавать (падение тренда).")
        return [], []

    print(f"Покупать (минимумы): {', '.join(d.strftime('%Y-%m-%d') for d in min_dates)}")
    print(f"Продавать (максимумы): {', '.join(d.strftime('%Y-%m-%d') for d in max_dates)}")
    return list(min_dates), list(max_dates)


# Расчёт условной прибыли
def calculate_profit(forecast, buy_dates, sell_dates, start_money=300):
    """Вычисляет условную прибыль при стратегии buy/sell"""
    balance = start_money
    shares = 0
    for date in forecast.index:
        price = forecast.loc[date]
        if date in buy_dates and balance > 0:
            shares = balance / price
            balance = 0
            print(f"Покупка {shares:.2f} акций по {price:.2f} ({date.date()})")
        elif date in sell_dates and shares > 0:
            balance = shares * price
            shares = 0
            print(f"Продажа по {price:.2f} ({date.date()}) — баланс {balance:.2f}")

    final_balance = balance + shares * forecast.iloc[-1]
    profit = final_balance - start_money
    profit_pct = profit / start_money * 100
    print(f"\nИтог: {profit:+.2f} USD ({profit_pct:+.2f}%), баланс {final_balance:.2f}")
    return profit, profit_pct, final_balance


# Основная функция
def predict(ticker_name="AAPL", money=300):
    """Комплексный прогноз, визуализация и инвестиционный анализ"""
    # --- получаем лучшую модель и метрики ---
    model, name, series, df, scaler, results = get_model(ticker_name)

    # --- прогноз ---
    forecast = make_forecast(model, name, series, df, scaler, n_lags=30, forecast_days=30)

    # --- анализ изменения ---
    change_pct = analyze_forecast(series, forecast)
    last_price = float(series.iloc[-1])
    forecast_price = float(forecast.iloc[-1])

    # --- график ---
    plot_buffer = plot_forecast(series, forecast, ticker_name, name)

    # --- торговые сигналы ---
    buy_dates, sell_dates = find_trade_points(forecast)

    # --- прибыль ---
    profit, profit_pct, final_balance = calculate_profit(forecast, buy_dates, sell_dates, start_money=money)

    # --- метрики всех моделей из results ---
    all_metrics = {
        "rf_rmse": results["RandomForest"]["RMSE"],
        "rf_mape": results["RandomForest"]["MAPE"],
        "arima_rmse": results["ARIMA"]["RMSE"],
        "arima_mape": results["ARIMA"]["MAPE"],
        "sarimax_rmse": results["SARIMAX"]["RMSE"],
        "sarimax_mape": results["SARIMAX"]["MAPE"],
        "lstm_rmse": results["LSTM"]["RMSE"],
        "lstm_mape": results["LSTM"]["MAPE"],
    }

    # --- итог ---
    result = {
        "ticker": ticker_name,
        "model": name,
        "forecast": forecast,
        "change_pct": change_pct,
        "plot_buffer": plot_buffer,
        "last_price": last_price,
        "forecast_price": forecast_price,
        "recommendations": {
            "buy_dates": [d.strftime("%Y-%m-%d") for d in buy_dates],
            "sell_dates": [d.strftime("%Y-%m-%d") for d in sell_dates],
            "profit_usd": profit,
            "profit_pct": profit_pct,
            "final_balance": final_balance,
        },
        # метрики лучшей модели
        "RMSE": results[name]["RMSE"],
        "MAPE": results[name]["MAPE"],
        # метрики всех моделей
        **all_metrics,
    }

    return result

