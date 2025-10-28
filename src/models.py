import io
import math
import warnings
from abc import abstractmethod

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yfinance as yf
from pmdarima import auto_arima
from scipy.signal import argrelextrema
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

# matplotlib.use("Agg")

RANDOM_STATE = 42
TARGET_COL = "Close"


# Метрики
def mae(y_test: np.ndarray, y_pred: np.ndarray) -> float:
    return round(mean_absolute_error(y_test, y_pred), 4)


def mape(y_test: np.ndarray, y_pred: np.ndarray) -> float:
    return round(float(np.mean(np.abs((y_test - y_pred) / y_test)) * 100.0), 4)


def rmse(y_test: np.ndarray, y_pred: np.ndarray) -> float:
    return round(math.sqrt(mean_squared_error(y_test, y_pred)), 4)


def r2(y_test: np.ndarray, y_pred: np.ndarray) -> float:
    return round(r2_score(y_test, y_pred), 4)


# Интерфейс для моделей
class TSModel:

    @abstractmethod
    def get_prediction_and_metrics(self):
        pass

    def evaluate(self, y_test, y_pred):
        metrics = {
            "mae": mae(y_test, y_pred),
            "mape": mape(y_test, y_pred),
            "rmse": rmse(y_test, y_pred),
            "r2": r2(y_test, y_pred)
        }
        return metrics

    def get_plot(self, ticker, data, forecast, target_col=TARGET_COL, forecast_days=30, model_name="model"):
        """Универсальный график прогноза для всех моделей"""
        plt.figure(figsize=(10, 5))
        plt.plot(data[target_col][-90:], label="Исторические данные", color="blue")
        plt.plot(forecast, label="Прогноз", color="orange")
        plt.axvline(data.index[-1], color="gray", linestyle="--", label="Текущий день")
        plt.title(f"Прогноз {ticker} на {forecast_days} дней ({model_name})")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        buffer = io.BytesIO()
        plt.savefig(buffer, format="png")
        buffer.seek(0)
        plt.close()
        return buffer


class TS_RandomForest(TSModel):
    def __init__(self, ticker, input_df):
        self.ticker = ticker
        self.input_df = input_df.asfreq("B").ffill().astype(float).copy()
        self.name = "random_forest"
        self.n_lags = 30
        self.forecast_days = 30
        self.lag_list = [1, 2, 3, 5, 10, 20, 30]  # можно: list(range(1, 31))
        self.sma_list = [5, 10, 20, 50]

    def prepare_data(self):
        df = self.input_df.copy()
        for lag in self.lag_list:
            df[f"lag_{lag}"] = df[TARGET_COL].shift(lag)
        for sma in self.sma_list:
            df[f"sma_{sma}"] = df[TARGET_COL].shift(1).rolling(sma).mean()

        r = np.log(df[TARGET_COL]).diff()
        for lag in self.lag_list:
            df[f"r_lag_{lag}"] = r.shift(lag)
        df["target"] = df[TARGET_COL].shift(-1)
        df.dropna(inplace=True)
        return df

    def get_prediction_and_metrics(self):
        df = self.prepare_data()
        feat_cols = [c for c in df.columns if c not in ("target", TARGET_COL)]
        X = df[feat_cols].values
        y = df["target"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )

        model = RandomForestRegressor(
            n_estimators=400,  # можно чуть больше деревьев
            max_depth=None,  # снимаем лимит
            min_samples_leaf=3,  # лёгкая регуляризация
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = self.evaluate(y_test, y_pred)

        # мультишаговый прогноз на 30 торговых дней
        hist = self.input_df[TARGET_COL].values
        values = list(hist[-min(self.n_lags, len(hist)):])
        forecast_values = []

        for _ in range(self.forecast_days):
            temp = {}

            # 1) лаги уровней
            for lag in self.lag_list:
                if len(values) >= lag:
                    temp[f"lag_{lag}"] = float(values[-lag])

            # 2) лаги лог-доходностей (ОБЯЗАТЕЛЬНО для совпадения с train)
            # r[t] = log(values[t]) - log(values[t-1])
            r = np.diff(np.log(values))  # длина len(values)-1
            for lag in self.lag_list:
                temp[f"r_lag_{lag}"] = float(r[-lag]) if len(r) >= lag else 0.0

            # 3) скользящие средние уровней
            for sma in self.sma_list:
                tail = np.array(values[-sma:]) if len(values) >= sma else np.array(values)
                temp[f"sma_{sma}"] = float(np.mean(tail)) if len(tail) else float(values[-1])

            # сформировать X и предсказать
            X_pred = pd.DataFrame([temp]).reindex(columns=feat_cols, fill_value=0.0)
            y_next = float(model.predict(X_pred)[0])

            forecast_values.append(y_next)
            values.append(y_next)

        future_dates = pd.bdate_range(
            start=self.input_df.index[-1] + pd.tseries.offsets.BDay(1),
            periods=self.forecast_days
        )
        forecast_series = pd.Series(forecast_values, index=future_dates, name="Forecast")

        plot_buf = self.get_plot(
            self.ticker, self.input_df, forecast_series,
            target_col=TARGET_COL, forecast_days=self.forecast_days, model_name=self.name
        )
        return self.name, forecast_series, metrics, plot_buf

class TS_AUTO_ARIMA(TSModel):
    def __init__(self, ticker, input_df):
        self.ticker = ticker
        self.input_df = input_df.copy()
        self.name = "auto_arima"
        self.forecast_days = 30

    def get_prediction_and_metrics(self):
        series = self.input_df[TARGET_COL].asfreq("B").ffill().astype(float)
        y_log = np.log(series)

        train_size = len(y_log) - self.forecast_days
        y_train = y_log.iloc[:train_size]
        y_test = y_log.iloc[train_size:]

        best_model = None
        best_aic = np.inf
        best_m = None

        # перебор возможных периодов сезонности
        for m in [5, 10, 21, 63]:
            model = auto_arima(
                y_train,
                seasonal=True,
                m=m,
                stepwise=True,
                trace=False,
                error_action="ignore",
                suppress_warnings=True,
                max_p=4, max_q=4,
                max_P=2, max_Q=2,
                d=None, D=None,
                start_p=0, start_q=0,
                information_criterion="aic"
            )
            if model.aic() < best_aic:
                best_model = model
                best_aic = model.aic()
                best_m = m

        # Прогноз в лог-пространстве
        f_log = best_model.predict(n_periods=self.forecast_days)
        f = np.exp(f_log)
        f.index = pd.bdate_range(
            start=series.index[-1] + pd.tseries.offsets.BDay(1),
            periods=self.forecast_days
        )

        # Метрики
        y_true = np.exp(y_test.values)
        y_pred = f.values
        metrics = self.evaluate(y_true, y_pred)

        plot_buf = self.get_plot(
            self.ticker, self.input_df, f,
            target_col=TARGET_COL,
            forecast_days=self.forecast_days,
            model_name=f"{self.name} (m={best_m})"
        )

        return self.name, f, metrics, plot_buf


# SARIMAX не используем, уж больно долго считает
class TS_SARIMAX(TSModel):
    def __init__(self, ticker, input_df, forecast_days=30, use_log=True, seasonal_period=21, use_exog=False):
        """
        Улучшенная версия SARIMAX-модели
        ticker: тикер инструмента (например 'AAPL')
        input_df: DataFrame с колонками ['Date', 'Close', ...]
        forecast_days: длина прогноза в днях
        use_log: логарифмировать ли ряд
        seasonal_period: длина сезонного цикла (21 ~ месяц торговых дней)
        use_exog: использовать ли экзогенные признаки (например, Volume)
        """
        self.ticker = ticker
        self.input_df = input_df.copy()
        self.forecast_days = forecast_days
        self.use_log = use_log
        self.seasonal_period = seasonal_period
        self.use_exog = use_exog
        self.name = "sarimax"

    def prepare_data(self):
        df = self.input_df.copy()
        df = df.asfreq("B").ffill()
        y = df["Close"].astype(float)

        if self.use_exog and "Volume" in df.columns:
            X = df[["Volume"]].astype(float)
        else:
            X = None

        if self.use_log:
            y = np.log(y)
        return y, X

    def get_prediction_and_metrics(self):
        y, X = self.prepare_data()

        train_size = len(y) - self.forecast_days
        y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
        X_train, X_test = (None, None)
        if X is not None:
            X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]

        # 1. Автоматический подбор параметров через auto_arima
        auto_model = auto_arima(
            y_train,
            exogenous=X_train,
            seasonal=True,
            m=self.seasonal_period,
            stepwise=True,
            suppress_warnings=True,
            trace=False,
            error_action="ignore",
            approximation=False,
            max_order=10
        )

        best_order = auto_model.order
        best_seasonal = auto_model.seasonal_order

        # 2. Обучение финальной модели SARIMAX
        best_fit = SARIMAX(
            y_train,
            exog=X_train,
            order=best_order,
            seasonal_order=best_seasonal,
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
            simple_differencing=True
        ).fit(disp=False)

        # 3. Прогноз
        f_log = best_fit.forecast(steps=self.forecast_days, exog=X_test)
        if self.use_log:
            f = np.exp(f_log)
            y_true = np.exp(y_test.values)
        else:
            f = f_log
            y_true = y_test.values

        f.index = pd.bdate_range(start=y.index[-1] + pd.tseries.offsets.BDay(1),
                                 periods=self.forecast_days)

        # 4. Метрики
        y_pred = f.values
        metrics = self.evaluate(y_true, y_pred)

        # 5. График
        plot_buf = self.get_plot(
            self.ticker,
            self.input_df,
            f,
            target_col=TARGET_COL,
            forecast_days=self.forecast_days,
            model_name=self.name
        )

        # 6. Отладочная информация
        print(f"[SARIMAX] order={best_order}, seasonal_order={best_seasonal}, AIC={best_fit.aic:.2f}")

        return self.name, f, metrics, plot_buf
# class TS_SARIMAX(TSModel):
#     def __init__(self, ticker, input_df):
#         self.ticker = ticker
#         self.input_df = input_df.copy()
#         self.name = "sarimax"
#         self.forecast_days = 30
#
#     def prepare_data(self):
#         return self.input_df["Close"]
#
#     def get_prediction_and_metrics(self):
#         series = self.input_df["Close"].asfreq("B").ffill().astype(float)
#         y_log = np.log(series)
#
#         train_size = len(y_log) - self.forecast_days
#         y_train = y_log.iloc[:train_size]
#         y_test = y_log.iloc[train_size:]
#
#         best_aic = np.inf
#         best_fit = None
#         best_order = None
#         best_seasonal = None
#
#         for p in range(0, 3):
#             for d in range(0, 2):
#                 for q in range(0, 3):
#                     for P in range(0, 2):
#                         for D in range(0, 2):
#                             for Q in range(0, 2):
#                                 try:
#                                     m = SARIMAX(
#                                         y_train,
#                                         order=(p, d, q),
#                                         seasonal_order=(P, D, Q, 21),  # недельная сезонность (торговые дни)
#                                         trend="c",
#                                         enforce_stationarity=False,
#                                         enforce_invertibility=False
#                                     ).fit(disp=False)
#                                     if m.aic < best_aic:
#                                         best_aic, best_fit = m.aic, m
#                                         best_order, best_seasonal = (p, d, q), (P, D, Q, 5)
#                                 except Exception:
#                                     pass
#
#         if best_fit is None:
#             best_fit = SARIMAX(
#                 y_train, order=(1, 1, 0), seasonal_order=(0, 1, 1, 5), trend="c",
#                 enforce_stationarity=False, enforce_invertibility=False
#             ).fit(disp=False)
#
#         # прогноз в лог-пространстве → обратно в цены
#         f_log = best_fit.forecast(steps=self.forecast_days)
#         f = np.exp(f_log)
#         f.index = pd.bdate_range(start=series.index[-1] + pd.tseries.offsets.BDay(1),
#                                  periods=self.forecast_days)
#
#         # метрики считаем в исходных ценах
#         y_true = np.exp(y_test.values)
#         y_pred = f.values
#         metrics = self.evaluate(y_true, y_pred)
#
#         plot_buf = self.get_plot(self.ticker, self.input_df, f,
#                                  target_col=TARGET_COL,
#                                  forecast_days=self.forecast_days,
#                                  model_name=self.name)
#         return self.name, f, metrics, plot_buf


# Dataset для LSTM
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


# Архитектура модели
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out


# TS_LSTM в общем шаблоне
class TS_LSTM(TSModel):
    def __init__(self, ticker, input_df):
        self.ticker = ticker
        self.input_df = input_df.copy()
        self.name = "lstm"
        self.forecast_days = 30
        self.seq_len = 30
        self.epochs = 25
        self.batch_size = 32
        self.lr = 1e-3
        self.patience = 3
        self.hidden_size = 64
        self.num_layers = 1

    def prepare_data(self):
        return self.input_df[TARGET_COL]

    def get_prediction_and_metrics(self):
        """Обучает LSTM, делает прогноз и возвращает график"""
        series = self.input_df[TARGET_COL].asfreq("B").ffill().astype(float)
        series_log = np.log(series)

        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(series_log.values.reshape(-1, 1)).flatten()

        # Разделение train/test
        split_idx = int(len(scaled) * 0.8)
        train_data = scaled[:split_idx]
        test_data = scaled[split_idx - self.seq_len:]

        train_ds = LSTMDataset(train_data, self.seq_len)
        test_ds = LSTMDataset(test_data, self.seq_len)

        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=self.batch_size, shuffle=False)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = LSTMModel(input_size=1, hidden_size=self.hidden_size, num_layers=self.num_layers).to(device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

        # Обучение с early stopping
        best_val_loss = np.inf
        no_improve = 0
        for epoch in range(self.epochs):
            model.train()
            total_loss = 0
            for X, y in train_loader:
                X, y = X.to(device), y.to(device)
                optimizer.zero_grad()
                pred = model(X)
                loss = criterion(pred, y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            train_loss = total_loss / len(train_loader)

            # Валидация
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for X, y in test_loader:
                    X, y = X.to(device), y.to(device)
                    pred = model(X)
                    val_loss += criterion(pred, y).item()
            val_loss /= len(test_loader)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= self.patience:
                print(f"[Early stopping] Epoch {epoch + 1}, val_loss={val_loss:.6f}")
                break

        # Прогноз N дней вперёд
        scaled_last = scaled[-self.seq_len:].tolist()
        preds_scaled = []
        model.eval()
        for _ in range(self.forecast_days):
            seq = torch.tensor(scaled_last[-self.seq_len:], dtype=torch.float32).view(1, self.seq_len, 1).to(device)
            with torch.no_grad():
                pred_scaled = model(seq).cpu().numpy().flatten()[0]
            preds_scaled.append(pred_scaled)
            scaled_last.append(pred_scaled)

        forecast_log = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).ravel()
        forecast = np.exp(forecast_log)
        future_dates = pd.date_range(
            start=series.index[-1] + pd.Timedelta(days=1),
            periods=self.forecast_days
        )
        forecast_series = pd.Series(forecast, index=future_dates, name="Forecast")

        # Вычисление метрик на тесте
        model.eval()
        preds_scaled_test, reals_scaled_test = [], []
        with torch.no_grad():
            for X, y in test_loader:
                X, y = X.to(device), y.to(device)
                preds = model(X).cpu().numpy().flatten()
                reals = y.cpu().numpy().flatten()
                preds_scaled_test.extend(preds)
                reals_scaled_test.extend(reals)
        y_true_log = scaler.inverse_transform(np.array(reals_scaled_test).reshape(-1, 1)).ravel()
        y_pred_log = scaler.inverse_transform(np.array(preds_scaled_test).reshape(-1, 1)).ravel()
        y_true = np.exp(y_true_log)
        y_pred = np.exp(y_pred_log)
        metrics = self.evaluate(y_true, y_pred)

        # График
        plot_buf = self.get_plot(
            self.ticker,
            self.input_df,
            forecast_series,
            target_col=TARGET_COL,
            forecast_days=self.forecast_days,
            model_name=self.name
        )

        return self.name, forecast_series, metrics, plot_buf

# Класс выполняет работу по обучению предсказанию и предоставлению отчёта
class Reporter:
    def __init__(self, ticker_name):
        self.ticker_name = ticker_name

    def is_valid_ticker(self) -> bool:
        try:
            data = yf.Ticker(self.ticker_name).history(period="1d")
            return not data.empty
        except Exception:
            return False

    def download_2y_data(self):
        if not self.is_valid_ticker():
            raise Exception(f"Неизвестный тикер: {self.ticker_name}")
        data = yf.download(self.ticker_name, period="2y", interval="1d")
        data.columns = data.columns.get_level_values(0)
        data.dropna(inplace=True)
        data = data.asfreq("B").ffill()
        return data

    def analyze_forecast(self, series, forecast):
        last_price = float(series.iloc[-1])
        forecast_end = float(forecast.iloc[-1])
        change_pct = (forecast_end - last_price) / last_price * 100
        print(f"\nТекущая цена: {last_price:.2f}")
        print(f"Прогноз через 30 дней: {forecast_end:.2f}")
        print(f"Изменение: {change_pct:+.2f}%")
        return change_pct

    def find_trade_points(self, forecast, window: int = 5):
        """Определяет дни покупки/продажи по локальным экстремумам и изменениям"""
        arr = forecast.values
        idx_max = argrelextrema(arr, np.greater, order=window)[0]
        idx_min = argrelextrema(arr, np.less, order=window)[0]

        max_dates = forecast.index[idx_max]
        min_dates = forecast.index[idx_min]

        print("\nИнвестиционные рекомендации:")
        if len(min_dates) == 0 and len(max_dates) == 0:
            # fallback — чтобы симулятор дал ненулевую прибыль/убыток
            if forecast.iloc[-1] > forecast.iloc[0]:
                print("Рекомендуется покупать (рост тренда).")
            else:
                print("Рекомендуется продавать (падение тренда).")
            return [forecast.index[0]], [forecast.index[-1]]

        print(f"Покупать (минимумы): {', '.join(d.strftime('%Y-%m-%d') for d in min_dates)}")
        print(f"Продавать (максимумы): {', '.join(d.strftime('%Y-%m-%d') for d in max_dates)}")
        return list(min_dates), list(max_dates)

    def calculate_profit(self, forecast, buy_dates, sell_dates, start_money=300):
        balance, shares = start_money, 0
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

    def choose_best_model(self, results, weights=None, lower_is_better=None):
        """
        results: dict[model_name -> {"rmse": ..., "mape": ..., "mae": ..., "r2": ...}]
        Возвращает: (best_model_name, scores_dict)
        """
        # по умолчанию учитываем 4 метрики
        weights = weights or {"rmse": 0.40, "mape": 0.30, "mae": 0.20, "r2": 0.10}
        lower_is_better = lower_is_better or {"rmse": True, "mape": True, "mae": True, "r2": False}

        # min/max для нормировки по каждой метрике
        mins = {m: min(results[n][m] for n in results) for m in weights}
        maxs = {m: max(results[n][m] for n in results) for m in weights}

        def norm(m, v):
            rng = maxs[m] - mins[m]
            if rng == 0:
                return 0.5
            if lower_is_better[m]:
                return (v - mins[m]) / rng
            else:
                return (maxs[m] - v) / rng

        # композитный скор (меньше — лучше)
        scores = {
            name: sum(weights[m] * norm(m, metrics[m]) for m in weights)
            for name, metrics in results.items()
        }

        # выбор + tiebreak по RMSE, затем MAPE
        best_model_name = min(
            scores.keys(),
            key=lambda k: (scores[k], results[k]["rmse"], results[k]["mape"])
        )

        # логирование (по желанию можно закомментировать)
        print("\nМетрики моделей:")
        for name, m in results.items():
            # печатаем все ключевые метрики, чтобы не зависеть от порядка
            line = [f"{k.upper()}={m[k]:.6g}" for k in ("rmse", "mape", "mae", "r2") if k in m]
            print(f"{name:12s} " + "  ".join(line) + f"  | SCORE={scores[name]:.6f}")
        print(f"\nЛучшая модель: {best_model_name}")

        return best_model_name, scores

    def report(self, start_money=300):
        data = self.download_2y_data()

        model_rf = TS_RandomForest(self.ticker_name, data)
        rf_name, rf_forecast, rf_metrics, rf_plot_buf = model_rf.get_prediction_and_metrics()

        model_auto_arima = TS_AUTO_ARIMA(self.ticker_name, data)
        auto_arima_name, auto_arima_forecast, auto_arima_metrics, auto_arima_plot_buf = model_auto_arima.get_prediction_and_metrics()

        model_lstm = TS_LSTM(self.ticker_name, data)
        lstm_name, lstm_forecast, lstm_metrics, lstm_plot_buf = model_lstm.get_prediction_and_metrics()

        # агрегируем метрики
        results = {
            rf_name: rf_metrics,
            auto_arima_name: auto_arima_metrics,
            lstm_name: lstm_metrics
        }

        # выбор лучшей модели по 4 метрикам (с tiebreak)
        best_model_name, scores = self.choose_best_model(results)

        best_forecast = {
            "random_forest": rf_forecast,
            "auto_arima": auto_arima_forecast,
            "lstm": lstm_forecast
        }[best_model_name]

        # анализ прогноза
        change_pct = self.analyze_forecast(data["Close"], best_forecast)
        buy_dates, sell_dates = self.find_trade_points(best_forecast)
        profit, profit_pct, final_balance = self.calculate_profit(best_forecast, buy_dates, sell_dates, start_money)

        plot_buffer = {
            "random_forest": rf_plot_buf,
            "auto_arima": auto_arima_plot_buf,
            "lstm": lstm_plot_buf
        }[best_model_name]

        result = {
            "ticker": self.ticker_name,
            "model": best_model_name,  # для совместимости с bot
            "forecast": best_forecast,
            "change_pct": change_pct,
            "plot_buffer": plot_buffer,  # BytesIO с графиком
            "last_price": float(data["Close"].iloc[-1]),
            "forecast_price": float(best_forecast.iloc[-1]),
            "recommendations": {
                "buy_dates": [d.strftime("%Y-%m-%d") for d in buy_dates],
                "sell_dates": [d.strftime("%Y-%m-%d") for d in sell_dates],
                "profit_usd": profit,
                "profit_pct": profit_pct,
                "final_balance": final_balance,
            },
            # Метрики лучшей модели (верхний регистр — как ожидает логгер)
            "RMSE": float(results[best_model_name]["rmse"]),
            "MAPE": float(results[best_model_name]["mape"]),
            # Метрики всех моделей
            "all_metrics": results,
            "metrics": results[best_model_name],
            # опционально: информация о выборе модели
            "model_selection": {
                "strategy": "weighted_minmax",
                "weights": {"rmse": 0.40, "mape": 0.30, "mae": 0.20, "r2": 0.10},
                "scores": {k: float(v) for k, v in scores.items()}
            }
        }
        return result
