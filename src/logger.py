import os
import json
import logging
import numpy as np
from datetime import datetime

# Настройка логирования
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

log_filename = os.path.join(LOG_DIR, f"bot_{datetime.now():%Y%m%d}.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(log_filename, encoding="utf-8"),
        logging.StreamHandler()
    ]
)


def to_float(val, ndigits=4):
    if val is None:
        return None
    if isinstance(val, (np.floating, np.integer)):
        val = val.item()
    try:
        return round(float(val), ndigits)
    except Exception:
        return val

log = logging.getLogger("bot_logger")


def log_prediction(
    user_id: int,
    ticker: str,
    money: float,
    model_name: str,
    metrics: dict,
    profit_usd: float,
    profit_pct: float = None,
    change_pct: float = None,
    log_path: str = os.path.join(LOG_DIR, "predictions.jsonl")
):
    """Пишет лог прогноза в JSONL, включая все метрики из metrics."""
    try:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

        # базовые поля
        record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "user": int(user_id),
            "ticker": str(ticker),
            "money": to_float(money, 2),
            "model": str(model_name),
            "profit_usd": to_float(profit_usd, 4),
            "profit_pct": to_float(profit_pct, 4),
            "change_pct": to_float(change_pct, 4),
        }

        # добавляем все метрики, что есть
        if metrics:
            for k, v in metrics.items():
                record[k.lower()] = to_float(v, 4)

        # запись JSONL
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # формируем человекочитаемый лог
        metric_str = ", ".join(
            f"{k.upper()}={to_float(v, 4)}" for k, v in (metrics or {}).items()
        )
        log.info(
            f"LOGGED JSON user={record['user']}, ticker={record['ticker']}, "
            f"model={record['model']}, {metric_str}, profit={record['profit_usd']}"
        )

    except Exception as e:
        log.error(f"Ошибка при записи JSON-лога прогноза: {e}")

