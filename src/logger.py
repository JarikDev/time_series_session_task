import os
import json
import logging
import numpy as np
from datetime import datetime

# Настройка директорий
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

# Пути к файлам
LOG_PRED_FILE = os.path.join(LOG_DIR, "logs.txt")
LOG_OTHER_FILE = os.path.join(LOG_DIR, "logs_other.txt")


# Логгер для предсказаний (только JSON)
predictions_logger = logging.getLogger("predictions_logger")
predictions_logger.setLevel(logging.INFO)
predictions_logger.propagate = False

pred_handler = logging.FileHandler(LOG_PRED_FILE, encoding="utf-8")
pred_handler.setFormatter(logging.Formatter("%(message)s"))
predictions_logger.addHandler(pred_handler)


# Логгер для всего остального
log = logging.getLogger("other_logger")
log.setLevel(logging.INFO)
log.propagate = False

other_handler = logging.FileHandler(LOG_OTHER_FILE, encoding="utf-8")
other_handler.setFormatter(logging.Formatter(
    "%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S"
))
log.addHandler(other_handler)


def to_float(val, ndigits=4):
    if val is None:
        return None
    if isinstance(val, (np.floating, np.integer)):
        val = val.item()
    try:
        return round(float(val), ndigits)
    except Exception:
        return val


def log_prediction(
    user_id: int,
    ticker: str,
    money: float,
    model_name: str,
    metrics: dict,
    profit_usd: float,
    profit_pct: float = None,
    change_pct: float = None
):
    """Пишет JSON-запись с предсказанием в logs.txt"""
    try:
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

        if metrics:
            for k, v in metrics.items():
                record[k.lower()] = to_float(v, 4)

        predictions_logger.info(json.dumps(record, ensure_ascii=False))
    except Exception as e:
        log.error(f"Ошибка при записи предсказания: {e}", exc_info=True)
