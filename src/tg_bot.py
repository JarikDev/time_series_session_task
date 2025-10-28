import asyncio
import os

from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram.types import BufferedInputFile
from src.models import Reporter
import time
import utils
from logger import log, log_prediction

# читаем токен из переменной окружения
BOT_TOKEN = os.getenv("BOT_TOKEN")

if not BOT_TOKEN:
    raise RuntimeError("Ошибка: переменная окружения BOT_TOKEN не установлена.")


async def cmd_start(message: types.Message):
    log.info(f"Пользователь {message.from_user.id} вызвал /start")
    await message.answer('''Бот запущен. Попробуйте:
    /hello
    /stock AAPL
    /predict AAPL 500''')


# Команда /stock <тикер>
async def cmd_stock(message: types.Message):
    log.info(f"Пользователь {message.from_user.id} вызвал /stock")
    parts = message.text.split(maxsplit=1)

    # Если параметр не указан
    if len(parts) < 2:
        await message.answer("Укажи тикер, например:\n/stock AAPL")
        return

    ticker_name = parts[1].upper()
    stock_price_msg = utils.get_current_stock(ticker_name)

    await message.answer(stock_price_msg)


from html import escape

# Команда /predict <тикер> <деньги>
async def cmd_predict(message: types.Message):
    start = time.time()
    log.info(f"Пользователь {message.from_user.id} вызвал /predict")
    try:
        parts = message.text.split()
        if len(parts) < 3:
            await message.answer("Укажи тикер и сумму, например:\n/predict AAPL 300")
            return

        ticker_name = parts[1].upper()
        money = float(parts[2])

        reporter = Reporter(ticker_name)
        res = reporter.report(start_money=money)

        # логирование
        log_prediction(
            user_id=message.from_user.id,
            ticker=ticker_name,
            money=money,
            model_name=res["model"],
            metrics=res.get("metrics", {}),
            profit_usd=res["recommendations"]["profit_usd"],
            profit_pct=res["recommendations"]["profit_pct"],
            change_pct=res["change_pct"]
        )

        # форматирование метрик (сохраняем моноширинность через <pre>)
        am = res["all_metrics"]
        metrics_lines = []
        for name, m in am.items():
            metrics_lines.append(
                f"{name.upper():12s}  "
                f"RMSE={m['rmse']:.4f}  "
                f"MAPE={m['mape']:.2f}%  "
                f"MAE={m['mae']:.4f}  "
                f"R2={m['r2']:.4f}"
            )
        metrics_block = "\n".join(metrics_lines)

        rec = res["recommendations"]
        end = time.time()

        # HTML-версия с ЖИРНЫМИ ЗАГОЛОВКАМИ КАПСОМ
        summary = (
            f"<b>ПРОГНОЗ ДЛЯ {escape(res['ticker'])}</b>\n\n"
            f"<b>МЕТРИКИ МОДЕЛЕЙ:</b>\n"
            f"<pre>{escape(metrics_block)}</pre>\n"
            f"<b>ЛУЧШАЯ МОДЕЛЬ:</b> {escape(res['model'])}\n\n"
            f"<b>ТЕКУЩАЯ ЦЕНА:</b> {res['last_price']:.2f}\n"
            f"<b>ПРОГНОЗ ЧЕРЕЗ 30 ДНЕЙ:</b> {res['forecast_price']:.2f}\n"
            f"<b>ИЗМЕНЕНИЕ:</b> {res['change_pct']:+.2f}%\n\n"
            f"<b>ИНВЕСТИЦИОННЫЕ РЕКОМЕНДАЦИИ:</b>\n"
            f"Покупки: {escape(', '.join(rec['buy_dates'])) if rec['buy_dates'] else '—'}\n"
            f"Продажи: {escape(', '.join(rec['sell_dates'])) if rec['sell_dates'] else '—'}\n\n"
            f"<b>РЕЗУЛЬТАТ:</b>\n"
            f"Прибыль: {rec['profit_usd']:+.2f} USD ({rec['profit_pct']:+.2f}%)\n"
            f"Итоговый баланс: {rec['final_balance']:.2f} USD\n\n"
            f"<b>ВРЕМЯ ВЫПОЛНЕНИЯ:</b> {end - start:.2f} секунд"
        )

        # отправляем как HTML
        await message.answer(summary, parse_mode="HTML")

        # график (подпись тоже HTML)
        if res.get("plot_buffer"):
            photo = BufferedInputFile(
                res["plot_buffer"].getvalue(), filename=f"{ticker_name}_forecast.png"
            )
            await message.answer_photo(
                photo,
                caption=f"<b>Прогноз {escape(ticker_name)}</b> ({escape(res['model'].upper())})",
                parse_mode="HTML"
            )

        log.info(
            f"user={message.from_user.id} | ticker={ticker_name} | money={money:.2f} | "
            f"model={res['model']} | profit={rec['profit_usd']:.2f} | Δ={res['change_pct']:+.2f}%"
        )

    except Exception as e:
        log.exception(f"Ошибка при /predict: {e}")
        await message.answer("Произошла ошибка при выполнении прогноза")


async def cmd_hello(message: types.Message):
    log.info(f"Пользователь {message.from_user.id} вызвал /hello")
    await message.answer("Iaroslav Gtn`s mifi ml time series session task bot says - Hello !!!")


# Обработка неизвестных команд
async def cmd_unknown_command(message: types.Message):
    log.info(f"Неизвестная команда: {message.text}")
    await message.answer(f"Я не знаю такую команду: {message.text}")


async def main():
    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()

    # на всякий случай очищаем старые апдейты и отключаем webhook
    await bot.delete_webhook(drop_pending_updates=True)

    dp.message.register(cmd_start, Command("start"))
    dp.message.register(cmd_hello, Command("hello"))
    dp.message.register(cmd_stock, Command("stock"))
    dp.message.register(cmd_predict, Command("predict"))
    dp.message.register(cmd_unknown_command)

    print("Бот запущен (polling). Полезных прогнозов!")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
