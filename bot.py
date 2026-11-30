import asyncio
import io
import logging
import os

import cv2
import numpy as np
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import (BufferedInputFile, CallbackQuery, InlineKeyboardButton,
                           InlineKeyboardMarkup, Message)

import morph
import scoring
from analysis import FaceError, measure

logging.basicConfig(level=logging.INFO)
bot = Bot(os.environ["BOT_TOKEN"])
dp = Dispatcher()
ADMIN_ID = int(os.environ.get("ADMIN_ID", "0"))
pending: dict[int, bytes] = {}     # фото только в памяти, на диск не пишем
mode: dict[int, str] = {}          # "morph" после нажатия кнопки Morph
last: dict[int, dict] = {}
morph_lock = asyncio.Semaphore(1)  # morph тяжёлый — по одному


@dp.message(Command("start", "help"))
async def start(m: Message):
    await m.answer("Пришли фронтальное фото: лицо прямо, нейтральное выражение, ровный свет, "
                   "без фильтров и очков. Получишь общий балл + 20 метрик. "
                   "Кнопка 🧬 Morph под результатом доводит лицо до «идеала».")


@dp.message(Command("reload"))
async def reload_norms(m: Message):
    if m.from_user.id != ADMIN_ID:
        return
    try:
        scoring.load()
        await m.answer("✅ norms.json перезагружен")
    except Exception as e:
        await m.answer(f"❌ Ошибка в norms.json, остались старые нормы:\n{e}")


async def _receive(m: Message, file_id: str):
    buf = io.BytesIO()
    await bot.download(file_id, destination=buf)
    pending[m.from_user.id] = buf.getvalue()
    prefix = "mrph" if mode.pop(m.from_user.id, None) == "morph" else "sex"
    kb = InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text="Мужчина", callback_data=f"{prefix}:male"),
        InlineKeyboardButton(text="Женщина", callback_data=f"{prefix}:female")]])
    await m.answer("Пол (влияет на нормы):", reply_markup=kb)


@dp.message(F.photo)
async def on_photo(m: Message):
    await _receive(m, m.photo[-1].file_id)


@dp.message(F.document.mime_type.startswith("image/"))
async def on_doc(m: Message):
    await _receive(m, m.document.file_id)


def _decode(raw_img):
    return cv2.imdecode(np.frombuffer(raw_img, np.uint8), cv2.IMREAD_COLOR)


@dp.callback_query(F.data.startswith("sex:"))
async def on_sex(c: CallbackQuery):
    uid, sex = c.from_user.id, c.data.split(":")[1]
    raw_img = pending.pop(uid, None)
    await c.answer()
    if raw_img is None:
        return await c.message.answer("Пришли фото заново.")
    try:
        raw, vis, warns = await asyncio.to_thread(measure, _decode(raw_img))
    except FaceError as e:
        return await c.message.answer(str(e))
    res = scoring.rate(raw, sex)
    last[uid] = {"raw": raw, "res": res}

    N = scoring.norms()
    overall = res["composites"]["Overall"]
    lines = [f"{n:<20}{round(s):>3} {scoring.tier(s)}"
             for n in N["display_order"] if (s := res["composites"].get(n)) is not None]
    singles = sorted(res["singles"].items(), key=lambda kv: kv[1])
    lab = lambda k: N["metrics"][k]["label"]
    text = f"⭐ <b>ОБЩИЙ БАЛЛ: {round(overall)}/100 · {scoring.tier(overall)}</b>\n"
    text += "<pre>" + "\n".join(lines) + "</pre>"
    text += "\n💪 " + "; ".join(f"{lab(k)} {round(v)}" for k, v in singles[-3:][::-1])
    text += "\n⚠️ " + "; ".join(f"{lab(k)} {round(v)}" for k, v in singles[:3])
    if warns:
        text += "\n❗ " + " ".join(warns)
    text += "\n<i>Эвристики по одному фото, не оценка человека.</i>"
    kb = InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="Все замеры", callback_data="raw")],
        [InlineKeyboardButton(text="🧬 Morph", callback_data="morph")]])
    await c.message.answer_photo(BufferedInputFile(vis, "analysis.jpg"))
    await c.message.answer(text, parse_mode="HTML", reply_markup=kb)


@dp.callback_query(F.data == "raw")
async def on_raw(c: CallbackQuery):
    await c.answer()
    st = last.get(c.from_user.id)
    if not st:
        return
    N = scoring.norms()
    rows = [f"{N['metrics'][k]['label']}: {scoring.fmt_raw(k, v)}"
            + (f" ({round(st['res']['singles'][k])})" if k in st["res"]["singles"] else "")
            for k, v in st["raw"].items() if k in N["metrics"]]
    await c.message.answer("<pre>" + "\n".join(rows) + "</pre>", parse_mode="HTML")


@dp.callback_query(F.data == "morph")
async def on_morph_button(c: CallbackQuery):
    mode[c.from_user.id] = "morph"
    await c.answer()
    await c.message.answer("🧬 Morph: пришли фото (фронтально, как для рейта), потом выбери пол. "
                           "Я буду искажать лицо, пока метрики не дойдут до максимума.")


@dp.callback_query(F.data.startswith("mrph:"))
async def on_morph(c: CallbackQuery):
    uid, sex = c.from_user.id, c.data.split(":")[1]
    raw_img = pending.pop(uid, None)
    await c.answer()
    if raw_img is None:
        return await c.message.answer("Пришли фото заново.")
    status = await c.message.answer("🧬 Morph запущен, это займёт до минуты…")
    try:
        async with morph_lock:
            r = await asyncio.to_thread(morph.run, _decode(raw_img), sex)
    except FaceError as e:
        return await status.edit_text(str(e))
    except Exception:
        logging.exception("morph failed")
        return await status.edit_text("Morph не получился на этом фото. Попробуй другое, анфас.")
    N = scoring.norms()
    b, a = r["before"], r["after"]
    rows = [f"{n:<20}{round(b[n]):>3} → {round(a[n]):<3}"
            for n in N["display_order"] if b.get(n) is not None and a.get(n) is not None]
    text = (f"🧬 <b>ОБЩИЙ БАЛЛ: {round(b['Overall'])} → {round(a['Overall'])}/100 · "
            f"{scoring.tier(a['Overall'])}</b>\n"
            f"Раунды: {' → '.join(str(round(x)) for x in r['history'])}\n"
            f"<pre>{chr(10).join(rows)}</pre>"
            "<i>100 по всем пунктам недостижимо: нормы частично противоречат друг другу "
            "(например, Dimorphism и Neoteny), а глубину (Convexity) и кожу 2D-морф не меняет. "
            "Бот выжимает максимум.</i>")
    await status.delete()
    await c.message.answer_photo(BufferedInputFile(r["jpeg"], "morph.jpg"))
    await c.message.answer(text, parse_mode="HTML")


async def main():
    scoring.load()
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())
