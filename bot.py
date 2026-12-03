import asyncio
import io
import logging
import os

import cv2
import numpy as np
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import (BufferedInputFile, CallbackQuery, FSInputFile, InlineKeyboardButton,
                           InlineKeyboardMarkup, InputMediaDocument, Message)

import db
import morph
import scoring
from analysis import FaceError, measure
from util import channel_url, parse_addtask

logging.basicConfig(level=logging.INFO)
bot = Bot(os.environ["BOT_TOKEN"])
dp = Dispatcher()
ADMIN_ID = int(os.environ.get("ADMIN_ID", "0"))
BACKUP_NAME = "facebot_backup.db"
pending: dict[int, bytes] = {}     # фото только в памяти, на диск не пишем
mode: dict[int, str] = {}          # "morph" после нажатия кнопки Morph
last: dict[int, dict] = {}
morph_lock = asyncio.Semaphore(1)  # morph тяжёлый — по одному
_backup_msg = None                 # id закреплённого сообщения с бэкапом (обновляем его на месте)

is_admin = lambda uid: uid == ADMIN_ID
btn = lambda text, data=None, url=None: InlineKeyboardButton(text=text, callback_data=data, url=url)
kb = lambda *rows: InlineKeyboardMarkup(inline_keyboard=[list(r) for r in rows])


# ───────────── подписка, меню, попытки ─────────────
async def is_member(uid, chat=None, strict=False):
    chat = chat or db.get("channel")
    if not chat:
        return True
    try:
        m = await bot.get_chat_member(chat, uid)
        return m.status in ("member", "administrator", "creator") or (m.status == "restricted" and m.is_member)
    except Exception as e:           # бот не админ в канале / неверное имя
        logging.warning("get_chat_member(%s) failed: %s", chat, e)
        return not strict            # для шлюза — пускаем, для заданий — не начисляем


async def ensure_access(msg: Message, uid: int) -> bool:
    if await is_member(uid):
        return True
    ch = db.get("channel")
    rows = []
    url = channel_url(ch, db.get("channel_url"))
    if url:
        rows.append([btn("📢 Подписаться", url=url)])
    rows.append([btn("✅ Я подписался", "sub")])
    await msg.answer("Чтобы пользоваться ботом, подпишись на наш канал, потом нажми «Я подписался».",
                     reply_markup=InlineKeyboardMarkup(inline_keyboard=rows))
    return False


async def send_menu(msg: Message, uid: int):
    a = db.user(uid)["attempts"]
    await msg.answer(f"Оценка лица: общий балл, PSL и 20 метрик.\n"
                     f"Попыток: <b>{a}</b> (оценка — {db.get('cost_rate')}, morph — {db.get('cost_morph')})\n\n"
                     "Пришли фронтальное фото: лицо прямо, нейтральное выражение, ровный свет, без фильтров.",
                     parse_mode="HTML",
                     reply_markup=kb([btn("🎯 Задания (+попытки)", "tasks")], [btn("👤 Профиль", "profile")]))


async def no_attempts(msg: Message, cost: int):
    await msg.answer(f"Не хватает попыток (нужно {cost}). Выполни задания — получишь ещё.",
                     reply_markup=kb([btn("🎯 Задания", "tasks")]))


@dp.message(Command("start", "help"))
async def start(m: Message):
    db.user(m.from_user.id)
    if await ensure_access(m, m.from_user.id):
        await send_menu(m, m.from_user.id)


@dp.callback_query(F.data == "sub")
async def on_sub(c: CallbackQuery):
    if await is_member(c.from_user.id):
        await c.answer("Подписка есть ✅")
        await send_menu(c.message, c.from_user.id)
    else:
        await c.answer("Подписка не найдена. Подпишись и нажми ещё раз.", show_alert=True)


@dp.callback_query(F.data == "profile")
async def on_profile(c: CallbackQuery):
    u = db.user(c.from_user.id)
    await c.answer()
    await c.message.answer(f"👤 Попыток: <b>{u['attempts']}</b>\nИспользовано: {u['used']}", parse_mode="HTML")


# ───────────── задания ─────────────
@dp.callback_query(F.data == "tasks")
async def on_tasks(c: CallbackQuery):
    uid = c.from_user.id
    await c.answer()
    if not await ensure_access(c.message, uid):
        return
    ts = db.tasks()
    if not ts:
        return await c.message.answer("Заданий пока нет. Загляни позже.")
    rows = [[btn(("✅ " if db.is_done(uid, t["id"]) else "") + f"{t['title']} (+{t['reward']})", f"task:{t['id']}")]
            for t in ts]
    await c.message.answer("🎯 Выполняй задания — получай попытки:", reply_markup=InlineKeyboardMarkup(inline_keyboard=rows))


@dp.callback_query(F.data.startswith("task:"))
async def on_task(c: CallbackQuery):
    t = db.task(int(c.data.split(":")[1]))
    await c.answer()
    if not t:
        return await c.message.answer("Задание больше не доступно.")
    if db.is_done(c.from_user.id, t["id"]):
        return await c.message.answer("Это задание уже выполнено ✅")
    await c.message.answer(f"<b>{t['title']}</b>\nНаграда: +{t['reward']} попыток", parse_mode="HTML",
                           reply_markup=kb([btn("Открыть", url=t["url"])], [btn("✅ Проверить", f"chk:{t['id']}")]))


@dp.callback_query(F.data.startswith("chk:"))
async def on_check(c: CallbackQuery):
    uid, t = c.from_user.id, db.task(int(c.data.split(":")[1]))
    if not t:
        return await c.answer("Задание больше не доступно.", show_alert=True)
    if db.is_done(uid, t["id"]):
        return await c.answer("Уже выполнено ✅", show_alert=True)
    if t["chat"] and not await is_member(uid, t["chat"], strict=True):
        return await c.answer("Не вижу подписку. Выполни задание и нажми ещё раз.", show_alert=True)
    if db.complete(uid, t["id"], t["reward"]):
        await c.answer(f"+{t['reward']} попыток 🎉", show_alert=True)
        await c.message.answer(f"✅ Засчитано! Попыток теперь: {db.user(uid)['attempts']}")


# ───────────── админка ─────────────
async def admin_only(m: Message) -> bool:
    if not is_admin(m.from_user.id):
        return False
    return True


@dp.message(Command("addtask"))
async def addtask(m: Message):
    if not await admin_only(m):
        return
    p = parse_addtask(m.text)
    if not p:
        return await m.answer("Не понял формат. Примеры:\n"
                              "/addtask 2 @канал Подписаться на канал\n"
                              "(подписка проверяется, бот должен быть админом в канале)\n\n"
                              "/addtask 1 - https://ссылка Посмотреть видео\n"
                              "(без проверки, награда по честному слову)\n\n"
                              "Порядок: награда, затем @канал или «-», затем ссылка (для @канала можно не писать), затем название.")
    reward, chat, url, title = p
    tid = db.add_task(title, url, chat, reward)
    await m.answer(f"✅ Задание #{tid} добавлено ({'проверяется' if chat else 'без проверки'}).")


@dp.message(Command("tasks_admin"))
async def tasks_admin(m: Message):
    if not await admin_only(m):
        return
    ts = db.tasks()
    await m.answer("\n".join(f"#{t['id']} +{t['reward']} [{t['chat'] or 'без проверки'}] {t['title']}" for t in ts)
                   or "Заданий нет.")


@dp.message(Command("deltask"))
async def deltask(m: Message):
    if not await admin_only(m):
        return
    a = m.text.split()
    ok = len(a) == 2 and a[1].isdigit() and db.del_task(int(a[1]))
    await m.answer("🗑 Удалено." if ok else "Формат: /deltask <id>")


@dp.message(Command("setchannel"))
async def setchannel(m: Message):
    if not await admin_only(m):
        return
    a = m.text.split()
    if len(a) < 2:
        return await m.answer("Формат: /setchannel <@канал или -100id> [ссылка-приглашение]\n/setchannel -  — отключить обязательную подписку")
    db.set_("channel", "" if a[1] == "-" else a[1])
    db.set_("channel_url", a[2] if len(a) > 2 else "")
    await m.answer("✅ Канал: " + (db.get("channel") or "отключено") + "\nБот должен быть админом в канале, иначе проверка не работает.")


@dp.message(Command("setcost"))
async def setcost(m: Message):
    if not await admin_only(m):
        return
    a = m.text.split()
    if len(a) != 3 or not (a[1].isdigit() and a[2].isdigit()):
        return await m.answer("Формат: /setcost <цена оценки> <цена morph>")
    db.set_("cost_rate", a[1]); db.set_("cost_morph", a[2])
    await m.answer(f"✅ Оценка: {a[1]}, morph: {a[2]}")


@dp.message(Command("setstart"))
async def setstart(m: Message):
    if not await admin_only(m):
        return
    a = m.text.split()
    if len(a) != 2 or not a[1].isdigit():
        return await m.answer("Формат: /setstart <попыток новым пользователям>")
    db.set_("start_attempts", a[1])
    await m.answer("✅ Новым пользователям: " + a[1])


@dp.message(Command("setmorph"))
async def setmorph(m: Message):
    if not await admin_only(m):
        return
    a = m.text.split()
    try:
        v = float(a[1]); assert 0.005 <= v <= 0.1
    except Exception:
        return await m.answer("Формат: /setmorph 0.03  (сила искажения за раунд, 0.005–0.1)")
    db.set_("morph_cap", v)
    await m.answer(f"✅ Сила morph: {v}")


@dp.message(Command("give"))
async def give(m: Message):
    if not await admin_only(m):
        return
    a = m.text.split()
    try:
        uid, n = int(a[1]), int(a[2])
    except Exception:
        return await m.answer("Формат: /give <user_id> <число попыток>")
    db.add_attempts(uid, n)
    await m.answer(f"✅ {uid}: {db.user(uid)['attempts']} попыток")


@dp.message(Command("stats"))
async def stats(m: Message):
    if not await admin_only(m):
        return
    n, used, nt = db.stats()
    await m.answer(f"Пользователей: {n}\nИспользовано попыток: {used}\nАктивных заданий: {nt}\n"
                   f"Канал: {db.get('channel') or 'не задан'}")


@dp.message(Command("backup"))
async def backup_cmd(m: Message):
    if await admin_only(m):
        await do_backup()
        await m.answer("💾 Бэкап отправлен и закреплён.")


@dp.message(Command("reload"))
async def reload_norms(m: Message):
    if not await admin_only(m):
        return
    try:
        scoring.load()
        await m.answer("✅ norms.json перезагружен")
    except Exception as e:
        await m.answer(f"❌ Ошибка в norms.json, остались старые нормы:\n{e}")


# ───────────── фото → рейт / morph ─────────────
async def _receive(m: Message, file_id: str):
    uid = m.from_user.id
    if not await ensure_access(m, uid):
        return
    is_morph = mode.pop(uid, None) == "morph"
    cost = int(db.get("cost_morph" if is_morph else "cost_rate"))
    if db.user(uid)["attempts"] < cost:
        return await no_attempts(m, cost)
    buf = io.BytesIO()
    await bot.download(file_id, destination=buf)
    pending[uid] = buf.getvalue()
    p = "mrph" if is_morph else "sex"
    await m.answer("Пол (влияет на нормы):", reply_markup=kb([btn("Мужчина", f"{p}:male"), btn("Женщина", f"{p}:female")]))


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
    cost = int(db.get("cost_rate"))
    try:
        raw, vis, warns = await asyncio.to_thread(measure, _decode(raw_img))
    except FaceError as e:
        return await c.message.answer(str(e) + " Попытка не списана.")
    if not db.spend(uid, cost):
        return await no_attempts(c.message, cost)
    res = scoring.rate(raw, sex)
    last[uid] = {"raw": raw, "res": res}

    N = scoring.norms()
    overall = res["composites"]["Overall"]
    lines = [f"{n:<20}{round(s):>3} {scoring.tier(s)}"
             for n in N["display_order"] if (s := res["composites"].get(n)) is not None]
    singles = sorted(res["singles"].items(), key=lambda kv: kv[1])
    lab = lambda k: N["metrics"][k]["label"]
    text = (f"⭐ <b>PSL {scoring.psl(overall):.1f}/8 · ОБЩИЙ БАЛЛ {round(overall)}/100 · {scoring.tier(overall)}</b>\n"
            "<pre>" + "\n".join(lines) + "</pre>")
    text += "\n💪 " + "; ".join(f"{lab(k)} {round(v)}" for k, v in singles[-3:][::-1])
    text += "\n⚠️ " + "; ".join(f"{lab(k)} {round(v)}" for k, v in singles[:3])
    if warns:
        text += "\n❗ " + " ".join(warns)
    text += f"\nПопыток осталось: {db.user(uid)['attempts']}"
    text += "\n<i>Эвристики по одному фото, не оценка человека.</i>"
    await c.message.answer_photo(BufferedInputFile(vis, "analysis.jpg"))
    await c.message.answer(text, parse_mode="HTML", reply_markup=kb([btn("Все замеры", "raw")], [btn("🧬 Morph", "morph")]))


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
    await c.message.answer(f"🧬 Morph стоит {db.get('cost_morph')} попыток. Пришли фото (анфас), потом выбери пол.")


@dp.callback_query(F.data.startswith("mrph:"))
async def on_morph(c: CallbackQuery):
    uid, sex = c.from_user.id, c.data.split(":")[1]
    raw_img = pending.pop(uid, None)
    await c.answer()
    if raw_img is None:
        return await c.message.answer("Пришли фото заново.")
    cost = int(db.get("cost_morph"))
    if db.user(uid)["attempts"] < cost:
        return await no_attempts(c.message, cost)
    status = await c.message.answer("🧬 Morph запущен, это займёт до минуты…")
    try:
        async with morph_lock:
            r = await asyncio.to_thread(morph.run, _decode(raw_img), sex, 3, 97.0, float(db.get("morph_cap")))
    except FaceError as e:
        return await status.edit_text(str(e) + " Попытка не списана.")
    except Exception:
        logging.exception("morph failed")
        return await status.edit_text("Morph не получился на этом фото. Попытка не списана.")
    if not db.spend(uid, cost):
        return await no_attempts(c.message, cost)
    N = scoring.norms()
    b, a = r["before"], r["after"]
    rows = [f"{n:<20}{round(b[n]):>3} → {round(a[n]):<3}"
            for n in N["display_order"] if b.get(n) is not None and a.get(n) is not None]
    text = (f"🧬 <b>PSL {scoring.psl(b['Overall']):.1f} → {scoring.psl(a['Overall']):.1f} · "
            f"балл {round(b['Overall'])} → {round(a['Overall'])}/100</b>\n"
            f"Раунды: {' → '.join(str(round(x)) for x in r['history'])}\n"
            f"<pre>{chr(10).join(rows)}</pre>"
            f"Попыток осталось: {db.user(uid)['attempts']}\n"
            "<i>100 по всем пунктам недостижимо: нормы частично противоречат друг другу.</i>")
    await status.delete()
    await c.message.answer_photo(BufferedInputFile(r["jpeg"], "morph.jpg"))
    await c.message.answer(text, parse_mode="HTML")


# ───────────── сохранность базы (Actions стирает диск при перезапуске) ─────────────
async def _find_backup_msg():
    pm = (await bot.get_chat(ADMIN_ID)).pinned_message
    if pm and pm.document and pm.document.file_name == BACKUP_NAME:
        return pm.message_id
    return None


async def do_backup():
    """Снимок базы -> ОДНО закреплённое сообщение у админа. Файл в нём обновляется молча (edit),
    новые сообщения и уведомления о закреплении появляются только при первом бэкапе."""
    global _backup_msg
    try:
        db.snapshot("backup.db")
        media = InputMediaDocument(media=FSInputFile("backup.db", filename=BACKUP_NAME), caption="💾 backup")
        if _backup_msg is None:
            _backup_msg = await _find_backup_msg()
        if _backup_msg:
            try:
                await bot.edit_message_media(media=media, chat_id=ADMIN_ID, message_id=_backup_msg)
                return
            except Exception as e:
                if "not modified" in str(e).lower():
                    return
                logging.warning("edit backup failed, send new: %s", e)
        msg = await bot.send_document(ADMIN_ID, FSInputFile("backup.db", filename=BACKUP_NAME),
                                      caption="💾 backup", disable_notification=True)
        await bot.pin_chat_message(ADMIN_ID, msg.message_id, disable_notification=True)
        _backup_msg = msg.message_id
    except Exception:
        db.dirty = True
        logging.exception("backup failed")


async def backup_loop():
    while True:
        await asyncio.sleep(60)
        if db.dirty:
            await do_backup()


async def restore():
    if os.path.exists(db.PATH):
        return
    try:
        pm = (await bot.get_chat(ADMIN_ID)).pinned_message
        if pm and pm.document and pm.document.file_name == BACKUP_NAME:
            await bot.download(pm.document.file_id, destination=db.PATH)
            logging.info("база восстановлена из закреплённого бэкапа")
    except Exception:
        logging.exception("restore failed")


async def main():
    scoring.load()
    await restore()
    db.init()
    asyncio.create_task(backup_loop())
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())
