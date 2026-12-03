import asyncio
import io
import logging
import os

import cv2
import numpy as np
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import (BufferedInputFile, CallbackQuery, FSInputFile, InlineKeyboardButton,
                           InlineKeyboardMarkup, InputMediaDocument, InputMediaPhoto,
                           InputMediaVideo, Message)

import analysis
import db
import morph
import scoring
import video
from analysis import FaceError
from i18n import tr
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


# у админа попытки бесконечные: не проверяются и не списываются
def has_attempts(uid, cost):
    return is_admin(uid) or db.user(uid)["attempts"] >= cost


def spend(uid, cost):
    return True if is_admin(uid) else db.spend(uid, cost)


def attempts_label(uid):
    return "∞" if is_admin(uid) else db.user(uid)["attempts"]


btn = lambda text, data=None, url=None: InlineKeyboardButton(text=text, callback_data=data, url=url)
kb = lambda *rows: InlineKeyboardMarkup(inline_keyboard=[list(r) for r in rows])


# ───────────── язык, подписка, меню, попытки ─────────────
def L(uid):
    return db.get_lang(uid) or "ru"


def tx(uid, key, **kw):
    return tr(L(uid), key, **kw)


def label(uid, k):
    m = scoring.norms()["metrics"][k]
    return m.get("label_en", m["label"]) if L(uid) == "en" else m["label"]


def costs():
    return int(db.get("cost_rate")), int(db.get("cost_morph"))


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
    url = channel_url(db.get("channel"), db.get("channel_url"))
    rows = ([[btn(tx(uid, "b_sub"), url=url)]] if url else []) + [[btn(tx(uid, "b_subbed"), "sub")]]
    await msg.answer(tx(uid, "gate"), reply_markup=InlineKeyboardMarkup(inline_keyboard=rows))
    return False


def mode_buttons(uid):
    return [btn(tx(uid, "b_scan"), "m:scan"), btn(tx(uid, "b_morph"), "m:morph")]


async def send_menu(msg: Message, uid: int):
    cr, cm = costs()
    await msg.answer(tx(uid, "menu", a=attempts_label(uid), cr=cr, cm=cm), parse_mode="HTML",
                     reply_markup=kb(mode_buttons(uid), [btn(tx(uid, "b_tasks"), "tasks")],
                                     [btn(tx(uid, "b_profile"), "profile"), btn(tx(uid, "b_lang"), "lang")]))


async def no_attempts(msg: Message, uid: int, cost: int):
    await msg.answer(tx(uid, "no_attempts", c=cost), reply_markup=kb([btn(tx(uid, "b_tasks_short"), "tasks")]))


async def ask_lang(msg: Message):
    await msg.answer(tr("ru", "lang_prompt"),
                     reply_markup=kb([btn("🇷🇺 Русский", "lang:ru"), btn("🇬🇧 English", "lang:en")]))


@dp.message(Command("start", "help"))
async def start(m: Message):
    uid = m.from_user.id
    if db.get_lang(uid) is None:           # новый пользователь: сначала язык
        return await ask_lang(m)
    if await ensure_access(m, uid):
        await send_menu(m, uid)


@dp.callback_query(F.data == "lang")
async def on_lang_button(c: CallbackQuery):
    await c.answer()
    await ask_lang(c.message)


@dp.callback_query(F.data.startswith("lang:"))
async def on_lang(c: CallbackQuery):
    uid = c.from_user.id
    db.set_lang(uid, c.data.split(":")[1])
    await c.answer(tx(uid, "lang_set"))
    if await ensure_access(c.message, uid):
        await send_menu(c.message, uid)


@dp.callback_query(F.data == "sub")
async def on_sub(c: CallbackQuery):
    uid = c.from_user.id
    if await is_member(uid):
        await c.answer(tx(uid, "sub_ok"))
        await send_menu(c.message, uid)
    else:
        await c.answer(tx(uid, "sub_no"), show_alert=True)


@dp.callback_query(F.data == "profile")
async def on_profile(c: CallbackQuery):
    uid = c.from_user.id
    await c.answer()
    await c.message.answer(tx(uid, "profile", a=attempts_label(uid), u=db.user(uid)["used"]), parse_mode="HTML")


# ───────────── задания ─────────────
@dp.callback_query(F.data == "tasks")
async def on_tasks(c: CallbackQuery):
    uid = c.from_user.id
    await c.answer()
    if not await ensure_access(c.message, uid):
        return
    ts = db.tasks()
    if not ts:
        return await c.message.answer(tx(uid, "tasks_none"))
    rows = [[btn(("✅ " if db.is_done(uid, t["id"]) else "") + f"{t['title']} (+{t['reward']})", f"task:{t['id']}")]
            for t in ts]
    await c.message.answer(tx(uid, "tasks_head"), reply_markup=InlineKeyboardMarkup(inline_keyboard=rows))


@dp.callback_query(F.data.startswith("task:"))
async def on_task(c: CallbackQuery):
    uid, t = c.from_user.id, db.task(int(c.data.split(":")[1]))
    await c.answer()
    if not t:
        return await c.message.answer(tx(uid, "task_gone"))
    if db.is_done(uid, t["id"]):
        return await c.message.answer(tx(uid, "task_done"))
    await c.message.answer(tx(uid, "task_card", title=t["title"], r=t["reward"]), parse_mode="HTML",
                           reply_markup=kb([btn(tx(uid, "b_open"), url=t["url"])], [btn(tx(uid, "b_check"), f"chk:{t['id']}")]))


@dp.callback_query(F.data.startswith("chk:"))
async def on_check(c: CallbackQuery):
    uid, t = c.from_user.id, db.task(int(c.data.split(":")[1]))
    if not t:
        return await c.answer(tx(uid, "task_gone"), show_alert=True)
    if db.is_done(uid, t["id"]):
        return await c.answer(tx(uid, "task_done"), show_alert=True)
    if t["chat"] and not await is_member(uid, t["chat"], strict=True):
        return await c.answer(tx(uid, "task_nosub"), show_alert=True)
    if db.complete(uid, t["id"], t["reward"]):
        await c.answer(tx(uid, "task_ok_alert", r=t["reward"]), show_alert=True)
        await c.message.answer(tx(uid, "task_ok_msg", a=attempts_label(uid)))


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


# ───────────── фото → скан / морф ─────────────
def _decode(raw_img):
    return cv2.imdecode(np.frombuffer(raw_img, np.uint8), cv2.IMREAD_COLOR)


def _cost(md):
    return costs()[1 if md == "morph" else 0]


def sex_keyboard(uid, md):
    return kb([btn(tx(uid, "b_male"), f"go:{md}:male"), btn(tx(uid, "b_female"), f"go:{md}:female")])


@dp.callback_query(F.data.startswith("m:"))
async def on_mode(c: CallbackQuery):
    """Выбор режима (из меню или из кнопок под результатом)."""
    uid, md = c.from_user.id, c.data.split(":")[1]
    await c.answer()
    if not await ensure_access(c.message, uid):
        return
    if not has_attempts(uid, _cost(md)):
        return await no_attempts(c.message, uid, _cost(md))
    mode[uid] = md
    await c.message.answer(tx(uid, "ask_photo_" + md, c=_cost(md)))


async def _receive(m: Message, file_id: str):
    uid = m.from_user.id
    if not await ensure_access(m, uid):
        return
    md = mode.get(uid)
    if md and not has_attempts(uid, _cost(md)):
        return await no_attempts(m, uid, _cost(md))
    buf = io.BytesIO()
    await bot.download(file_id, destination=buf)
    pending[uid] = buf.getvalue()
    if md:
        await m.answer(tx(uid, "sex_prompt"), reply_markup=sex_keyboard(uid, md))
    else:                                   # фото без выбора режима — спрашиваем, что делать
        await m.answer(tx(uid, "ask_action"), reply_markup=kb([
            btn(tx(uid, "b_scan"), "act:scan"), btn(tx(uid, "b_morph"), "act:morph")]))


@dp.callback_query(F.data.startswith("act:"))
async def on_act(c: CallbackQuery):
    uid, md = c.from_user.id, c.data.split(":")[1]
    await c.answer()
    if uid not in pending:
        return await c.message.answer(tx(uid, "send_again"))
    if not has_attempts(uid, _cost(md)):
        return await no_attempts(c.message, uid, _cost(md))
    mode[uid] = md
    await c.message.answer(tx(uid, "sex_prompt"), reply_markup=sex_keyboard(uid, md))


@dp.message(F.photo)
async def on_photo(m: Message):
    await _receive(m, m.photo[-1].file_id)


@dp.message(F.document.mime_type.startswith("image/"))
async def on_doc(m: Message):
    await _receive(m, m.document.file_id)


@dp.callback_query(F.data.startswith("go:"))
async def on_go(c: CallbackQuery):
    _, md, sex = c.data.split(":")
    uid = c.from_user.id
    raw_img = pending.pop(uid, None)
    mode.pop(uid, None)
    await c.answer()
    if raw_img is None:
        return await c.message.answer(tx(uid, "send_again"))
    await (run_morph if md == "morph" else run_scan)(c.message, uid, sex, _decode(raw_img))


def result_keyboard(uid):
    return kb(mode_buttons(uid), [btn(tx(uid, "b_all"), "raw")])


async def run_scan(msg: Message, uid: int, sex: str, img_bgr):
    cost = costs()[0]
    status = await msg.answer(tx(uid, "scanning"))
    try:
        img, P, raw, warns = await asyncio.to_thread(analysis.measure_full, img_bgr)
    except FaceError:
        return await status.edit_text(tx(uid, "no_face"))
    except Exception:
        logging.exception("scan failed")
        return await status.edit_text(tx(uid, "fail"))
    if not spend(uid, cost):
        return await no_attempts(msg, uid, cost)
    res = scoring.rate(raw, sex)
    last[uid] = {"raw": raw, "res": res}
    N = scoring.norms()
    overall = res["composites"]["Overall"]
    head = tx(uid, "res_head", psl=f"{scoring.psl(overall):.1f}", o=round(overall), tier=scoring.tier(overall))

    try:                                    # 10-секундное видео разметки; если не вышло — картинка
        vid = await asyncio.to_thread(video.scan_video, img, P, raw, res, sex)
        await msg.answer_video(BufferedInputFile(vid, "scan.mp4"), caption=head, parse_mode="HTML",
                               supports_streaming=True)
    except Exception:
        logging.exception("scan video failed, fallback to image")
        await msg.answer_photo(BufferedInputFile(analysis.annotate(img, P), "scan.jpg"), caption=head, parse_mode="HTML")
    await status.delete()

    lines = [f"{n:<20}{round(s):>3} {scoring.tier(s)}"
             for n in N["display_order"] if (s := res["composites"].get(n)) is not None]
    singles = sorted(res["singles"].items(), key=lambda kv: kv[1])
    text = "<pre>" + "\n".join(lines) + "</pre>"
    text += "\n💪 " + "; ".join(f"{label(uid, k)} {round(v)}" for k, v in singles[-3:][::-1])
    text += "\n⚠️ " + "; ".join(f"{label(uid, k)} {round(v)}" for k, v in singles[:3])
    if warns:
        text += "\n❗ " + " ".join(tx(uid, "warn_" + w) for w in warns)
    text += "\n" + tx(uid, "left", a=attempts_label(uid)) + "\n" + tx(uid, "disc")
    await msg.answer(text, parse_mode="HTML", reply_markup=result_keyboard(uid))


@dp.callback_query(F.data == "raw")
async def on_raw(c: CallbackQuery):
    uid = c.from_user.id
    await c.answer()
    st = last.get(uid)
    if not st:
        return
    N = scoring.norms()
    rows = [f"{label(uid, k)}: {scoring.fmt_raw(k, v)}"
            + (f" ({round(st['res']['singles'][k])})" if k in st["res"]["singles"] else "")
            for k, v in st["raw"].items() if k in N["metrics"]]
    await c.message.answer("<pre>" + "\n".join(rows) + "</pre>", parse_mode="HTML")


async def run_morph(msg: Message, uid: int, sex: str, img_bgr):
    cost = costs()[1]
    status = await msg.answer(tx(uid, "morph_run"))
    try:
        async with morph_lock:
            r = await asyncio.to_thread(morph.run, img_bgr, sex, 3, 97.0, float(db.get("morph_cap")))
    except FaceError:
        return await status.edit_text(tx(uid, "no_face"))
    except Exception:
        logging.exception("morph failed")
        return await status.edit_text(tx(uid, "fail"))
    if not spend(uid, cost):
        return await no_attempts(msg, uid, cost)
    N = scoring.norms()
    b, a = r["before"], r["after"]
    rows = [f"{n:<20}{round(b[n]):>3} → {round(a[n]):<3}"
            for n in N["display_order"] if b.get(n) is not None and a.get(n) is not None]
    head = tx(uid, "morph_head", p0=f"{scoring.psl(b['Overall']):.1f}", p1=f"{scoring.psl(a['Overall']):.1f}",
              o0=round(b["Overall"]), o1=round(a["Overall"]))
    # видео (оригинал + морф с прозрачностью 0→100→0%) и фото результата
    try:
        vid = await asyncio.to_thread(video.morph_video, r["orig_img"], r["morph_img"], b, a)
        try:
            await msg.answer_media_group([
                InputMediaVideo(media=BufferedInputFile(vid, "morph.mp4"), caption=head, parse_mode="HTML",
                                supports_streaming=True),
                InputMediaPhoto(media=BufferedInputFile(r["jpeg"], "morph.jpg"))])
        except Exception:
            logging.exception("media group failed, sending separately")
            await msg.answer_video(BufferedInputFile(vid, "morph.mp4"), caption=head, parse_mode="HTML",
                                   supports_streaming=True)
            await msg.answer_photo(BufferedInputFile(r["jpeg"], "morph.jpg"))
    except Exception:
        logging.exception("morph video failed, photo only")
        await msg.answer_photo(BufferedInputFile(r["jpeg"], "morph.jpg"), caption=head, parse_mode="HTML")
    await status.delete()
    text = (tx(uid, "rounds", r=" → ".join(str(round(x)) for x in r["history"])) +
            f"\n<pre>{chr(10).join(rows)}</pre>" + tx(uid, "left", a=attempts_label(uid)) + "\n" + tx(uid, "morph_disc"))
    await msg.answer(text, parse_mode="HTML", reply_markup=kb(mode_buttons(uid)))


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
