"""SQLite: пользователи, попытки, задания, настройки. Файл data.db (путь — переменная DB_PATH).
На GitHub Actions диск стирается при перезапуске, поэтому bot.py делает бэкап базы в Telegram."""
import os
import sqlite3
import threading

PATH = os.environ.get("DB_PATH", "data.db")
DEFAULTS = {"channel": "", "channel_url": "", "start_attempts": "1",
            "cost_rate": "1", "cost_morph": "2", "morph_cap": "0.03"}
_lock = threading.RLock()
_c = None
dirty = False       # были изменения после последнего бэкапа


def init():
    global _c
    _c = sqlite3.connect(PATH, check_same_thread=False)
    _c.row_factory = sqlite3.Row
    _c.executescript("""
    CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, attempts INTEGER NOT NULL, used INTEGER NOT NULL DEFAULT 0);
    CREATE TABLE IF NOT EXISTS tasks(id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, url TEXT, chat TEXT,
                                     reward INTEGER, active INTEGER NOT NULL DEFAULT 1);
    CREATE TABLE IF NOT EXISTS done(user_id INTEGER, task_id INTEGER, PRIMARY KEY(user_id, task_id));
    CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
    """)
    if "lang" not in [r["name"] for r in _c.execute("PRAGMA table_info(users)")]:
        _c.execute("ALTER TABLE users ADD COLUMN lang TEXT")   # миграция старых баз
    _c.commit()


def _w(sql, args=()):
    global dirty
    with _lock:
        cur = _c.execute(sql, args)
        _c.commit()
        dirty = True
        return cur


def _r(sql, args=()):
    with _lock:
        return _c.execute(sql, args).fetchall()


# ---- настройки ----
def get(key):
    r = _r("SELECT value FROM settings WHERE key=?", (key,))
    return r[0]["value"] if r else DEFAULTS[key]


def set_(key, value):
    _w("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
       (key, str(value)))


# ---- пользователи / попытки ----
def user(uid):
    r = _r("SELECT * FROM users WHERE id=?", (uid,))
    if not r:
        _w("INSERT INTO users(id, attempts) VALUES(?,?)", (uid, int(get("start_attempts"))))
        r = _r("SELECT * FROM users WHERE id=?", (uid,))
    return dict(r[0])


def get_lang(uid):
    return user(uid).get("lang")


def set_lang(uid, lang):
    user(uid)
    _w("UPDATE users SET lang=? WHERE id=?", (lang, uid))


def add_attempts(uid, n):
    user(uid)
    _w("UPDATE users SET attempts=attempts+? WHERE id=?", (n, uid))


def spend(uid, n):
    """Атомарно списывает n попыток. False, если не хватает."""
    user(uid)
    cur = _w("UPDATE users SET attempts=attempts-?, used=used+? WHERE id=? AND attempts>=?", (n, n, uid, n))
    return cur.rowcount == 1


# ---- задания ----
def add_task(title, url, chat, reward):
    return _w("INSERT INTO tasks(title,url,chat,reward) VALUES(?,?,?,?)", (title, url, chat, reward)).lastrowid


def del_task(task_id):
    return _w("UPDATE tasks SET active=0 WHERE id=?", (task_id,)).rowcount == 1


def tasks(active_only=True):
    return [dict(r) for r in _r("SELECT * FROM tasks" + (" WHERE active=1" if active_only else "") + " ORDER BY id")]


def task(task_id):
    r = _r("SELECT * FROM tasks WHERE id=? AND active=1", (task_id,))
    return dict(r[0]) if r else None


def is_done(uid, task_id):
    return bool(_r("SELECT 1 FROM done WHERE user_id=? AND task_id=?", (uid, task_id)))


def complete(uid, task_id, reward):
    """Засчитывает задание один раз. True, если начислено сейчас."""
    cur = _w("INSERT OR IGNORE INTO done(user_id,task_id) VALUES(?,?)", (uid, task_id))
    if cur.rowcount == 1:
        add_attempts(uid, reward)
        return True
    return False


def stats():
    r = _r("SELECT COUNT(*) n, COALESCE(SUM(used),0) u FROM users")[0]
    return r["n"], r["u"], len(tasks())


# ---- бэкап ----
def snapshot(path):
    global dirty
    with _lock:
        dst = sqlite3.connect(path)
        _c.backup(dst)
        dst.close()
        dirty = False
