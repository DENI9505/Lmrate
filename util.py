def parse_addtask(text):
    """/addtask <награда> <@канал|-100id|-> [ссылка] <название...>  ->  (reward, chat, url, title) или None
    Для @канала ссылку можно не писать (будет https://t.me/канал). Награда может быть "2" или "+2"."""
    p = text.split(maxsplit=3)
    if len(p) < 4:
        return None
    reward_s, chat, rest = p[1].lstrip("+"), p[2], p[3].strip()
    if not reward_s.isdigit() or int(reward_s) < 1:
        return None
    first, _, tail = rest.partition(" ")
    if first.startswith(("http://", "https://", "tg://")):
        url, title = first, tail.strip()
    elif chat.startswith("@"):
        url, title = "https://t.me/" + chat.lstrip("@"), rest
    else:
        return None
    if not title:
        title = "Выполнить задание"
    return int(reward_s), ("" if chat == "-" else chat), url, title


def channel_url(channel, custom=""):
    if custom:
        return custom
    return "https://t.me/" + channel.lstrip("@") if channel.startswith("@") else ""
