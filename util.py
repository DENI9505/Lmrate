def parse_addtask(text):
    """/addtask <награда> <@канал|-100id|-> <ссылка> <название...>  ->  (reward, chat, url, title) или None"""
    p = text.split(maxsplit=4)
    if len(p) < 5 or not p[1].isdigit():
        return None
    reward, chat, url, title = int(p[1]), p[2], p[3], p[4].strip()
    if not url.startswith(("http://", "https://", "tg://")) or reward < 1 or not title:
        return None
    return reward, ("" if chat == "-" else chat), url, title


def channel_url(channel, custom=""):
    if custom:
        return custom
    return "https://t.me/" + channel.lstrip("@") if channel.startswith("@") else ""
