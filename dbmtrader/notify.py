"""Webhook sinks + Discord live-liquidation control (ported from the v6 climate bot, generalised).
Discord: main channel (fills + PnL), log mirror, control panel with reaction buttons.
Slack / generic JSON webhooks are supported as extra write-only sinks (logs/alerts); reaction-based
liquidation needs Discord (a bot token can read reactions; webhooks cannot)."""
import sys, time, threading, urllib.parse
import requests

class WebhookSink:
    """kind: 'discord' (json content), 'slack' (json text) or 'generic' (json {'text':..})."""
    def __init__(self, url, kind="discord"):
        self.url = (url or "").strip(); self.kind = kind; self.enabled = bool(self.url)

    def request(self, method, url, **kw):
        for _ in range(2):
            try:
                r = requests.request(method, url, timeout=10, **kw)
            except Exception as e:
                sys.__stderr__.write(f"[webhook] {method} failed: {e}\n"); return None
            if r.status_code == 429:
                try: wait = float(r.json().get("retry_after", 1.0))
                except Exception: wait = 1.0
                time.sleep(min(wait, 5.0)); continue
            return r
        return None

    def _body(self, text):
        text = text[:1990]
        return {"content": text} if self.kind == "discord" else {"text": text}

    def post(self, text, wait=False):
        if not self.enabled:
            return None
        r = self.request("POST", self.url, params={"wait": "true"} if (wait and self.kind == "discord") else None,
                         json=self._body(text))
        if r is None or r.status_code >= 300:
            if r is not None:
                sys.__stderr__.write(f"[webhook] post -> HTTP {r.status_code} {r.text[:120]}\n")
            return None
        if wait and self.kind == "discord":
            try: return r.json()
            except Exception: return None
        return {"ok": True}

    def edit(self, message_id, text):
        if not self.enabled or not message_id or self.kind != "discord":
            return False
        base = self.url.split("?")[0].rstrip("/")
        r = self.request("PATCH", f"{base}/messages/{message_id}", json={"content": text[:1990]})
        return bool(r is not None and r.status_code < 300)

DiscordWebhook = lambda url: WebhookSink(url, "discord")

class LogStream:
    """Mirror sys.stdout to a webhook in batches inside a code block; console output unchanged."""
    def __init__(self, sink, flush_seconds=4.0, max_chunk=1800):
        self.sink, self.flush_seconds, self.max_chunk = sink, flush_seconds, max_chunk
        self._orig, self._buf, self._lock = sys.stdout, [], threading.Lock()
        self._stop, self._thread, self._started = threading.Event(), None, False

    def start(self):
        if not self.sink.enabled or self._started: return
        self._orig = sys.stdout; sys.stdout = self; self._started = True
        self._thread = threading.Thread(target=self._loop, daemon=True); self._thread.start()

    def stop(self):
        if not self._started: return
        self._stop.set()
        if self._thread: self._thread.join(timeout=10)
        self._drain(); sys.stdout = self._orig; self._started = False

    def write(self, s):
        self._orig.write(s)
        with self._lock: self._buf.append(s)
        return len(s)
    def flush(self): self._orig.flush()
    def __getattr__(self, name): return getattr(self._orig, name)
    def _loop(self):
        while not self._stop.wait(self.flush_seconds): self._drain()
    def _post(self, lines):
        self.sink.post("```\n" + "\n".join(lines).replace("```", "'''") + "\n```")
    def _drain(self):
        with self._lock:
            text = "".join(self._buf); self._buf.clear()
        if not text.strip(): return
        chunk, size = [], 0
        for line in text.splitlines():
            line = line[:500]
            if size + len(line) + 1 > self.max_chunk and chunk:
                self._post(chunk); chunk, size = [], 0
            chunk.append(line); size += len(line) + 1
        if chunk: self._post(chunk)

class LiquidationControl:
    """One Discord message showing run PnL that doubles as buttons (reactions):
       LOSS  -> liquidate, cut the loss     PROFIT -> liquidate, lock the gain
       PAUSE -> while present, no NEW orders are sent (positions kept)"""
    LOSS, PROFIT, PAUSE = "\U0001F6D1", "\U0001F4B0", "\u23F8\uFE0F"
    API = "https://discord.com/api/v10"

    def __init__(self, sink, bot_token=None, allowed_user_ids=None):
        self.sink = sink
        self.bot_token = (bot_token or "").strip()
        self.allowed = {s.strip() for s in (allowed_user_ids or "").split(",") if s.strip()}
        self.message_id = self.channel_id = self._state = None

    @property
    def enabled(self): return self.sink.enabled
    def _h(self): return {"Authorization": f"Bot {self.bot_token}", "User-Agent": "DiscordBot (dbm-trader, 1.0)"}

    def open_panel(self, text):
        msg = self.sink.post(text, wait=True)
        if not msg or "id" not in msg:
            print("  ! [CONTROL] could not create control message - buttons unavailable"); return False
        self.message_id, self.channel_id = msg["id"], msg.get("channel_id")
        if not self.bot_token:
            print("  ! [CONTROL] DISCORD_BOT_TOKEN not set - panel shows PnL but reactions cannot be read"); return True
        for e in (self.LOSS, self.PROFIT, self.PAUSE):
            url = f"{self.API}/channels/{self.channel_id}/messages/{self.message_id}/reactions/{urllib.parse.quote(e)}/@me"
            r = self.sink.request("PUT", url, headers=self._h())
            if r is None or r.status_code >= 300:
                print(f"  ! [CONTROL] bot could not pre-add {e} - add it by hand")
            time.sleep(0.4)
        return True

    def update_panel(self, text): return self.sink.edit(self.message_id, text)

    def _reactors(self, emoji):
        url = f"{self.API}/channels/{self.channel_id}/messages/{self.message_id}/reactions/{urllib.parse.quote(emoji)}"
        r = self.sink.request("GET", url, headers=self._h(), params={"limit": 100})
        if r is None: return None
        if r.status_code != 200:
            st = f"HTTP {r.status_code}"
            if self._state != st: print(f"  ! [CONTROL] cannot read reactions ({st}) - check bot permissions"); self._state = st
            return None
        if self._state != "ok": print("  ok [CONTROL] reaction polling working"); self._state = "ok"
        return [u for u in r.json() if not u.get("bot") and (not self.allowed or str(u.get("id")) in self.allowed)]

    def check(self):
        """-> {'kind': 'loss'|'profit', 'user': name} (liquidate) or {'kind':'pause'} / None. Never raises."""
        if not (self.message_id and self.channel_id and self.bot_token): return None
        try:
            for kind, e in (("loss", self.LOSS), ("profit", self.PROFIT)):
                us = self._reactors(e)
                if us: return {"kind": kind, "user": us[0].get("username") or str(us[0].get("id"))}
            us = self._reactors(self.PAUSE)
            if us: return {"kind": "pause", "user": us[0].get("username") or str(us[0].get("id"))}
        except Exception as ex:
            print(f"  ! [CONTROL] poll error: {ex}")
        return None
