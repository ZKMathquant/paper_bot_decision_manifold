"""Ship the EXACT package that was backtested to a private GitHub repo + Actions workflow.
Files are read from disk (the notebook writes them with %%writefile), so cloud == notebook byte-for-byte."""
import base64, pathlib, time
import requests

REQS = "numpy\npandas\nscipy\nscikit-learn\nstatsmodels\nyfinance\nrequests\nalpaca-py\npytz\nopenpyxl\nmatplotlib\n"
CLOUD_BOT = '''"""Cloud entry point. All knobs come from env vars set by the workflow / repo secrets."""
from dbmtrader.runner import run_from_env

if __name__ == "__main__":
    run_from_env()
'''

HISTORICAL_BOT = '''"""Cloud entry point for historical replay runs. No Alpaca account, no live orders --
safe to run with markets closed."""
from dbmtrader.historical_bot import run_from_env

if __name__ == "__main__":
    run_from_env()
'''

def workflow_yaml(window_hours=5.5, scan_minutes=30, on_end="flatten", max_loss_pct=3.0, take_profit_pct=""):
    return f"""name: DBM paper trader (Alpaca PAPER)

on:
  workflow_dispatch:
    inputs:
      window_hours:
        description: 'Hours to host the bot before it stops (max 5.9; GitHub kills jobs at ~6h)'
        required: false
        default: '{window_hours}'
      scan_minutes:
        description: 'Minutes between rebalance scans'
        required: false
        default: '{scan_minutes}'
      on_end:
        description: 'At window end: flatten (close everything) or hold (keep positions overnight)'
        required: false
        default: '{on_end}'
        type: choice
        options: [flatten, hold]
      max_loss_pct:
        description: 'AUTO-liquidate if run PnL <= -X percent of starting equity (blank = off)'
        required: false
        default: '{max_loss_pct}'
      take_profit_pct:
        description: 'AUTO-liquidate if run PnL >= +X percent (blank = off)'
        required: false
        default: '{take_profit_pct}'
      dry_run:
        description: 'Dry run: compute + log targets but send NO orders'
        required: false
        default: 'false'
        type: choice
        options: ['false', 'true']
  # US cash session is 13:30-20:00 UTC while daylight time is in force (until 1 Nov 2026), 14:30-21:00 UTC after.
  # Example: weekdays 13:35 UTC.  Uncomment to schedule (scheduled runs use the env defaults in config.py):
  # schedule:
  #   - cron: '35 13 * * 1-5'

concurrency:
  group: dbm-trader
  cancel-in-progress: false        # never kill a live window because a new one was queued

permissions:
  contents: write   # the bot commits its own run journal (plots, orders, diversification) back to this repo

jobs:
  trade:
    runs-on: ubuntu-latest
    timeout-minutes: 355
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'
      - run: pip install -r requirements.txt
      - name: Run DBM paper trader
        id: trade
        env:
          ALPACA_API_KEY: ${{{{ secrets.ALPACA_API_KEY }}}}
          ALPACA_SECRET_KEY: ${{{{ secrets.ALPACA_SECRET_KEY }}}}
          DISCORD_WEBHOOK_URL: ${{{{ secrets.DISCORD_WEBHOOK_URL }}}}
          DISCORD_LOG_WEBHOOK_URL: ${{{{ secrets.DISCORD_LOG_WEBHOOK_URL }}}}
          DISCORD_CONTROL_WEBHOOK_URL: ${{{{ secrets.DISCORD_CONTROL_WEBHOOK_URL }}}}
          DISCORD_BOT_TOKEN: ${{{{ secrets.DISCORD_BOT_TOKEN }}}}
          DISCORD_ALLOWED_USER_IDS: ${{{{ secrets.DISCORD_ALLOWED_USER_IDS }}}}
          SLACK_WEBHOOK_URL: ${{{{ secrets.SLACK_WEBHOOK_URL }}}}
          WINDOW_HOURS: ${{{{ github.event.inputs.window_hours }}}}
          SCAN_MINUTES: ${{{{ github.event.inputs.scan_minutes }}}}
          ON_END: ${{{{ github.event.inputs.on_end }}}}
          MAX_LOSS_PCT: ${{{{ github.event.inputs.max_loss_pct }}}}
          TAKE_PROFIT_PCT: ${{{{ github.event.inputs.take_profit_pct }}}}
          DRY_RUN: ${{{{ github.event.inputs.dry_run }}}}
        run: python -u cloud_bot.py
      - name: Commit run journal (plots, orders, diversification, PnL)
        if: always()
        run: |
          if [ -n "$(git status --porcelain runs/ 2>/dev/null)" ]; then
            git config user.name "dbm-trader-bot"
            git config user.email "dbm-trader-bot@users.noreply.github.com"
            git add runs/
            git commit -m "run journal: $(date -u +%Y%m%d-%H%M%S)"
            for i in 1 2 3 4 5; do
              git pull --rebase --autostash origin "${{{{ github.ref_name }}}}" && git push && break
              echo "push attempt $i failed, retrying..."; sleep $((i * 5))
            done
          else
            echo "no runs/ changes to commit"
          fi
"""

def historical_workflow_yaml(mode="daily", window=21):
    return f"""name: DBM historical replay (no live orders, no Alpaca account needed)

on:
  workflow_dispatch:
    inputs:
      mode:
        description: 'daily = one scan per trading day over N trading days (weeks/months). intraday = hourly bars over N hours (a few trading days).'
        required: false
        default: '{mode}'
        type: choice
        options: [daily, intraday]
      window:
        description: "daily mode: number of trading days to replay. intraday mode: number of hours. Each run auto-advances through history (wraps around once exhausted) so repeats don't replay the same slice."
        required: false
        default: '{window}'
  # Safe to schedule any time, including markets closed -- this never sends a live order.
  # schedule:
  #   - cron: '0 3 * * *'

concurrency:
  group: dbm-historical
  cancel-in-progress: false

permissions:
  contents: write

jobs:
  replay:
    runs-on: ubuntu-latest
    timeout-minutes: 55
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'
      - run: pip install -r requirements.txt
      - name: Run historical replay
        env:
          MODE: ${{{{ github.event.inputs.mode }}}}
          WINDOW: ${{{{ github.event.inputs.window }}}}
          DISCORD_WEBHOOK_URL: ${{{{ secrets.DISCORD_WEBHOOK_URL }}}}
          DISCORD_LOG_WEBHOOK_URL: ${{{{ secrets.DISCORD_LOG_WEBHOOK_URL }}}}
        run: python -u historical_bot.py
      - name: Commit run journal (plots, orders, diversification, analysis)
        if: always()
        run: |
          if [ -n "$(git status --porcelain runs/ 2>/dev/null)" ]; then
            git config user.name "dbm-trader-bot"
            git config user.email "dbm-trader-bot@users.noreply.github.com"
            git add runs/
            git commit -m "historical run journal: $(date -u +%Y%m%d-%H%M%S)"
            for i in 1 2 3 4 5; do
              git pull --rebase --autostash origin "${{{{ github.ref_name }}}}" && git push && break
              echo "push attempt $i failed, retrying..."; sleep $((i * 5))
            done
          else
            echo "no runs/ changes to commit"
          fi
"""


def collect_files(pkg_dir="dbmtrader", hist_mode="daily", hist_window=21, **wf):
    files = {}
    for p in sorted(pathlib.Path(pkg_dir).glob("*.py")):
        files[f"dbmtrader/{p.name}"] = p.read_text()
    files["cloud_bot.py"] = CLOUD_BOT
    files["historical_bot.py"] = HISTORICAL_BOT
    files["requirements.txt"] = REQS
    files[".github/workflows/trade.yml"] = workflow_yaml(**wf)
    files[".github/workflows/historical.yml"] = historical_workflow_yaml(hist_mode, hist_window)
    return files

def push_to_github(user, repo, token, files, trigger_inputs=None, private=True, log=print):
    H = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    api = f"https://api.github.com/repos/{user}/{repo}"
    r = requests.get(api, headers=H)
    if r.status_code == 404:
        log(f"  repo {user}/{repo} not found -> creating ({'private' if private else 'public'})")
        c = requests.post("https://api.github.com/user/repos", headers=H,
                          json={"name": repo, "private": private, "auto_init": True})
        if c.status_code >= 300:
            log(f"  x could not create repo: {c.status_code} {c.text[:200]}"); return False
        time.sleep(2)
    elif r.status_code >= 300:
        log(f"  x cannot access repo: {r.status_code} {r.text[:200]}"); return False
    ok_all = True
    for path, content in files.items():
        url = f"{api}/contents/{path}"
        cur = requests.get(url, headers=H)
        payload = {"message": f"deploy {path}", "content": base64.b64encode(content.encode()).decode()}
        if cur.status_code == 200:
            payload["sha"] = cur.json().get("sha")
        put = requests.put(url, headers=H, json=payload)
        ok = put.status_code in (200, 201); ok_all &= ok
        log(f"  {'ok' if ok else 'x '} {path}" + ("" if ok else f" ({put.status_code} {put.text[:120]})"))
    if ok_all and trigger_inputs is not None:
        branch = requests.get(api, headers=H).json().get("default_branch", "main")
        for _ in range(4):                                   # workflow needs a moment to register
            t = requests.post(f"{api}/actions/workflows/trade.yml/dispatches", headers=H,
                              json={"ref": branch, "inputs": {k: str(v) for k, v in trigger_inputs.items()}})
            if t.status_code in (201, 204):
                log(f"  run started -> https://github.com/{user}/{repo}/actions"); return True
            time.sleep(4)
        log(f"  ! files pushed but auto-trigger failed ({t.status_code}): start it from the Actions tab")
    return ok_all


def push_and_dispatch(user, repo, token, files, workflow, trigger_inputs, private=True, log=print):
    """Push `files` (create-or-update each one, same as push_to_github) and only THEN trigger
    `workflow`. This is the single path every "launch" cell in the notebook uses, so a cloud run
    is never started against stale code -- whatever is currently written to disk (by the
    %%writefile cells, reflecting any edits made earlier in this notebook) is what actually runs.
    Just calling dispatch() on its own only starts a run on whatever code the repo ALREADY has."""
    ok = push_to_github(user, repo, token, files, trigger_inputs=None, private=private, log=log)
    if not ok:
        log("  x push failed -- NOT dispatching a run, to avoid running stale/partial code")
        return False
    return dispatch(user, repo, token, trigger_inputs, log=log, workflow=workflow)


def dispatch(user, repo, token, inputs, log=print, workflow="trade.yml"):
    """Start a NEW workflow run with the given inputs (what the 'Run workflow' button does).
    GitHub's 'Re-run' button cannot change inputs, this can. workflow: "trade.yml" (live paper
    trading) or "historical.yml" (historical replay, no broker account needed)."""
    H = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    api = f"https://api.github.com/repos/{user}/{repo}"
    branch = requests.get(api, headers=H).json().get("default_branch", "main")
    r = requests.post(f"{api}/actions/workflows/{workflow}/dispatches", headers=H,
                      json={"ref": branch, "inputs": {k: str(v) for k, v in inputs.items()}})
    ok = r.status_code in (201, 204)
    log(f"  {'run started -> https://github.com/%s/%s/actions' % (user, repo) if ok else 'x dispatch failed %s %s' % (r.status_code, r.text[:200])}")
    return ok
