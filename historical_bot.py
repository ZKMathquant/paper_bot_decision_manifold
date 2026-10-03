"""Cloud entry point for historical replay runs. No Alpaca account, no live orders --
safe to run with markets closed."""
from dbmtrader.historical_bot import run_from_env

if __name__ == "__main__":
    run_from_env()
