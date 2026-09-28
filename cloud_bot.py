"""Cloud entry point. All knobs come from env vars set by the workflow / repo secrets."""
from dbmtrader.runner import run_from_env

if __name__ == "__main__":
    run_from_env()
