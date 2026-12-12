"""Local Windows launcher for the final rounds only."""
from pathlib import Path
import msvcrt
import os
import sys
import time
import traceback

import bot
from config import SERVERS, BotConfig


def main():
    source = Path(os.environ.get("DATS_ENV_FILE") or Path(__file__).with_name(".env"))
    if not os.environ.get("DATS_TOKEN") and source.is_file():
        for line in source.read_text(encoding="utf-8-sig").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "DATS_TOKEN" and value.strip():
                os.environ["DATS_TOKEN"] = value.strip()
                break
    SERVERS["prod"] = "https://games.datsteam.dev"
    cfg = BotConfig.from_env("prod")
    if sys.argv[1:] == ["--check"]:
        bot.SquadBrain("heist")
        bot.RateLimitedAPI(cfg).close()
        print("Offline check OK: heist, PROD, token loaded. No requests sent.")
        return
    cfg.log_dir.mkdir(exist_ok=True, parents=True)
    with (cfg.log_dir / "final.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Another instance of START_FINAL is already running.")
        sys.argv = ["bot.py", "--env", "prod", "--mode", "heist", "--port", "8765"]
        while True:
            try:
                bot.main()
                return
            except Exception:
                traceback.print_exc()
                print("Restarting PROD in 3 seconds. Ctrl+C to stop.")
                time.sleep(3)


if __name__ == "__main__":
    main()
