import threading
import time

from diplobot.bot import DiploBot, run_bots
from diplobot.config import BotConfig, Config


class SlowBot(DiploBot):
    """Plays two games per poll, each taking a while (like waiting on the language model)."""

    busy = 0
    most_busy = 0
    played: list[tuple[str, int]] = []
    lock = threading.Lock()

    def poll_once(self) -> None:
        for game_id in (1, 2):
            self._play_safely(game_id)

    def play_game(self, game_id: int) -> None:
        cls = SlowBot
        with cls.lock:
            cls.busy += 1
            cls.most_busy = max(cls.most_busy, cls.busy)
        time.sleep(0.05)
        with cls.lock:
            cls.busy -= 1
            cls.played.append((self.account.name, game_id))


def test_bots_run_at_once_up_to_the_limit():
    cfg = Config(parallel_bots=2)
    SlowBot.played, SlowBot.most_busy = [], 0
    bots =[SlowBot(cfg, BotConfig(f"bot{i}", "key"), llms=None) for i in range(5)]
    started = time.monotonic()
    run_bots(bots, cfg, once=True)
    took = time.monotonic() - started
    assert sorted(SlowBot.played) == sorted((f"bot{i}", g) for i in range(5) for g in (1, 2))
    assert SlowBot.most_busy == 2
    # ten games of 0.05 s, two at a time: about 0.25 s, where one at a time would take 0.5 s
    assert took < 0.45, took


class BrokenBot(DiploBot):
    def poll_once(self) -> None:
        raise RuntimeError("boom")


def test_a_failing_bot_does_not_stop_the_others():
    cfg = Config(parallel_bots=4)
    SlowBot.played = []
    bots = [BrokenBot(cfg, BotConfig("broken", "key"), llms=None), SlowBot(cfg, BotConfig("fine", "key"), llms=None)]
    run_bots(bots, cfg, once=True)
    assert sorted(SlowBot.played) == [("fine", 1), ("fine", 2)]
