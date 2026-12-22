"""python manage.py debate_worker: run the rounds web servers queue (DEBATE_RUN_ROUNDS=workers). Run as many as the
queue needs; SIGTERM hands this one's rounds to the others."""
import signal

from django.conf import settings
from django.core.management.base import BaseCommand

from arena.worker import Worker


class Command(BaseCommand):
    help = "Run debate rounds from the queue in Redis, many at once."

    def add_arguments(self, parser):
        parser.add_argument("--rounds", type=int, help=f"the most at once (DEBATE_WORKER_ROUNDS, {settings.WORKER_ROUNDS})")
        parser.add_argument("--name", help="this worker's name in Redis (host:pid:random)")

    def handle(self, *args, rounds=None, name=None, **options):
        if not settings.REDIS_URL:
            raise SystemExit("a worker needs Redis: set DEBATE_REDIS_URL")
        w = Worker(name=name, most=rounds)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *a: w.close())
        w.run()
