"""python manage.py debate_spend [round id] [--day 2026-12-21]: what a round, or a day, spent, by what it bought, to
hold against the provider's own usage page. The figures are this server's reckoning (arena/ledger.py)."""
import datetime as dt

from django.core.management.base import BaseCommand, CommandError
from django.db.models import Sum

from arena import ledger


def dollars(micros: int) -> str:
    return f"{f'${micros / 1e6:.4f}':>10}"


class Command(BaseCommand):
    help = "What a round, or a day (UTC), spent on hosted models and speech."

    def add_arguments(self, parser):
        parser.add_argument("round", nargs="?", help="a round's id; without one, the day")
        parser.add_argument("--day", type=dt.date.fromisoformat, default=None, help="YYYY-MM-DD, UTC (today)")

    def handle(self, *args, round=None, day=None, **options):
        from django.conf import settings
        if settings.STORE != "db":
            raise CommandError("spending is recorded only with a database (DATABASE_URL); without one, see a round's usage in its JSON")
        from arena.models import Spend
        rows = Spend.objects.filter(round=round) if round else Spend.objects.filter(day=day or ledger.today())
        by = rows.values("kind", "model").annotate(usd=Sum("micros"), n=Sum("calls"), read=Sum("input"), hit=Sum("cached"), wrote=Sum("output"),
                                                   spoke=Sum("chars"), heard=Sum("seconds"), guessed=Sum("estimated")).order_by("-usd")
        self.stdout.write(round or f"{day or ledger.today()} (UTC)")
        for x in by:
            what = {"model": f"{x['read']:,} tokens read ({x['hit']:,} from cache), {x['wrote']:,} written",
                    "voice": f"{x['spoke']:,} characters", "ears": f"{x['heard']:,.0f} seconds"}.get(x["kind"], "")
            guessed = f"; {x['guessed']} estimated" if x["guessed"] else ""
            self.stdout.write(f"  {x['model'] or x['kind']:<28} {dollars(x['usd'])}  {x['n']:,} calls, {what}{guessed}")
        self.stdout.write(f"  {'total':<28} {dollars(sum(x['usd'] for x in by))}" if by else "  nothing")
