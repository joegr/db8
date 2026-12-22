"""python manage.py create_invite [--staff] [--days N] [--uses N]: an invite code, printed once (only its digest is
kept). The first staff account comes from `create_invite --staff`, or from `createsuperuser`."""
from django.core.management.base import BaseCommand

from accounts.models import Invite


class Command(BaseCommand):
    help = "Make an invite code for a new account."

    def add_arguments(self, parser):
        parser.add_argument("--staff", action="store_true", help="the account it makes is staff")
        parser.add_argument("--days", type=int, default=Invite.DAYS)
        parser.add_argument("--uses", type=int, default=1)

    def handle(self, *args, staff=False, days=Invite.DAYS, uses=1, **options):
        inv, code = Invite.mint(None, staff=staff, days=days, uses=uses)
        self.stdout.write(code)
        self.stderr.write(f"{'staff ' if staff else ''}invite, {uses} use{'s' if uses != 1 else ''}, until {inv.expires_at:%Y-%m-%d}: "
                          "shown this once")
