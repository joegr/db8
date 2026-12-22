"""python manage.py debate_setup: what a release needs once, before any web server or worker starts: the
database's tables, the checkpoint tables, and (DEBATE_S3_CREATE=1, for MinIO and the like) the bucket. Safe to run
again: each step does nothing if it's done."""
import os

from django.conf import settings
from django.core.management import call_command
from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Bring the database, checkpoints and bucket up to date for this release."

    def handle(self, *args, **options):
        call_command("migrate", interactive=False, verbosity=1)
        if settings.REDIS_URL:
            from arena import memory
            s = memory.status()                 # connecting makes the checkpoint tables or indexes
            self.stdout.write(f"checkpoints ({settings.CHECKPOINTS}): {'ready' if s['ok'] else 'not kept: ' + s['why']}")
        if settings.S3_BUCKET and os.environ.get("DEBATE_S3_CREATE", "").strip() in ("1", "true", "yes"):
            import boto3
            from botocore.exceptions import ClientError
            opts = settings.STORAGES["default"]["OPTIONS"]
            s3 = boto3.client("s3", endpoint_url=opts["endpoint_url"], region_name=opts["region_name"])
            try:
                s3.head_bucket(Bucket=settings.S3_BUCKET)
            except ClientError:
                s3.create_bucket(Bucket=settings.S3_BUCKET)
                self.stdout.write(f"made bucket {settings.S3_BUCKET}")
