"""File storage for one computer: runs/, wherever settings.RUNS says at the time (tests move it)."""
import os

from django.conf import settings
from django.core.files.storage import FileSystemStorage


class RunsStorage(FileSystemStorage):
    @property
    def base_location(self):
        return str(settings.RUNS)

    @property
    def location(self):
        return os.path.abspath(self.base_location)

    @property
    def base_url(self):
        return None
