"""Rounds in a database, when the server shares its work with others (store.py says when)."""
from django.conf import settings
from django.db import models


class Round(models.Model):
    id = models.CharField(primary_key=True, max_length=100)
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.CASCADE,
                              related_name="rounds")                       # who started it, with accounts
    motion = models.TextField()
    format = models.CharField(max_length=20)
    pro = models.CharField(max_length=255, blank=True)
    con = models.CharField(max_length=255, blank=True)
    winner = models.CharField(max_length=10, null=True, blank=True)
    error = models.TextField(null=True, blank=True)
    turns = models.IntegerField(default=0)
    finished = models.BooleanField(default=False)
    over = models.BooleanField(default=False)                  # ran to its end, or was stopped: nothing to resume
    result = models.JSONField(default=dict)                    # everything, as the command line's runs/<id>.json
    recording = models.CharField(max_length=255, blank=True)   # names in file storage
    captions = models.CharField(max_length=255, blank=True)
    usage = models.JSONField(default=dict)                     # tokens, speech characters and seconds: for quotas
    created = models.DateTimeField(auto_now_add=True)
    updated = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [models.Index(fields=["owner", "-id"])]


class Spend(models.Model):
    """Something a round bought (ledger.py): a model call, or a turn's worth of voice or listening. Rows are only ever
    added, and outlive the round and its owner, who are taken off them when an account closes."""
    round = models.CharField(max_length=100, blank=True, db_index=True)
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL, related_name="+")
    day = models.DateField()                                   # UTC
    kind = models.CharField(max_length=10)                     # model, voice, ears
    model = models.CharField(max_length=120, blank=True)       # by the name the server's settings give it
    calls = models.IntegerField(default=1)
    input = models.IntegerField(default=0)                     # tokens, `cached` of them from the provider's cache
    cached = models.IntegerField(default=0)
    output = models.IntegerField(default=0)
    chars = models.IntegerField(default=0)                     # the voice's
    seconds = models.FloatField(default=0)                     # the ears'
    micros = models.BigIntegerField()                          # millionths of a dollar
    estimated = models.IntegerField(default=0)                 # calls cut short, whose real count never came
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [models.Index(fields=["day", "owner"])]
