"""Debate accounts, modelled on Scythe's. Every account signs in with an email + password, or a passkey (or both).

What is stored, and why it is safe to hold:
- Email: an HMAC digest for sign-in lookup, plus a Fernet-encrypted copy for account messages.
- Passkeys: only the credential id and public key; the private key never leaves the person's devices.
- API tokens: a SHA-256 digest; the token itself is shown once, to the page that signed in.
- Invites (DEBATE_SIGNUP=invite): an HMAC digest of the code; the code itself is shown once.
Public identity is the `handle`. Staff (is_staff) manage invites and people, and may read any round.
"""
import hashlib
import secrets
import threading
import time
from datetime import timedelta

from django.conf import settings
from django.contrib.auth.base_user import AbstractBaseUser, BaseUserManager
from django.contrib.auth.models import PermissionsMixin
from django.core.validators import RegexValidator
from django.db import models
from django.utils import timezone

from . import crypto

HANDLE_RE = r"^[a-z0-9](?:[a-z0-9-]{1,28}[a-z0-9])$"


def _webauthn_id() -> bytes:
    return secrets.token_bytes(32)


def normalize_email(email: str) -> str:
    return email.strip().lower()


class UserManager(BaseUserManager):
    use_in_migrations = True

    def create_user(self, handle: str, email: str | None = None, password: str | None = None, **extra):
        user = self.model(handle=handle.lower(), **extra)
        if email:
            user.set_email(email)
        if password:
            user.set_password(password)
        else:
            user.set_unusable_password()
        user.full_clean(exclude=["password", "email_digest", "email_enc"])
        user.save(using=self._db)
        return user

    def create_superuser(self, handle: str, email: str | None = None, password: str | None = None, **extra):
        return self.create_user(handle, email, password, is_staff=True, is_superuser=True, **extra)

    def by_email(self, email: str):
        return self.filter(email_digest=crypto.digest("email", normalize_email(email))).first()


class User(AbstractBaseUser, PermissionsMixin):
    handle = models.CharField(
        max_length=30, unique=True,
        validators=[RegexValidator(HANDLE_RE, "3–30 lowercase letters, digits or dashes, not starting or ending with a dash.")])
    email_digest = models.CharField(max_length=64, unique=True, null=True, blank=True, editable=False)
    email_enc = models.BinaryField(null=True, blank=True, editable=False)
    # The WebAuthn user handle: random, so a passkey reveals nothing about the account.
    webauthn_id = models.BinaryField(unique=True, default=_webauthn_id, editable=False)
    is_active = models.BooleanField(default=True)
    is_staff = models.BooleanField(default=False)
    date_joined = models.DateTimeField(default=timezone.now)
    # This person's own limit on rounds a day, if staff set one (DEBATE_ROUNDS_PER_DAY otherwise).
    rounds_per_day = models.PositiveIntegerField(null=True, blank=True)

    USERNAME_FIELD = "handle"
    REQUIRED_FIELDS: list[str] = []
    objects = UserManager()

    class Meta:
        db_table = "users"

    def __str__(self) -> str:
        return self.handle

    def set_email(self, email: str | None) -> None:
        if not email:
            self.email_digest, self.email_enc = None, None
            return
        email = normalize_email(email)
        self.email_digest = crypto.digest("email", email)
        self.email_enc = crypto.encrypt(email)

    @property
    def email(self) -> str | None:
        return crypto.decrypt(bytes(self.email_enc)) if self.email_enc else None

    def sign_in_methods(self) -> dict:
        return {"password": self.has_usable_password() and self.email_digest is not None, "passkeys": self.passkeys.count()}

    def can_drop(self, method: str) -> bool:
        """An account must always keep a passkey or an email + password."""
        m = self.sign_in_methods()
        if method == "password":
            return m["passkeys"] > 0
        if method == "passkey":
            return m["passkeys"] > 1 or m["password"]
        return True


class Passkey(models.Model):
    """A WebAuthn credential."""

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="passkeys")
    credential_id = models.BinaryField(unique=True)
    public_key = models.BinaryField()  # COSE_Key
    sign_count = models.BigIntegerField(default=0)
    transports = models.JSONField(default=list, blank=True)
    aaguid = models.CharField(max_length=36, default="", blank=True)
    backup_eligible = models.BooleanField(default=False)
    backed_up = models.BooleanField(default=False)
    name = models.CharField(max_length=100, default="Passkey", blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    last_used_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        db_table = "passkeys"
        ordering = ["created_at"]


class ApiToken(models.Model):
    """A bearer token for the page. Only its SHA-256 is stored.

    A page in a round sends several calls a second (its microphone, in quarter-second pieces), so a token checked in
    the database is trusted in this process for a few seconds more: signing out or removing someone takes effect
    everywhere within RECHECK seconds."""

    PREFIX = "db8_"
    RECHECK = 15

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="tokens")
    digest = models.CharField(max_length=64, unique=True)
    method = models.CharField(max_length=20)  # how the session signed in: password | passkey
    created_at = models.DateTimeField(auto_now_add=True)
    expires_at = models.DateTimeField()
    last_used_at = models.DateTimeField(null=True, blank=True)

    _seen: dict[str, tuple[float, "ApiToken"]] = {}
    _seen_lock = threading.Lock()

    class Meta:
        db_table = "api_tokens"

    @staticmethod
    def hash(raw: str) -> str:
        return hashlib.sha256(raw.encode()).hexdigest()

    @classmethod
    def issue(cls, user: User, method: str) -> str:
        raw = cls.PREFIX + secrets.token_urlsafe(32)
        cls.objects.create(user=user, digest=cls.hash(raw), method=method,
                           expires_at=timezone.now() + timedelta(days=settings.TOKEN_DAYS))
        return raw

    @classmethod
    def resolve(cls, raw: str) -> "ApiToken | None":
        if not raw.startswith(cls.PREFIX) or len(raw) > 100:
            return None
        d, now = cls.hash(raw), time.monotonic()
        with cls._seen_lock:
            hit = cls._seen.get(d)
        if hit and now - hit[0] < cls.RECHECK and hit[1].expires_at > timezone.now():
            return hit[1]
        tok = cls.objects.select_related("user").filter(digest=d, expires_at__gt=timezone.now()).first()
        if tok is None or not tok.user.is_active:
            with cls._seen_lock:
                cls._seen.pop(d, None)
            return None
        if tok.last_used_at is None or timezone.now() - tok.last_used_at > timedelta(minutes=5):
            cls.objects.filter(pk=tok.pk).update(last_used_at=timezone.now())
        with cls._seen_lock:
            if len(cls._seen) > 50_000:
                cls._seen.clear()
            cls._seen[d] = (now, tok)
        return tok

    @classmethod
    def forget(cls, digest: str | None = None):
        """Drop what this process remembers of a token (or of all of them)."""
        with cls._seen_lock:
            cls._seen.pop(digest, None) if digest else cls._seen.clear()


class Ceremony(models.Model):
    """A pending passkey exchange: the challenge the browser must sign. Single use (taken with a row lock and
    deleted) and short-lived, so a captured response can't be replayed."""

    LIFETIME = timedelta(minutes=5)

    id = models.CharField(max_length=43, primary_key=True)
    purpose = models.CharField(max_length=20)  # register | login
    challenge = models.BinaryField()
    user = models.ForeignKey(User, null=True, blank=True, on_delete=models.CASCADE)
    handle = models.CharField(max_length=30, default="", blank=True)       # a new account's handle
    user_handle = models.BinaryField(null=True, blank=True)                # a new account's webauthn_id
    invite = models.CharField(max_length=64, default="", blank=True)       # a new account's invite (its digest)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "ceremonies"

    @classmethod
    def begin(cls, purpose: str, challenge: bytes, **fields) -> "Ceremony":
        cls.objects.filter(created_at__lt=timezone.now() - cls.LIFETIME).delete()
        return cls.objects.create(id=secrets.token_urlsafe(32), purpose=purpose, challenge=challenge, **fields)

    @classmethod
    def take(cls, ceremony_id: str, purpose: str) -> "Ceremony | None":
        from django.db import transaction
        with transaction.atomic():
            c = cls.objects.select_for_update().filter(pk=ceremony_id, purpose=purpose).first()
            if c is None:
                return None
            cls.objects.filter(pk=c.pk).delete()
        return c if timezone.now() - c.created_at <= cls.LIFETIME else None


class InviteError(Exception):
    """Sign-up refused for want of a usable invite. The message is shown to the person as is."""


NO_INVITE = "This debate server is open by invitation. Ask whoever runs it for an invite code."
BAD_INVITE = "That invite code doesn't work: it may be mistyped, expired, used up or revoked. Ask for a new one."


def _invite_expiry():
    return timezone.now() + timedelta(days=Invite.DAYS)


class Invite(models.Model):
    """A code that lets one person (or `uses_left` people) make an account, when sign-up is by invitation
    (DEBATE_SIGNUP=invite). Only its HMAC digest is stored; the code is shown once, to whoever made it."""

    DAYS = 14
    ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"  # no 0/o, 1/l/i: read aloud or copied by hand

    digest = models.CharField(max_length=64, unique=True, editable=False)
    created_by = models.ForeignKey(User, null=True, blank=True, on_delete=models.SET_NULL, related_name="+")
    created_at = models.DateTimeField(auto_now_add=True)
    expires_at = models.DateTimeField(default=_invite_expiry)
    uses_left = models.PositiveIntegerField(default=1)
    staff = models.BooleanField(default=False)          # the account it makes is staff
    revoked = models.BooleanField(default=False)

    class Meta:
        db_table = "invites"
        ordering = ["-created_at"]

    @staticmethod
    def normalize(code: str) -> str:
        return "".join(ch for ch in code.lower() if ch.isalnum())

    @classmethod
    def hash(cls, code: str) -> str:
        return crypto.digest("invite", cls.normalize(code))

    @classmethod
    def mint(cls, created_by: User | None = None, *, staff: bool = False, days: int = DAYS, uses: int = 1) -> tuple["Invite", str]:
        raw = "-".join("".join(secrets.choice(cls.ALPHABET) for _ in range(5)) for _ in range(4))
        inv = cls.objects.create(digest=cls.hash(raw), created_by=created_by, staff=staff, uses_left=uses,
                                 expires_at=timezone.now() + timedelta(days=days))
        return inv, raw

    @property
    def usable(self) -> bool:
        return not self.revoked and self.uses_left > 0 and self.expires_at > timezone.now()

    @property
    def status(self) -> str:
        if self.revoked:
            return "revoked"
        if self.uses_left <= 0:
            return "used"
        return "expired" if self.expires_at <= timezone.now() else "open"

    @classmethod
    def peek(cls, code: str | None) -> str:
        """The digest of a usable invite, without using it up. Raises InviteError."""
        if not code or not cls.normalize(code):
            raise InviteError(NO_INVITE)
        d = cls.hash(code)
        inv = cls.objects.filter(digest=d).first()
        if inv is None or not inv.usable:
            raise InviteError(BAD_INVITE)
        return d

    @classmethod
    def redeem(cls, *, code: str | None = None, digest: str | None = None) -> bool:
        """Use up one place on the invite; whether it makes staff. Call inside the transaction that creates the
        account, so a failed sign-up gives the place back. Raises InviteError."""
        if digest is None:
            if not code or not cls.normalize(code):
                raise InviteError(NO_INVITE)
            digest = cls.hash(code)
        inv = cls.objects.select_for_update().filter(digest=digest).first()
        if inv is None or not inv.usable:
            raise InviteError(BAD_INVITE)
        inv.uses_left -= 1
        inv.save(update_fields=["uses_left"])
        return inv.staff
