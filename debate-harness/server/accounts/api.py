"""Sign-in, at /api/auth, modelled on Scythe's. Every account has an email + password or a passkey; each sign-in
returns a bearer token for the page.

Sign-up is open (DEBATE_SIGNUP=open) or needs an invite code (invite). The endpoints that work signed out are exactly
those marked `auth=None`, `optional_bearer` or `lenient_bearer` below; everything else needs a token for an active
account (`need_account`, this router's auth). Staff manage invites and people here.

With accounts off (the local default) this router answers 404: there is no one to sign in.
"""
import logging

from django.conf import settings
from django.contrib.auth import authenticate
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from django.http import HttpRequest
from ninja import Router, Schema, Status
from ninja.errors import HttpError
from pydantic import Field

from . import limits
from .auth import lenient_bearer, need_account, need_staff, need_user
from .crypto import digest
from .models import HANDLE_RE, ApiToken, Invite, InviteError, User

router = Router(tags=["auth"], auth=need_account)
log = logging.getLogger("accounts")


# ---------------------------------------------------------------- helpers

def accounts_on():
    if not settings.ACCOUNTS:
        raise HttpError(404, "this server has no accounts")


def throttle(request: HttpRequest, key: str, limit: int = 10, window: int = 300) -> None:
    """At most `limit` attempts per window per client address and key."""
    ip = limits.client_address(request)
    try:
        limits.hit(f"throttle:{key}:{ip}", limit, window)
    except limits.Throttled:
        log.warning("throttled %s from %s (over %d attempts in %ds)", key.split(":")[0], ip, limit, window)
        raise


def me_out(user: User) -> dict:
    from arena import quotas
    return {"id": user.id, "handle": user.handle, "email": user.email, "staff": user.is_staff, "methods": user.sign_in_methods(),
            "date_joined": user.date_joined, "rounds_today": quotas.rounds_today(user), "rounds_per_day": quotas.per_day(user)}


def signed_in(user: User, method: str) -> dict:
    log.info("signed in %s:%s with %s", user.id, user.handle, method)
    return {"token": ApiToken.issue(user, method), "user": me_out(user)}


def check_handle(handle: str) -> str:
    import re
    handle = handle.strip().lower()
    if not re.match(HANDLE_RE, handle):
        raise HttpError(422, "A handle is 3–30 lowercase letters, digits or dashes, not starting or ending with a dash.")
    if User.objects.filter(handle=handle).exists():
        raise HttpError(409, "That handle is taken.")
    return handle


def check_password(password: str, user: User | None = None) -> None:
    try:
        validate_password(password, user)
    except ValidationError as e:
        raise HttpError(422, " ".join(e.messages)) from e


def check_invite(code: str) -> str | None:
    """With sign-up by invitation: the digest of a usable invite, or 403 in plain words. Checked first, so someone
    without an invite learns nothing about which handles or emails are taken. Open sign-up: None."""
    if settings.SIGNUP == "open":
        return None
    try:
        return Invite.peek(code)
    except InviteError as e:
        raise HttpError(403, str(e)) from e


# ---------------------------------------------------------------- what this server offers, signed out

@router.get("/config", auth=None)
def config(request: HttpRequest):
    from . import passkeys
    return {"accounts": settings.ACCOUNTS, "signup": settings.SIGNUP if settings.ACCOUNTS else None,
            "passkeys": settings.ACCOUNTS and passkeys.available(), "arena": settings.ARENA_URL or None}


# ---------------------------------------------------------------- email + password

EMAIL = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)


class RegisterIn(Schema):
    handle: str = Field(max_length=64)
    email: str = EMAIL
    password: str = Field(min_length=1, max_length=512)
    invite: str = Field("", max_length=64)


class LoginIn(Schema):
    email: str = Field(max_length=254)
    password: str = Field(max_length=512)


@router.post("/register", response={201: dict}, auth=None)
def register(request: HttpRequest, body: RegisterIn):
    """Make an account with an email and password (and an invite, when sign-up needs one)."""
    accounts_on()
    throttle(request, "register", limit=30, window=3600)          # a classroom shares one address
    invite = check_invite(body.invite)
    handle = check_handle(body.handle)
    if User.objects.by_email(body.email):
        raise HttpError(409, "An account already uses that email.")
    check_password(body.password)
    try:
        with transaction.atomic():
            staff = Invite.redeem(digest=invite) if invite else False
            user = User.objects.create_user(handle, body.email, body.password, is_staff=staff)
    except InviteError as e:
        raise HttpError(403, str(e)) from e
    except IntegrityError as e:
        raise HttpError(409, "That handle or email was just taken.") from e
    log.info("registered %s:%s", user.id, user.handle)
    return Status(201, signed_in(user, "password"))


# Wrong passwords for one email from every address together: the per-address throttle alone lets someone who rotates
# addresses keep guessing one account. Only failures count.
ACCOUNT_GUESSES = (30, 3600)


@router.post("/login", auth=None)
def login(request: HttpRequest, body: LoginIn):
    accounts_on()
    email = body.email.strip().lower()
    throttle(request, f"login:{digest('login', email)}")           # a digest: the cache never holds the email
    account = f"login-account:{digest('login', email)}"
    limits.over(account, *ACCOUNT_GUESSES)
    user = authenticate(request, email=body.email, password=body.password)
    if user is None:
        log.warning("password sign-in refused")                    # not the email: that would log who's guessed at
        limits.hit(account, *ACCOUNT_GUESSES)
        raise HttpError(401, "That email and password don't match an account.")
    return signed_in(user, "password")


class PasswordIn(Schema):
    password: str = Field(min_length=1, max_length=512)
    current: str | None = Field(None, max_length=512)
    email: str | None = Field(None, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)


@router.post("/password")
def set_password(request: HttpRequest, body: PasswordIn):
    """Add or change the account's email + password. Changing one needs the current password."""
    user = need_user(request)
    throttle(request, f"password:{user.id}")
    if user.has_usable_password() and not (body.current and user.check_password(body.current)):
        raise HttpError(403, "Enter your current password.")
    email = body.email or user.email
    if not email:
        raise HttpError(422, "A password needs an email to sign in with.")
    other = User.objects.by_email(email)
    if other is not None and other.pk != user.pk:
        raise HttpError(409, "An account already uses that email.")
    check_password(body.password, user)
    user.set_email(email)
    user.set_password(body.password)
    user.save()
    return me_out(user)


@router.delete("/password")
def remove_password(request: HttpRequest):
    user = need_user(request)
    if not user.can_drop("password"):
        raise HttpError(409, "Add a passkey first: an account needs a passkey or a password.")
    user.set_unusable_password()
    user.save()
    return me_out(user)


# ---------------------------------------------------------------- session

@router.get("/me")
def me(request: HttpRequest):
    return me_out(need_user(request))


@router.post("/logout", response={204: None}, auth=lenient_bearer)
def logout(request: HttpRequest):
    """Revokes this token. Always succeeds, so a page holding an expired token can still sign out."""
    if getattr(request, "token", None) is not None:
        ApiToken.forget(request.token.digest)
        request.token.delete()
    return Status(204, None)


@router.delete("/me", response={204: None})
def delete_account(request: HttpRequest):
    """Deletes the account, its sign-ins and its rounds (recordings included)."""
    from arena import store
    user = need_user(request)
    store.forget_owner(user)
    user.delete()
    ApiToken.forget()
    return Status(204, None)


# ---------------------------------------------------------------- invites and people (staff)

class InviteIn(Schema):
    staff: bool = False
    days: int = Field(Invite.DAYS, ge=1, le=365)
    uses: int = Field(1, ge=1, le=10_000)                  # a school's code: hundreds


def invite_out(inv: Invite) -> dict:
    return {"id": inv.id, "staff": inv.staff, "created_by": inv.created_by.handle if inv.created_by else None,
            "created_at": inv.created_at, "expires_at": inv.expires_at, "uses_left": inv.uses_left, "status": inv.status}


@router.post("/invites", response={201: dict})
def create_invite(request: HttpRequest, body: InviteIn):
    """A new invite. The response carries its `code`, shown this once: only a digest is kept."""
    staff = need_staff(request)
    inv, code = Invite.mint(staff, staff=body.staff, days=body.days, uses=body.uses)
    return Status(201, {**invite_out(inv), "code": code})


@router.get("/invites")
def list_invites(request: HttpRequest):
    need_staff(request)
    return [invite_out(i) for i in Invite.objects.select_related("created_by")[:500]]


@router.delete("/invites/{int:invite_id}", response={204: None})
def revoke_invite(request: HttpRequest, invite_id: int):
    need_staff(request)
    if not Invite.objects.filter(pk=invite_id).update(revoked=True):
        raise HttpError(404, "invite not found")
    return Status(204, None)


def person_out(u: User) -> dict:
    from arena import quotas
    return {"id": u.id, "handle": u.handle, "staff": u.is_staff, "joined": u.date_joined, "rounds_per_day": quotas.per_day(u),
            "rounds_today": quotas.rounds_today(u)}


@router.get("/people")
def list_people(request: HttpRequest):
    need_staff(request)
    return [person_out(u) for u in User.objects.filter(is_active=True).order_by("-date_joined")[:1000]]


class PersonIn(Schema):
    staff: bool | None = None
    rounds_per_day: int | None = Field(None, ge=0, le=10_000)


@router.patch("/people/{int:person_id}")
def update_person(request: HttpRequest, person_id: int, body: PersonIn):
    """Make someone staff (or not), or give them their own limit on rounds a day."""
    me = need_staff(request)
    with transaction.atomic():
        u = User.objects.select_for_update().filter(pk=person_id, is_active=True).first()
        if u is None:
            raise HttpError(404, "no such person")
        if body.staff is not None:
            if u.pk == me.pk and not body.staff:
                raise HttpError(409, "You can't take away your own staff role.")
            u.is_staff = body.staff
        if "rounds_per_day" in body.model_fields_set:
            u.rounds_per_day = body.rounds_per_day
        u.save(update_fields=["is_staff", "rounds_per_day"])
    return person_out(u)


@router.delete("/people/{int:person_id}", response={204: None})
def remove_person(request: HttpRequest, person_id: int):
    """Closes someone's account: every sign-in is revoked at once (within ApiToken.RECHECK seconds on every server)."""
    me = need_staff(request)
    with transaction.atomic():
        u = User.objects.select_for_update().filter(pk=person_id, is_active=True).first()
        if u is None:
            raise HttpError(404, "no such person")
        if u.pk == me.pk:
            raise HttpError(409, "Close your own account from your account page.")
        u.is_active = False
        u.save(update_fields=["is_active"])
        u.tokens.all().delete()
    ApiToken.forget()
    return Status(204, None)
