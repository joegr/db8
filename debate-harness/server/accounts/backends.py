from django.contrib.auth.backends import ModelBackend

from .models import User


class EmailBackend(ModelBackend):
    """Email + password, looked up by the email's keyed digest."""

    def authenticate(self, request, email=None, password=None, **kwargs):
        if not email or not password:
            return None
        user = User.objects.by_email(email)
        if user is None:
            User().set_password(password)  # same work either way: no timing hint whether the email exists
            return None
        if user.check_password(password) and self.user_can_authenticate(user):
            return user
        return None
