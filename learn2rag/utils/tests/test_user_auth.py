import unittest

from ..user_auth import is_logged_in, seconds_until_expiry

NOW = 1_800_000_000.0


class IsLoggedInTestCase(unittest.TestCase):
    def test_missing_entry(self) -> None:
        self.assertFalse(is_logged_in(None, NOW))
        self.assertFalse(is_logged_in({}, NOW))

    def test_entry_without_expiry_is_valid(self) -> None:
        # Drupal stores the token without expires_at
        self.assertTrue(is_logged_in({'token': {'access_token': 'x'}}, NOW))

    def test_not_expired(self) -> None:
        self.assertTrue(is_logged_in({'oid': 'u', 'expires_at': NOW + 60}, NOW))

    def test_expired(self) -> None:
        self.assertFalse(is_logged_in({'oid': 'u', 'expires_at': NOW - 1}, NOW))
        self.assertFalse(is_logged_in({'oid': 'u', 'expires_at': NOW}, NOW))

    def test_invalid_expiry_counts_as_not_logged_in(self) -> None:
        with self.assertLogs('learn2rag.utils.user_auth', 'WARNING') as logs:
            self.assertFalse(is_logged_in({'oid': 'u', 'expires_at': 'soon'}, NOW))
        self.assertIn("'soon'", logs.output[0])

    def test_not_a_dict(self) -> None:
        self.assertFalse(is_logged_in('some-oid', NOW))


class SecondsUntilExpiryTestCase(unittest.TestCase):
    def test_remaining_seconds(self) -> None:
        self.assertEqual(seconds_until_expiry({'oid': 'u', 'expires_at': NOW + 90.7}, NOW), 90)

    def test_never_expires(self) -> None:
        self.assertIsNone(seconds_until_expiry({'token': 't'}, NOW))

    def test_not_logged_in(self) -> None:
        self.assertEqual(seconds_until_expiry(None, NOW), 0)
        self.assertEqual(seconds_until_expiry({'oid': 'u', 'expires_at': NOW - 5}, NOW), 0)
