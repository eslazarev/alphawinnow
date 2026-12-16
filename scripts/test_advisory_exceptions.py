"""Offline deadline and CLI regression tests with synthetic advisory fixtures."""

from contextlib import redirect_stderr, redirect_stdout
from datetime import date, datetime, timedelta, timezone
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import check_advisory_exceptions as checker


IDENTITY = "RUSTSEC-2026-0001"


def policy(ignore=None):
    return {"advisories": {"ignore": [IDENTITY] if ignore is None else ignore}}


def schedule(expires="2026-12-31"):
    return {"schema": 1, "exceptions": [{"id": IDENTITY, "expires": expires}]}


class ExpiryTests(unittest.TestCase):
    def test_before_and_on_deadline_pass_next_day_fails(self):
        for today in (date(2026, 12, 30), date(2026, 12, 31)):
            self.assertEqual(checker.validate(policy(), schedule(), today), [])
        errors = checker.validate(policy(), schedule(), date(2027, 1, 1))
        self.assertTrue(any("expired on 2026-12-31" in error for error in errors))

    def test_string_and_table_ignore_entries_are_supported(self):
        for entry in (IDENTITY, {"id": IDENTITY, "reason": "synthetic fixture"}):
            self.assertEqual(checker.validate(policy([entry]), schedule(), date(2026, 12, 1)), [])

    def test_no_exceptions_is_valid(self):
        self.assertEqual(checker.validate(policy([]), {"schema": 1, "exceptions": []}, date(2026, 1, 1)), [])

    def test_missing_and_stale_deadlines_fail(self):
        for p, s in ((policy(), {"schema": 1, "exceptions": []}), (policy([]), schedule())):
            self.assertTrue(checker.validate(p, s, date(2026, 12, 1)))

    def test_duplicate_ids_fail_in_either_file(self):
        repeated = schedule()
        repeated["exceptions"].append(dict(repeated["exceptions"][0]))
        for p, s in ((policy([IDENTITY, IDENTITY]), schedule()), (policy(), repeated)):
            self.assertTrue(any("duplicate" in error for error in checker.validate(p, s, date(2026, 12, 1))))

    def test_malformed_dates_fail(self):
        for value in (None, 20261231, "", "20261231", "2026-2-01", "2026-02-30", "2026-12-31T00:00:00Z"):
            with self.subTest(value=value):
                self.assertTrue(checker.validate(policy(), schedule(value), date(2026, 1, 1)))

    def test_valid_leap_day(self):
        self.assertEqual(checker.validate(policy(), schedule("2028-02-29"), date(2028, 2, 29)), [])

    def test_invalid_schema_and_entries_fail(self):
        for value in (None, [], {}, {"schema": True, "exceptions": []},
                      {"schema": 2, "exceptions": []}, {"schema": 1, "exceptions": {}},
                      {"schema": 1, "exceptions": [None]},
                      {"schema": 1, "exceptions": [{"id": IDENTITY, "expiry": "2026-12-31"}]},
                      {"schema": 1, "exceptions": [{"id": "", "expires": "2026-12-31"}]},
                      {"schema": 1, "exceptions": [], "disable": True}):
            with self.subTest(value=value):
                self.assertTrue(checker.validate(policy(), value, date(2026, 1, 1)))

    def test_invalid_ignore_configuration_fails(self):
        for value in ({}, {"advisories": []}, {"advisories": {"ignore": IDENTITY}},
                      policy([None]), policy([{}]), policy([""])):
            with self.subTest(value=value):
                self.assertTrue(checker.validate(value, schedule(), date(2026, 1, 1)))


class CliTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="alphawinnow-expiry-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.policy = self.root / "deny.toml"
        self.schedule = self.root / "advisory-exceptions.json"
        self.policy.write_text(f'[advisories]\nignore = ["{IDENTITY}"]\n', encoding="utf-8")
        future = (datetime.now(timezone.utc).date() + timedelta(days=10)).isoformat()
        self.schedule.write_text(json.dumps(schedule(future)), encoding="utf-8")

    def run_cli(self):
        return subprocess.run([sys.executable, str(Path(checker.__file__).resolve()),
                               "--root", str(self.root)], cwd=self.root,
                              capture_output=True, text=True, timeout=10)

    def test_cli_passes_and_uses_explicit_root(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("UTC: 1", result.stdout)

    def test_default_root_is_relative_to_script_not_working_directory(self):
        directory = self.root / "scripts"
        directory.mkdir()
        script = directory / "check_advisory_exceptions.py"
        shutil.copyfile(checker.__file__, script)
        result = subprocess.run([sys.executable, str(script)], cwd=self.root.parent,
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cli_rejects_expired_entry(self):
        self.schedule.write_text(json.dumps(schedule("2000-01-01")), encoding="utf-8")
        result = self.run_cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn("expired", result.stderr)

    def test_cli_rejects_missing_files(self):
        for path in (self.policy, self.schedule):
            original = path.read_bytes()
            path.unlink()
            result = self.run_cli()
            self.assertEqual(result.returncode, 1)
            self.assertIn(str(path), result.stderr)
            path.write_bytes(original)

    def test_cli_rejects_invalid_toml_json_and_duplicate_json_keys(self):
        for path, invalid in ((self.policy, "[broken"), (self.schedule, "{broken"),
                              (self.schedule, '{"schema":1,"schema":1,"exceptions":[]}')):
            original = path.read_bytes()
            path.write_text(invalid, encoding="utf-8")
            result = self.run_cli()
            self.assertEqual(result.returncode, 1)
            self.assertIn(str(path), result.stderr)
            path.write_bytes(original)

    def test_main_reads_clock_in_utc(self):
        self.schedule.write_text(json.dumps(schedule()), encoding="utf-8")
        with patch.object(checker, "datetime") as clock, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            clock.now.return_value = datetime(2026, 12, 31, 23, 59, tzinfo=timezone.utc)
            self.assertEqual(checker.main(["--root", str(self.root)]), 0)
            clock.now.assert_called_once_with(timezone.utc)
            clock.now.return_value = datetime(2027, 1, 1, tzinfo=timezone.utc)
            self.assertEqual(checker.main(["--root", str(self.root)]), 1)


if __name__ == "__main__":
    unittest.main()
