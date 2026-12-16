"""Check cargo-deny exception deadlines using Python 3.11+ standard libraries."""

import argparse
from datetime import date, datetime, timezone
import json
from pathlib import Path
import re
import sys
import tomllib


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def validate(policy, schedule, today):
    """Return violations. An exception remains valid through its UTC expiry date."""
    errors = []
    advisories = policy.get("advisories")
    if not isinstance(advisories, dict) or not isinstance(advisories.get("ignore"), list):
        return ["deny.toml must declare an advisories.ignore array (empty is allowed)"]
    ignored = set()
    for entry in advisories["ignore"]:
        identity = entry.get("id") if isinstance(entry, dict) else entry
        if not isinstance(identity, str) or not identity.strip():
            errors.append("invalid advisory ID in deny.toml")
        elif identity in ignored:
            errors.append(f"duplicate ignored advisory: {identity}")
        else:
            ignored.add(identity)
    if (not isinstance(schedule, dict) or set(schedule) != {"schema", "exceptions"}
            or type(schedule.get("schema")) is not int or schedule["schema"] != 1
            or not isinstance(schedule.get("exceptions"), list)):
        return errors + ["advisory-exceptions.json requires schema 1 and an exceptions array"]
    registered = set()
    for entry in schedule["exceptions"]:
        if not isinstance(entry, dict) or set(entry) != {"id", "expires"}:
            errors.append("each exception must contain only id and expires")
            continue
        identity, expires = entry["id"], entry["expires"]
        if not isinstance(identity, str) or not identity.strip():
            errors.append("invalid exception ID")
            continue
        if identity in registered:
            errors.append(f"duplicate exception deadline: {identity}")
        registered.add(identity)
        if not isinstance(expires, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", expires):
            errors.append(f"{identity}: expires must be a YYYY-MM-DD string")
            continue
        try:
            deadline = date.fromisoformat(expires)
        except ValueError:
            errors.append(f"{identity}: invalid expiry date {expires}")
            continue
        if today > deadline:
            errors.append(f"{identity}: expired on {expires} (today: {today.isoformat()} UTC)")
    for identity in sorted(ignored - registered):
        errors.append(f"{identity}: ignored advisory has no expiry entry")
    for identity in sorted(registered - ignored):
        errors.append(f"{identity}: stale expiry entry, advisory is not ignored in deny.toml")
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="repository containing deny.toml and advisory-exceptions.json")
    root = parser.parse_args(argv).root.resolve()
    policy_path, schedule_path = root / "deny.toml", root / "advisory-exceptions.json"
    try:
        with policy_path.open("rb") as stream:
            policy = tomllib.load(stream)
    except (OSError, ValueError) as error:
        print(f"{policy_path}: {error}", file=sys.stderr)
        return 1
    try:
        schedule = json.loads(schedule_path.read_text(encoding="utf-8"),
                              object_pairs_hook=unique_object)
    except (OSError, ValueError) as error:
        print(f"{schedule_path}: {error}", file=sys.stderr)
        return 1
    today = datetime.now(timezone.utc).date()
    errors = validate(policy, schedule, today)
    if errors:
        print(f"Advisory exception check failed in {root}:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    print(f"Advisory exceptions valid on {today.isoformat()} UTC: {len(schedule['exceptions'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
