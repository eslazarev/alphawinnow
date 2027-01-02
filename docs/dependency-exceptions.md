# Dependency audit exceptions

## RUSTSEC-2026-0543: Chrono maintenance status

- Initially approved: November 25, 2026, through December 31, 2026.
- Extension approved by repository owner Evgenii Lazarev: January 2, 2027.
- Review deadline: January 31, 2027. Any further extension requires a new owner decision.
- Scope: only `RUSTSEC-2026-0543` in `cargo deny`.
- Current dependency: `chrono 0.4.45`.
- Reason: Chrono is unmaintained, and the advisory lists no patched version.

The optional `parquet-input` feature uses Chrono for calendar-date conversions.
Arrow/Parquet 60.2 also depends on Chrono. Replacing only our direct usage would
not remove Chrono from the dependency graph.

This exception accepts a maintenance risk. It does not establish that Chrono is
free of security defects. Other advisories, yanked releases, license checks,
source checks, and dependency bans remain subject to the existing policy.
The separate `cargo audit` checks are unchanged and can still report this notice.

The `Advisory exception expiry` job enforces deadlines from `advisory-exceptions.json`.
It runs on pull requests, pushes to main, manual audits, and the daily audit schedule.
An exception remains valid through its expiry date in UTC. The next UTC day fails.
With the approved extension, January 31, 2027 passes. February 1, 2027 fails.
The January 1 and January 2 failures under the previous deadline were expected.
This extension does not change the deadline checker or remove the maintenance risk.

Every ignored advisory in `deny.toml` must have exactly one deadline entry.
The check rejects missing, duplicate, malformed, expired, and stale entries.
An empty ignore array requires an empty exception list.
Changing a deadline still requires an owner decision and an update to this document.

Run the check locally with Python 3.11 or newer:

```bash
python3 scripts/check_advisory_exceptions.py
python3 -m unittest discover -s scripts -p 'test_advisory_exceptions.py'
```

This job does not remove exceptions from `deny.toml` or change cargo-deny itself.
A scheduled audit reports failure when a deadline passes; it does not stop deployed programs.
To block merges, require the `Advisory exception expiry` status check in repository rules.
The Parquet advisory `RUSTSEC-2026-0595` is not ignored; the minimum dependency
version was raised to 60.2 to include its fix.

### Removal plan

1. Check Arrow/Parquet releases for a supported replacement of Chrono.
2. Migrate our date conversions with tests for epoch boundaries, leap days,
   supported date ranges, and unchanged Parquet panel values.
3. Upgrade the upstream dependencies when their migration is available.
4. Use `cargo tree --all-features -i chrono` to check the remaining dependency paths.
5. Remove this exception when Chrono leaves the graph or the advisory is withdrawn.
6. Run the audit, feature tests, and minimum-Rust-version check before merging.

Sources: [RustSec advisory](https://rustsec.org/advisories/RUSTSEC-2026-0543)
and [upstream maintenance announcement](https://github.com/chronotope/chrono/issues/1768).
