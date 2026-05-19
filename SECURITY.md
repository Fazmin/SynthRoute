# Security Policy

SynthRoute is built to handle sensitive local tables without uploading anything or connecting to the network. Security and data-handling bugs are treated seriously.

## Scope

Please report security issues privately if you find:

- Any unexpected network access or external communication in the app, CLI, or libraries
- Local data written outside user-chosen paths or `SYNTHROUTE_DATA_DIR`, or real rows persisted unintentionally in app metadata/history
- Memory-safety, file-parsing, path-traversal, or SQL-injection issues when importing or exporting CSV, JSON, recipe, model (`.srm`), or SQLite files
- Flaws in PII replacement or the Privacy Audit that silently bypass configured protections (for example, leaving a PII-flagged column unreplaced without warning)

Note that synthetic data generation itself is statistical rather than differential-privacy-guaranteed; known empirical limits are documented in [README.md](README.md#a-word-of-caution).

## Reporting a vulnerability

**Please do not open a public GitHub issue for security vulnerabilities.**

Instead, report it privately through one of these channels:

1. **GitHub Private Vulnerability Reporting:** Use the **Report a vulnerability** button under the repository's **Security** tab on [GitHub](https://github.com/Fazmin/SynthDataRoute/security).
2. **Email:** Send details and minimal reproduction steps (using fictional data only) to `fazmin.nizam@gmail.com`.

Please include:

- The commit hash or version and platform (`rustc --version`, OS)
- Steps or a minimal fictional input file that reproduces the issue
- What impact an attacker or unsuspecting user could face

We aim to acknowledge reports within a few days and coordinate a fix before public disclosure.
