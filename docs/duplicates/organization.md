# Cross-repository duplicates

Authenticate the GitHub CLI with read access to the repositories and their contents. Supply an organization or user login.

```bash
pysayme org OWNER --top 10 --report shared.json
pysayme org OWNER --repo 'py*' --repo service --exclude '*/vendor/*'
```

The scan reads regular Python files at each visible repository's default branch tip. It skips disabled repositories, forks and archives by default. Use `--include-forks` and `--include-archived` to expand the scope. Limit repositories with repeatable `--repo` globs. Repeat `--exclude` for case-sensitive globs over `repository/path`. An asterisk can span directory separators. Exclusions apply before parsing. No remote code is imported or executed. Local project configuration and allowlists do not apply.

## Reading the report

Each group contains the same complete sequence of normalized AST tokens in at least two repositories. Locations link to pinned commits. One index groups functions, methods and nested functions by body. Groups are ordered by distinct repository count, then body size in tokens. Copies confined to a single repository are omitted. The terminal shows the first 20 groups by default. JSON retains every group, scanned commits, counts and errors.

The [normalization rules](matching.md) ignore docstrings and many renames. They can also hide meaningful differences, including different callees, bindings and literal values. Review inputs, outputs and ownership before extracting a shared library. Use `--min-shingles` to change the minimum number of distinct four-token sequences per body (default 12). Boilerplate is excluded. Partial copies, inlining and behavioural comparisons remain local checks.

Keep reports private if repository names or function locations are sensitive. Findings are advisory. Exit code 2 indicates invalid input or an incomplete audit, including unreadable repositories or syntax unsupported by the scanning interpreter. Check the errors before comparing reports. Large scans consume GitHub REST and GraphQL quota.
