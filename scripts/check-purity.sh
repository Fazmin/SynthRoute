#!/usr/bin/env bash
# Enforces the workspace's pure-Rust rule by inspecting the resolved dependency graph.
#
#   Pure crates: nothing that compiles or binds native code, on any target.
#   Store and app: libsqlite3-sys is the only crate allowed to build C.
#
# Dev-dependencies are excluded because they never ship. Never pass
# --all-features here or in builds: it would enable ndarray's BLAS option.
set -euo pipefail
cd "$(dirname "$0")/.."

PURE_CRATES=(synthroute-core synthroute-stats synthroute-nn synthroute-eval synthroute synthroute-cli)
TARGETS=(aarch64-apple-darwin x86_64-apple-darwin x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu x86_64-pc-windows-msvc)

# Crates whose presence means native code is compiled or generated.
BUILDERS='cc|cmake|bindgen|cxx|cxx-build|nasm-rs|autotools|libsqlite3-sys'
# "-sys" crates that are pure Rust declarations of OS or web APIs, with no C build.
SYS_ALLOW='windows-sys|linux-raw-sys|js-sys|web-sys|objc2-.*-sys|objc-sys|block-sys|dispatch-sys'

failures=0

crate_names() {
    cargo tree -p "$1" --target "$2" -e normal,build --prefix none --format '{p}' 2>/dev/null \
        | awk '{print $1}' | sort -u
}

for crate in "${PURE_CRATES[@]}"; do
    before=$failures
    for target in "${TARGETS[@]}"; do
        names="$(crate_names "$crate" "$target")"
        if [[ -z "$names" ]]; then
            echo "FAIL  $crate [$target]: could not resolve the dependency tree"
            failures=$((failures + 1))
            continue
        fi
        bad="$(grep -E "^(${BUILDERS})$" <<<"$names" || true)"
        sys="$(grep -E -- '-sys$' <<<"$names" | grep -Ev "^(${SYS_ALLOW})$" || true)"
        if [[ -n "$bad" || -n "$sys" ]]; then
            echo "FAIL  $crate [$target]: native code dependencies:" $bad $sys
            failures=$((failures + 1))
        fi
    done
    [[ "$failures" -eq "$before" ]] && echo "ok    $crate"
done

# In the app, cc may only be reached through libsqlite3-sys. macOS is the only
# platform the app is built and tested on, so it is the target checked here.
for crate in synthroute-store synthroute-app; do
    before=$failures
    target=aarch64-apple-darwin
    if cc_tree="$(cargo tree -p "$crate" --target "$target" -e normal,build -i cc --prefix depth --format '{p}' 2>/dev/null)"; then
        parents="$(grep -E '^1' <<<"$cc_tree" | sed -E 's/^1//' | awk '{print $1}' | sort -u || true)"
        if [[ -n "$parents" && "$parents" != "libsqlite3-sys" ]]; then
            echo "FAIL  $crate [$target]: cc is reached through:" $parents
            failures=$((failures + 1))
        fi
    fi
    names="$(crate_names "$crate" "$target")"
    extra="$(grep -E '^(cmake|bindgen|cxx|cxx-build|nasm-rs|autotools)$' <<<"$names" || true)"
    if [[ -n "$extra" ]]; then
        echo "FAIL  $crate [$target]: disallowed native build tools:" $extra
        failures=$((failures + 1))
    fi
    [[ "$failures" -eq "$before" ]] && echo "ok    $crate (C allowed only in libsqlite3-sys)"
done

if [[ "$failures" -gt 0 ]]; then
    echo "purity check FAILED with $failures problem(s)"
    exit 1
fi
echo "purity check passed"
