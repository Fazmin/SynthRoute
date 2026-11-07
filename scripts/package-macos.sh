#!/usr/bin/env bash
# Builds SynthRoute.app in target/package, signed for this Mac only (ad hoc). This doesn't
# notarize it, so another Mac would need to approve it by hand. It changes nothing outside
# the target folder.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "This script builds a macOS app, so it only runs on macOS." >&2
    exit 1
fi

version="$(cargo metadata --no-deps --format-version 1 \
    | sed -E 's/.*"name":"synthroute-app","version":"([^"]+)".*/\1/')"
cargo build --release -p synthroute-app

app="target/package/SynthRoute.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp target/release/synthroute-app "$app/Contents/MacOS/SynthRoute"

cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>SynthRoute</string>
    <key>CFBundleDisplayName</key><string>SynthRoute</string>
    <key>CFBundleIdentifier</key><string>local.synthroute.app</string>
    <key>CFBundleVersion</key><string>${version}</string>
    <key>CFBundleShortVersionString</key><string>${version}</string>
    <key>CFBundleExecutable</key><string>SynthRoute</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>LSMinimumSystemVersion</key><string>11.0</string>
    <key>NSHighResolutionCapable</key><true/>
    <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
</dict>
</plist>
PLIST

codesign --force --deep --sign - "$app"
codesign --verify --deep "$app"
echo "Built $app"
