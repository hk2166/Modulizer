#!/usr/bin/env bash
# Build the VoiceForge Python sidecar with PyInstaller.
#
# Output: dist/voiceforge-sidecar/voiceforge-sidecar
# Tauri expects it at: src-tauri/binaries/voiceforge-sidecar-<TARGET_TRIPLE>
#
# Usage:
#   ./scripts/build_sidecar.sh              # build only
#   ./scripts/build_sidecar.sh --install    # build + copy into Tauri binaries dir
#
# Requires: venv/bin/pyinstaller (pip install pyinstaller)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ok()   { printf '\033[32m✓\033[0m %s\n' "$1"; }
info() { printf '\033[36m›\033[0m %s\n' "$1"; }
fail() { printf '\033[31m✗\033[0m %s\n' "$1" >&2; exit 1; }

[[ -d "$REPO_ROOT/venv" ]] || fail "venv missing — run ./scripts/setup.sh first."
source "$REPO_ROOT/venv/bin/activate"

command -v pyinstaller >/dev/null 2>&1 || fail "pyinstaller not found. Run: pip install pyinstaller==6.11.0"

# ── Preflight: PyInstaller needs the Python SHARED library ─────────
# A -minimal / statically-built Python (no libpython3.X.so) makes PyInstaller
# fail deep in Analysis with PythonLibraryNotFoundError. Catch it early with a
# clear fix instead. Must match the EXACT version (e.g. libpython3.11.so, not
# the system's default 3.10).
PYVER=$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
if ! python -c "
import sysconfig, glob, os, sys
libdir = sysconfig.get_config_var('LIBDIR') or ''
patt = os.path.join(libdir, 'libpython${PYVER}.so*')
sys.exit(0 if glob.glob(patt) else 1)
" 2>/dev/null; then
    if ! /sbin/ldconfig -p 2>/dev/null | grep -q "libpython${PYVER}.so"; then
        fail "Python shared library (libpython${PYVER}.so) not found.
    PyInstaller can't bundle the interpreter without it.
    On Debian/Ubuntu:  sudo apt-get install -y libpython${PYVER}
    (your Python appears to be a '-minimal' build that omits the shared lib)."
    fi
fi

# ── Build ──────────────────────────────────────────────────────────
info "Building Python sidecar…"
pyinstaller voiceforge.spec \
  --noconfirm \
  --clean \
  --distpath dist

BINARY="$REPO_ROOT/dist/voiceforge-sidecar/voiceforge-sidecar"
[[ -f "$BINARY" ]] || fail "Build failed — binary not found at $BINARY"
ok "Sidecar built: $(du -sh "$BINARY" | cut -f1)"

# ── Copy to Tauri binaries dir ─────────────────────────────────────
if [[ "${1:-}" == "--install" ]]; then
    # Detect the Rust target triple
    TARGET=$(rustup show active-toolchain | grep -oP '[\w]+-[\w]+-[\w]+(?=-)' | head -1 || rustc -vV | grep host | awk '{print $2}')
    DEST="$REPO_ROOT/src-tauri/binaries/voiceforge-sidecar-$TARGET"

    info "Copying to $DEST"
    mkdir -p "$(dirname "$DEST")"
    cp -r "$REPO_ROOT/dist/voiceforge-sidecar" "$(dirname "$DEST")/voiceforge-sidecar-$TARGET"
    # Tauri wants a symlink at the exact triple-suffixed path pointing to the exe
    ln -sf "voiceforge-sidecar-$TARGET/voiceforge-sidecar" "$DEST"

    ok "Installed to src-tauri/binaries/"
fi

echo
ok "Done. Run './scripts/build_app.sh' to build the full Tauri installer."
