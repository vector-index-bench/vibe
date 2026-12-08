#!/usr/bin/env bash
# build_engine.sh — submission-grade engine build for the crown VIBE entry.
#
# Builds the three binaries the crown wrapper needs, from SOURCE, inside the
# VIBE container (their infra builds the image from the repo — no local
# binaries can be copied). ONE pinned source repo provides all three:
#
#   glove_engine  — yellow_phoenix root crate  (src/bin/glove_engine.rs)
#   pq_vamana     — yellow_phoenix root crate  (src/bin/pq_vamana.rs, graph builder)
#   crown         — yellow_phoenix/crown crate (the yahoo walk engine; standalone)
#
# Source modes:
#   git   (DEFAULT — used by VIBE): clone the pinned public repo, checkout the
#         pinned ref. Update YP_ENGINE_REF at every release (see TODO).
#   local (pre-submit testing): build from a local tree via YP_ENGINE_SRC;
#         set CROWN_SRC to override the crown crate location (default
#         $YP/crown — for testing from a tree without the crown subdir).
#
# The genesis phrase is OPTIONAL (community builds need no passphrase);
# set YP_GENESIS_PHRASE at build time to watermark your own builds.
set -euo pipefail

CARGO="${CARGO:-$HOME/.cargo/bin/cargo}"
[ -x "$CARGO" ] || CARGO="$(command -v cargo)"
SRC_ROOT="${SRC_ROOT:-/src}"
DEST="${DEST:-/opt/crown}"

YP_ENGINE_REPO="${YP_ENGINE_REPO:-https://github.com/Alfredai2025/yellow_phoenix.git}"
YP_ENGINE_REF="${YP_ENGINE_REF:-79b19a12aa91faffeec64f13d2e95d0837be9a61}"   # pinned: public release commit of Alfredai2025/yellow_phoenix (full hash)

SOURCE_MODE="${SOURCE_MODE:-git}"
YP_ENGINE_SRC="${YP_ENGINE_SRC:-/src/yellow_phoenix_host}"
CROWN_SRC="${CROWN_SRC:-}"                  # local-mode crown-crate override

mkdir -p "$DEST" "$SRC_ROOT"
rm -rf "$SRC_ROOT/yellow_phoenix"

if [ "$SOURCE_MODE" = "git" ]; then
    echo "== source mode: git (pinned) =="
    git clone --filter=blob:none "$YP_ENGINE_REPO" "$SRC_ROOT/yellow_phoenix"
    git -C "$SRC_ROOT/yellow_phoenix" checkout "$YP_ENGINE_REF"
else
    echo "== source mode: local (pre-submit test) =="
    cp -a "$YP_ENGINE_SRC" "$SRC_ROOT/yellow_phoenix"
fi
YP="$SRC_ROOT/yellow_phoenix"

CROWN_DIR="$YP/crown"
[ -n "$CROWN_SRC" ] && CROWN_DIR="$CROWN_SRC"

echo "== building glove_engine + pq_vamana (yellow_phoenix root crate) =="
( cd "$YP" && "$CARGO" build --release --bin glove_engine --bin pq_vamana )
install -m 0755 "$YP/target/release/glove_engine" "$DEST/glove_engine"
install -m 0755 "$YP/target/release/pq_vamana" "$DEST/pq_vamana"

if [ -d "$YP/coloc" ]; then
    echo "== building coloc_build (coloc/ sub-crate — the +47% per-edge colocation arm) =="
    ( cd "$YP/coloc" && "$CARGO" build --release )
    install -m 0755 "$YP/coloc/target/release/coloc_build" "$DEST/coloc_build"
else
    echo "WARN: coloc sub-crate not found — the engine will run without the coloc arm"
fi

if [ -d "$CROWN_DIR" ]; then
    echo "== building crown ($CROWN_DIR) =="
    ( cd "$CROWN_DIR" && "$CARGO" build --release )
    install -m 0755 "$CROWN_DIR/target/release/crown" "$DEST/crown"
else
    echo "WARN: crown crate not found at $CROWN_DIR — skipping crown binary"
fi

echo "== engine build complete =="
ls -l "$DEST"
