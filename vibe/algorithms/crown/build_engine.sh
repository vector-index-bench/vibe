#!/usr/bin/env bash
# build_engine.sh — submission-grade engine build for the crown VIBE entry.
#
# Builds the three binaries the crown wrapper needs, from SOURCE, inside the
# VIBE container (their infra builds the image from the repo — no local
# binaries can be copied). ONE pinned source repo provides all three:
#
#   glove_engine  — yellow_phoenix root crate  (src/bin/glove_engine.rs; GloVe-200 + Yahoo-384)
#   pq_vamana     — yellow_phoenix root crate  (src/bin/pq_vamana.rs, graph builder)
#   coloc_build   — yellow_phoenix/coloc crate (per-edge colocation artifact builder)
#
# Source modes:
#   git   (DEFAULT — used by VIBE): clone the pinned public repo, checkout the
#         pinned ref. Update YP_ENGINE_REF at every release.
#   local (pre-submit testing): build from a local tree via YP_ENGINE_SRC.
#
# NOTE: image.def embeds this exact script via a quoted heredoc in %post
# (VIBE's install.sh copies only image.def into the build context).
#
# The genesis phrase is OPTIONAL (community builds need no passphrase);
# set YP_GENESIS_PHRASE at build time to watermark your own builds.
set -euo pipefail

CARGO="${CARGO:-$HOME/.cargo/bin/cargo}"
[ -x "$CARGO" ] || CARGO="$(command -v cargo)"
SRC_ROOT="${SRC_ROOT:-/src}"
DEST="${DEST:-/opt/crown}"

YP_ENGINE_REPO="${YP_ENGINE_REPO:-https://github.com/Alfredai2025/yellow_phoenix.git}"
YP_ENGINE_REF="${YP_ENGINE_REF:-c49e4d41acb15a05e3d039b2f7cd7473b7d5ba2e}"   # pinned: public release commit of Alfredai2025/yellow_phoenix (full hash)

SOURCE_MODE="${SOURCE_MODE:-git}"
YP_ENGINE_SRC="${YP_ENGINE_SRC:-/src/yellow_phoenix_host}"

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

echo "== building glove_engine + pq_vamana (yellow_phoenix root crate) =="
( cd "$YP" && "$CARGO" build --release --bin glove_engine --bin pq_vamana )
install -m 0755 "$YP/target/release/glove_engine" "$DEST/glove_engine"
install -m 0755 "$YP/target/release/pq_vamana" "$DEST/pq_vamana"

if [ -d "$YP/coloc" ]; then
    echo "== building coloc_build (coloc/ sub-crate — the per-edge colocation arm) =="
    ( cd "$YP/coloc" && "$CARGO" build --release )
    install -m 0755 "$YP/coloc/target/release/coloc_build" "$DEST/coloc_build"
else
    echo "WARN: coloc sub-crate not found — the engine will run without the coloc arm"
fi

echo "== engine build complete =="
ls -l "$DEST"
