"""Crown family -> VIBE module (ONE module, per-dataset profiles, runtime N/D).

Profiles:
  - glove-200-cosine: the GENERAL `glove_engine` binary (runtime n/d from the
    data files). fit() row-normalizes the RAW hdf5 train (cosine = IP on
    normalized) and runs the fit_prep -> pq_vamana -> coloc_build chain
    (champion R32/L400/a1.05/p2 h2+ssg f32 recipe + ITQ encoder).
  - yahoo-minilm-384-normalized: the SAME `glove_engine` binary (generic-d
    runtime-d SIMD + per-edge coloc for any d % 4 == 0) on the crown-t1 QR
    encoder + R32/L400/a1.05/p2 f32 graph.

Runtime index artifacts are written to a fresh tempdir under os.getcwd()
(writable inside VIBE's read-only Singularity/Apptainer image), never /opt.
YP_PREBUILT_DIR / YP_GLOVE_DATA / YP_DATA_DIR remain optional local overrides.

Query path: persistent serve mode via the prepared-query hooks (prepare
untimed; the timed unit is one pipe round-trip; ids only, k=count).
RERANK=1 is ALWAYS set: the exact-rerank stage is load-bearing for the
official recall basis. Queries are row-normalized wrapper-side when the
profile says so (the hdf5 test rows are RAW for cosine datasets).
"""
import json
import os
import subprocess
import tempfile

import numpy as np

from ..base.module import BaseANN

# profile key: (metric, d) resolved in fit(); "engine" selects the binary.
PROFILES = {
    ("cosine", 200): {
        "name": "glove",
        "bin_env": "GLOVE_ENGINE_BIN",
        "bin_default": "/opt/crown/glove_engine",
        "data_env": "YP_GLOVE_DATA",
        "ef_default": 5120,
        "build": {"R": 32, "L": 400, "alpha": 1.05, "passes": 2,
                  "select": "h2", "ssg": 1},  # CHAMPION RECIPE (manifest law:
                  # select=h2 + ssg=1 — building the base recipe here costs
                  # ~4 recall points and misses the >=0.95 claim)
        "normalize": True,
        "encoder": "itq",  # PHASE 2 remedy: the campaign encoder (random-QR
        # measured 0.908 < 0.95 floor; ITQ is the champion lineage)
        "coloc": True,  # per-edge colocation arm (the +47% config) — built
        # by fit() (item 3) and armed when <data>/coloc2bit.bin exists
    },
    ("normalized", 384): {
        "name": "yahoo",
        "bin_env": "GLOVE_ENGINE_BIN",
        "bin_default": "/opt/crown/glove_engine",
        "data_env": "YP_DATA_DIR",
        "ef_default": 256,
        "build": {"R": 32, "L": 400, "alpha": 1.05, "passes": 2},
        "normalize": False,  # official yahoo-minilm-384-normalized is already unit-norm
        "encoder": "qr",  # the rehearsed crown-t1 yahoo path (edge_fnv 232f16ac03727ae1)
        "coloc": True,  # GENERIC-D coloc (greedy_dyn_coloc, d % 4 == 0): 244 -> 590.2 VM QPS
    },
}


class Crown(BaseANN):
    def __init__(self, metric, R=None, L=None, alpha=None, passes=None):
        # Legacy build args (R/L/alpha/passes) are accepted for config
        # compatibility (the S5 yahoo config passes them); the per-dataset
        # profile carries the build recipe — explicit args override it.
        self.metric = metric
        self.build_override = {
            k: v for k, v in (("R", R), ("L", L), ("alpha", alpha), ("passes", passes))
            if v is not None
        }
        self.profile = None  # resolved in fit() from (metric, d)
        self.ef = None
        self._n = None
        self._proc = None
        self._srv_k = None

    # ---- fit ----
    def fit(self, X):
        X = np.asarray(X, dtype=np.float32)
        n, d = X.shape
        self._n = n
        key = (self.metric, d)
        if key not in PROFILES:
            raise RuntimeError(
                f"crown wrapper: no profile for (metric={self.metric}, d={d}) — "
                f"known: {sorted(PROFILES)}"
            )
        self.profile = PROFILES[key]
        prebuilt = os.environ.get("YP_PREBUILT_DIR")
        if prebuilt:
            # Rehearsal short-circuit (documented): use prebuilt engine-loadable
            # artifacts (symlink view). The full build chain below is the
            # submission path; prebuilt exists so harness rehearsals don't
            # re-burn hours of build time.
            self.data = prebuilt
        else:
            if self.profile["normalize"]:
                # X2: cosine datasets store RAW vectors; cosine == IP on
                # row-normalized (faiss normalize_L2 pattern). The rerank
                # payload must be the normalized train.
                norms = np.linalg.norm(X, axis=1)
                norms[norms == 0] = 1.0
                X = (X / norms[:, None]).astype(np.float32)
            # VIBE runs `singularity exec` without --writable: /opt is read-only
            # squashfs. Build the index in a fresh workdir under the writable
            # invocation directory (same pattern as pag/diskann/ngt/svs).
            self.data = os.environ.get(self.profile["data_env"]) or tempfile.mkdtemp(
                prefix=f"crown_{self.profile['name']}_", dir=os.getcwd())
            self._build(X, self.data)
        # colocation arm: on by default for profiles that support it, when the
        # artifact exists (built offline by coloc_build). Always re-point
        # GLOVE_COLOC at THIS dataset's artifact (never leak a prior dataset's
        # path into this engine, which would trip Coloc2::parse). YP_NO_COLOC=1
        # forces the turbo-OFF arm for A/B parity rehearsals.
        if self.profile.get("coloc") and os.environ.get("YP_NO_COLOC") != "1":
            coloc = os.path.join(self.data, "coloc2bit.bin")
            if os.path.exists(coloc):
                os.environ["GLOVE_COLOC"] = coloc
                os.environ.setdefault("GLOVE_HEAP4", "1")
            else:
                os.environ.pop("GLOVE_COLOC", None)
        else:
            os.environ.pop("GLOVE_COLOC", None)

    def _build(self, X, data):
        """Full build chain (base recipe): train.f32 -> fit_prep.py (rotation,
        est_meta, 2-bit codes, dn2, pq_codes) -> pq_vamana -> graph.ypfl ->
        payload link. Same lineage as the S5 yahoo lane (fit.py)."""
        os.makedirs(data, exist_ok=True)
        here = os.path.dirname(os.path.abspath(__file__))
        train = os.path.join(data, "train.f32")
        X.tofile(train)
        n, d = X.shape
        subprocess.run(
            ["python3", os.path.join(here, "fit_prep.py"), train, data, str(n), str(d)],
            check=True,
            env=dict(os.environ, YP_ENCODER=self.profile.get("encoder", "qr")),
        )
        pq_vamana = os.environ.get("PQ_VAMANA_BIN", "/opt/crown/pq_vamana")
        out_graph = os.path.join(data, "graph.ypfl")
        # PHASE 2 fix: the profile's build recipe reaches pq_vamana via its
        # env dials (the tune_runner pattern) — phase 1 omitted them (the
        # binary would fall back to its own defaults, a different graph).
        bp = dict(self.profile["build"])
        bp.update(self.build_override)
        benv = dict(
            os.environ,
            YP_R=str(int(bp.get("R", 32))),
            YP_L=str(int(bp.get("L", 400))),
            YP_ALPHA_MILLI=str(int(round(float(bp.get("alpha", 1.05)) * 1000))),
            YP_GF_PASSES=str(int(bp.get("passes", 2))),
            # 2026-12-04 (case-closed fix): construction distance mode reaches
            # pq_vamana — f32 = champion mode (exact); unset fell to the d2
            # default = the 4pt glove leak (bit-exact-proven 2026-12-04).
            YP_PRUNE_MODE=str(bp.get("prune_mode", "f32")),
        )
        # 2026-12-07 (champion-recipe fix, VIBE rulebook audit): the selection
        # dials reach pq_vamana only when the profile defines them (verified in
        # pq_vamana.rs: SELECT is compared =="h2", SSG is parsed as a number —
        # conditional export keeps unset dials truly unset).
        if bp.get("select"):
            benv["YP_GF_SELECT"] = str(bp["select"])
        if bp.get("ssg") is not None:
            benv["YP_GF_SSG"] = str(bp["ssg"])
        subprocess.run(
            [pq_vamana, os.path.join(data, "pq_codes.u8"),
             os.path.join(data, "pq_meta.json"), train, out_graph],
            check=True, env=benv,
        )
        # PHASE 2 item 3: fold the per-edge colocation artifact into fit()
        # (profile flag; default on where banked). coloc_build is
        # runtime-d; failure is loud but non-fatal (the engine arms coloc
        # only when the artifact exists).
        if self.profile.get("coloc"):
            coloc_build = os.environ.get(
                "COLOC_BUILD_BIN", "/opt/crown/coloc_build")
            coloc_path = os.path.join(data, "coloc2bit.bin")
            # Never leave a stale coloc artifact from an earlier build in a
            # reused YP_*_DATA dir: a failed coloc_build must fall back cleanly.
            if os.path.exists(coloc_path):
                os.remove(coloc_path)
            try:
                subprocess.run(
                    [coloc_build, out_graph, os.path.join(data, "codes2bit.u8"),
                     os.path.join(data, "dec_norm2.f32"),
                     coloc_path],
                    check=True, env=dict(os.environ),
                )
            except Exception as ex:
                print(f"[crown fit] WARNING: coloc_build failed ({ex}) — "
                      f"the engine will run without the coloc arm")
        payload = os.path.join(data, "payload.f32")
        if not os.path.exists(payload):
            os.symlink(train, payload)
        # codes2bit.u8 / dec_norm2.f32 / est_meta.json / rot_P.f32 are written
        # by fit_prep.py under these exact engine-loadable names.
        with open(os.path.join(data, "fit_meta.json"), "w") as fh:
            json.dump({"n": n, "d": d, "metric": self.metric,
                       "params": self.profile["build"]}, fh)

    # ---- query args ----
    def set_query_arguments(self, ef):
        self.ef = int(ef)
        self._kill_server()

    # ---- prepared-query hooks (prepare untimed; run_prepared timed) ----
    def _kill_server(self):
        p = getattr(self, "_proc", None)
        if p is not None and p.poll() is None:
            try:
                p.stdin.close()
                p.wait(timeout=30)
            except Exception:
                p.kill()
        self._proc = None

    def _ensure_server(self, count):
        p = getattr(self, "_proc", None)
        if p is None or p.poll() is not None or getattr(self, "_srv_k", None) != count:
            self._kill_server()
            binary = os.environ.get(self.profile["bin_env"], self.profile["bin_default"])
            env = dict(
                os.environ,
                EF=str(self.ef if self.ef is not None else self.profile["ef_default"]),
                RERANK="1",
                K_OUT=str(count),
            )
            self._proc = subprocess.Popen(
                [binary, "serve", self.data],
                env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            )
            self._srv_k = count

    def prepare_query(self, v, count):
        self._ensure_server(count)
        v = np.asarray(v, dtype=np.float32)
        if self.profile["normalize"]:
            nrm = float(np.linalg.norm(v))
            if nrm > 0:
                v = (v / nrm).astype(np.float32)
        self._pending = np.ascontiguousarray(v, dtype=np.float32)

    def run_prepared_query(self):
        self._proc.stdin.write(self._pending.tobytes())
        self._proc.stdin.flush()
        raw = self._proc.stdout.read(self._srv_k * 4)
        if len(raw) != self._srv_k * 4:
            raise RuntimeError(
                f"crown engine pipe closed early: got {len(raw)}/{self._srv_k * 4} bytes")
        self._presult = np.frombuffer(raw, dtype=np.uint32).astype(np.int64)

    def get_prepared_query_results(self):
        # The engine zero-pads short candidate lists with u32::MAX; filter
        # sentinels so VIBE's untimed X_train[candidates] never goes out of range.
        res = self._presult
        if self._n is not None:
            res = res[res < self._n]
        return res

    # ---- non-prepared fallbacks (not used by the CPU runner; kept for API) ----
    def query(self, v, n):
        self.prepare_query(v, n)
        self.run_prepared_query()
        return self.get_prepared_query_results()

    def __str__(self):
        p = self.profile or {}
        prof = p.get("name", "unfitted")
        b = dict(p.get("build", {}))
        b.update(self.build_override)
        return (f"Crown(profile={prof}, ef={self.ef}, rerank=f32, "
                f"encoder={p.get('encoder', '-')}, coloc={p.get('coloc', False)}, "
                f"normalize={p.get('normalize', False)}, "
                f"build=R{b.get('R')}/L{b.get('L')}/a{b.get('alpha')}/p{b.get('passes')}"
                f"/sel{b.get('select', '-')}/ssg{b.get('ssg', '-')}/prune-f32)")
