"""Unit tests for the Crown VIBE entry (GloVe-200 + Yahoo-384 glove_engine + coloc).

Runs BOTH inside the real VIBE repo (`python3 -m unittest vibe.algorithms.crown.test_yahoo_coloc`)
and standalone on Mac (stubs `BaseANN` when `vibe.algorithms.base` is absent).
Subprocesses in wrapper tests are mocked — 0 heavy work, 0 tokens, tempdirs only.
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

ENTRY_DIR = Path(__file__).resolve().parent


def _load_module():
    try:
        from vibe.algorithms.crown import module as m
        return m
    except Exception:
        # Standalone load (Mac staging tree without the full VIBE repo).
        for name in ("vibe", "vibe.algorithms", "vibe.algorithms.base", "vibe.algorithms.base.module"):
            if name not in sys.modules:
                pkg = types.ModuleType(name)
                pkg.__path__ = []
                sys.modules[name] = pkg

        class BaseANN:
            pass

        sys.modules["vibe.algorithms.base.module"].BaseANN = BaseANN
        pkg_dir = str(ENTRY_DIR)
        pkg = types.ModuleType("vibe.algorithms.crown")
        pkg.__path__ = [pkg_dir]
        sys.modules["vibe.algorithms.crown"] = pkg
        import importlib
        return importlib.import_module("vibe.algorithms.crown.module")


m = _load_module()


class YahooColocProfileTest(unittest.TestCase):
    def setUp(self):
        self._saved_env = dict(os.environ)
        self._saved_cwd = os.getcwd()
        for k in ("GLOVE_COLOC", "GLOVE_HEAP4", "YP_NO_COLOC", "YP_PREBUILT_DIR",
                  "YP_DATA_DIR", "YP_GLOVE_DATA", "YP_GF_SELECT", "YP_GF_SSG"):
            os.environ.pop(k, None)

    def tearDown(self):
        os.chdir(self._saved_cwd)
        os.environ.clear()
        os.environ.update(self._saved_env)

    def test_yahoo_profile_uses_glove_engine_and_coloc(self):
        p = m.PROFILES[("normalized", 384)]
        self.assertEqual(p["bin_env"], "GLOVE_ENGINE_BIN")
        self.assertEqual(p["bin_default"], "/opt/crown/glove_engine")
        self.assertNotIn("data_default", p)  # never default to read-only /opt
        self.assertTrue(p["coloc"])
        self.assertEqual(p["encoder"], "qr")
        self.assertFalse(p["normalize"])
        self.assertEqual(p["ef_default"], 256)
        self.assertEqual(p["build"], {"R": 32, "L": 400, "alpha": 1.05, "passes": 2})

    def test_glove_profile_unchanged(self):
        p = m.PROFILES[("cosine", 200)]
        self.assertEqual(p["bin_env"], "GLOVE_ENGINE_BIN")
        self.assertNotIn("data_default", p)
        self.assertEqual(p["build"]["select"], "h2")
        self.assertEqual(p["build"]["ssg"], 1)
        self.assertEqual(p["encoder"], "itq")
        self.assertTrue(p["normalize"])
        self.assertTrue(p["coloc"])

    def test_fit_arms_coloc_and_never_leaks_stale_path(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            Path(d1, "coloc2bit.bin").write_bytes(b"CLOC")
            Path(d2, "coloc2bit.bin").write_bytes(b"CLOC")
            X = np.ones((4, 384), dtype=np.float32)

            os.environ["YP_PREBUILT_DIR"] = d1
            alg = m.Crown("normalized")
            alg.fit(X)
            self.assertEqual(os.environ.get("GLOVE_COLOC"), os.path.join(d1, "coloc2bit.bin"))
            self.assertEqual(os.environ.get("GLOVE_HEAP4"), "1")

            os.environ["YP_PREBUILT_DIR"] = d2
            alg2 = m.Crown("normalized")
            alg2.fit(X)
            self.assertEqual(os.environ.get("GLOVE_COLOC"), os.path.join(d2, "coloc2bit.bin"))

            os.environ["YP_NO_COLOC"] = "1"
            alg3 = m.Crown("normalized")
            alg3.fit(X)
            self.assertNotIn("GLOVE_COLOC", os.environ)

    def test_fit_defaults_to_writable_cwd_not_opt(self):
        with tempfile.TemporaryDirectory() as td:
            os.chdir(td)
            alg = m.Crown("normalized")
            with mock.patch.object(alg, "_build") as b:
                alg.fit(np.ones((4, 384), dtype=np.float32))
            self.assertTrue(os.path.realpath(alg.data).startswith(os.path.realpath(td) + os.sep), alg.data)
            self.assertFalse(alg.data.startswith("/opt"), alg.data)
            self.assertTrue(os.path.isdir(alg.data))
            self.assertEqual(alg._n, 4)
            b.assert_called_once()

    def test_build_chain_qr_champion_recipe_and_coloc(self):
        with tempfile.TemporaryDirectory() as d:
            os.environ["YP_DATA_DIR"] = d
            X = np.ones((16, 384), dtype=np.float32)
            calls = []

            def fake_run(cmd, check=True, env=None):
                calls.append((cmd, env))
                if "coloc_build" in cmd[0]:
                    Path(cmd[4]).write_bytes(b"CLOC")
                return mock.Mock(returncode=0)

            alg = m.Crown("normalized")
            with mock.patch.object(m.subprocess, "run", side_effect=fake_run):
                alg.fit(X)

            self.assertEqual(len(calls), 3)
            prep_cmd, prep_env = calls[0]
            self.assertTrue(prep_cmd[1].endswith("fit_prep.py"))
            self.assertEqual(prep_env["YP_ENCODER"], "qr")

            pq_cmd, pq_env = calls[1]
            self.assertEqual(pq_cmd[0], "/opt/crown/pq_vamana")
            self.assertEqual(pq_env["YP_R"], "32")
            self.assertEqual(pq_env["YP_L"], "400")
            self.assertEqual(pq_env["YP_ALPHA_MILLI"], "1050")
            self.assertEqual(pq_env["YP_GF_PASSES"], "2")
            self.assertEqual(pq_env["YP_PRUNE_MODE"], "f32")
            self.assertNotIn("YP_GF_SELECT", pq_env)
            self.assertNotIn("YP_GF_SSG", pq_env)

            cc_cmd, _ = calls[2]
            self.assertEqual(cc_cmd[0], "/opt/crown/coloc_build")
            self.assertEqual(cc_cmd[2:], [
                os.path.join(d, "codes2bit.u8"),
                os.path.join(d, "dec_norm2.f32"),
                os.path.join(d, "coloc2bit.bin"),
            ])
            self.assertTrue(os.path.islink(os.path.join(d, "payload.f32")))
            self.assertEqual(os.environ.get("GLOVE_COLOC"), os.path.join(d, "coloc2bit.bin"))

    def test_stale_coloc_removed_when_coloc_build_fails(self):
        with tempfile.TemporaryDirectory() as d:
            os.environ["YP_DATA_DIR"] = d
            stale = Path(d, "coloc2bit.bin")
            stale.write_bytes(b"STALE_FROM_OLD_GRAPH")

            def fake_run(cmd, check=True, env=None):
                if "coloc_build" in cmd[0]:
                    raise subprocess.CalledProcessError(1, cmd)
                return mock.Mock(returncode=0)

            alg = m.Crown("normalized")
            with mock.patch.object(m.subprocess, "run", side_effect=fake_run):
                alg.fit(np.ones((16, 384), dtype=np.float32))

            self.assertFalse(stale.exists(), "stale coloc2bit.bin must be deleted before rebuild")
            self.assertNotIn("GLOVE_COLOC", os.environ)

    def test_serve_launches_glove_engine_rerank(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "coloc2bit.bin").write_bytes(b"CLOC")
            fake_bin = os.path.join(d, "fake_glove_engine")
            os.environ["YP_PREBUILT_DIR"] = d
            os.environ["GLOVE_ENGINE_BIN"] = fake_bin
            alg = m.Crown("normalized")
            alg.fit(np.ones((4, 384), dtype=np.float32))
            alg.set_query_arguments(256)

            proc = mock.Mock()
            proc.poll.return_value = None
            with mock.patch.object(m.subprocess, "Popen", return_value=proc) as pop:
                alg.prepare_query(np.ones(384, dtype=np.float32), 100)
                args, kwargs = pop.call_args
                self.assertEqual(args[0], [fake_bin, "serve", d])
                self.assertEqual(kwargs["env"]["EF"], "256")
                self.assertEqual(kwargs["env"]["RERANK"], "1")
                self.assertEqual(kwargs["env"]["K_OUT"], "100")
                self.assertEqual(kwargs["env"]["GLOVE_COLOC"], os.path.join(d, "coloc2bit.bin"))

    def test_sentinel_ids_filtered_and_short_read_raises(self):
        alg = m.Crown("normalized")
        alg._n = 4
        alg._srv_k = 3
        alg._proc = mock.Mock()
        alg._pending = np.zeros(384, dtype=np.float32)

        packed = np.array([1, 2, 0xFFFFFFFF], dtype=np.uint32).tobytes()
        alg._proc.stdout.read.return_value = packed
        alg.run_prepared_query()
        self.assertEqual(alg.get_prepared_query_results().tolist(), [1, 2])

        alg._proc.stdout.read.return_value = b"\x00" * 8  # engine died mid-frame
        with self.assertRaisesRegex(RuntimeError, "pipe closed early"):
            alg.run_prepared_query()

    def test_str_records_all_result_affecting_params(self):
        with tempfile.TemporaryDirectory() as d:
            os.environ["YP_PREBUILT_DIR"] = d
            alg = m.Crown("normalized", L=300)
            alg.fit(np.ones((4, 384), dtype=np.float32))
            alg.set_query_arguments(256)
            s = str(alg)
            for token in ("profile=yahoo", "ef=256", "encoder=qr", "coloc=True",
                          "normalize=False", "R32/L300/a1.05/p2", "prune-f32"):
                self.assertIn(token, s)

    def test_config_yml_splits_metrics_and_grids(self):
        cfg = yaml.safe_load((ENTRY_DIR / "config.yml").read_text())
        self.assertNotIn("any", cfg["float"])
        cos = cfg["float"]["cosine"][0]
        nrm = cfg["float"]["normalized"][0]
        self.assertEqual(cos["name"], "crown")
        self.assertEqual(nrm["name"], "crown")
        self.assertEqual(cos["run_groups"]["base"]["query_args"]["ef"],
                         [128, 256, 4608, 5120, 5632])
        self.assertEqual(nrm["run_groups"]["base"]["query_args"]["ef"],
                         [128, 160, 176, 192, 208, 224, 256, 320])
        for entry in (cos, nrm):
            self.assertTrue(set(entry["tags"]) <= {"graph", "clustering", "tree", "hashing", "quantization"})
            n_combos = len(entry["run_groups"]["base"]["query_args"]["ef"])
            self.assertLess(n_combos, 60)

    def test_image_def_self_contained_and_in_sync(self):
        text = (ENTRY_DIR / "image.def").read_text()
        self.assertNotIn("%files", text)
        self.assertIn("COLOC_BUILD_BIN=/opt/crown/coloc_build", text)
        self.assertIn("--default-toolchain 1.100.0", text)
        self.assertLess(text.index("mkdir -p /opt/crown"), text.index("cat > /opt/crown/build_engine.sh"))
        # Apptainer copies %post verbatim (no dedent): heredoc body + EOF must be column 0.
        start = text.index("cat > /opt/crown/build_engine.sh <<'EOF'\n") + len("cat > /opt/crown/build_engine.sh <<'EOF'\n")
        end = text.index("\nEOF\n", start) + 1
        embedded = text[start:end]
        self.assertEqual(embedded, (ENTRY_DIR / "build_engine.sh").read_text())
        self.assertIn("\nEOF\n    chmod +x /opt/crown/build_engine.sh\n    bash /opt/crown/build_engine.sh\n", text)
        self.assertNotIn("/root/", embedded)
        self.assertNotIn("/Users/", embedded)

    def test_fit_prep_closes_json_handles(self):
        with tempfile.TemporaryDirectory() as td:
            rng = np.random.default_rng(7)
            X = rng.standard_normal((32, 32)).astype(np.float32)
            train = os.path.join(td, "train.f32")
            X.tofile(train)
            env = dict(os.environ, PYTHONWARNINGS="error::ResourceWarning")
            r = subprocess.run(
                [sys.executable, str(ENTRY_DIR / "fit_prep.py"), train, td, "32", "32"],
                capture_output=True, text=True, env=env, timeout=60,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("ResourceWarning", r.stderr)
            self.assertEqual(json.loads(Path(td, "est_meta.json").read_text())["d"], 32)
            self.assertEqual(json.loads(Path(td, "pq_meta.json").read_text())["groups"], 8)


if __name__ == "__main__":
    unittest.main()
