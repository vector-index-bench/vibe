"""Crown fit() for VIBE: raw train (n,384) f32 -> champion-recipe index.
Lineage: fit_prep.py (t1_prep adaptation, seed 20261112) -> pq_vamana
(R32/L400/a1.05/passes2). Payload = the train file itself (no copy)."""
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PQ_VAMANA = os.environ.get("PQ_VAMANA_BIN", "/opt/crown/pq_vamana")


def build(X, data_dir, params):
    os.makedirs(data_dir, exist_ok=True)
    train = os.path.join(data_dir, "train.f32")
    X.astype("float32").tofile(train)
    n, d = X.shape
    subprocess.run(["python3", os.path.join(HERE, "fit_prep.py"), train, data_dir,
                    str(n), str(d)], check=True)
    # engine-loadable names (crown reads these from YP_DATA_DIR by default):
    out_graph = os.path.join(data_dir, "graph_crown_t.ypfl")
    subprocess.run([PQ_VAMANA, os.path.join(data_dir, "pq_codes.u8"),
                    os.path.join(data_dir, "pq_meta.json"), train, out_graph],
                   check=True)
    # rerank payload: the train file IS the payload; engine expects this name
    plink = os.path.join(data_dir, "payload_677k.f32")
    if not os.path.exists(plink):
        os.symlink(train, plink)
    json.dump({"n": n, "d": d, "params": params}, open(os.path.join(data_dir, "fit_meta.json"), "w"))
    return out_graph
