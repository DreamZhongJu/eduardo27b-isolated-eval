"""T-035 inbox #7: why the Stage 1 sampler dry run differs from the problems actually drawn in training.

CPU only, read-only. Prints counts, config differences and veRL code lines; never problem text.

usage: python sampler_order_probe.py BASE PILOT_RUN_DIR T026_RUN_DIR
Tries several hypotheses and reports, per hypothesis, how many of the pilot's actual 16 source ids
per step (steps 1-3) it reproduces:
  H0  Stage 1 dry run (composed config, first pass over the sampler)
  H1  config resolved by the pilot run itself (if a saved .hydra/config.yaml is found)
  H2  H0's sampler, second pass (sampler consumed once before training)
  H3  H0 with data.seed in {0, 1, 42, 1234}
  H4  H0 with filter_overlong_prompts=False (and reports kept rows both ways)
If one hypothesis reproduces 16/16/16, the same recipe is applied to the T-026 data/config and
compared with the pilot.
"""
from __future__ import annotations

import copy
import glob
import inspect
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

BASE, PILOT, T026 = (Path(a) for a in sys.argv[1:4])
HERE = Path(__file__).resolve().parent
KIT = Path(os.environ.get("T035_KIT", str(HERE.parent.parent)))
REPO = BASE / "source" / "EduardoRL"
for p in (KIT, KIT / "training" / "a_group_pro5000", REPO):
    sys.path.insert(0, str(p))

from omegaconf import OmegaConf  # noqa: E402
import pro5000_config as pcfg  # noqa: E402
from training.routeA2_train.preflight_stage1 import _compose_verl_data_config  # noqa: E402
from verl.trainer import main_ppo  # noqa: E402
from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler  # noqa: E402
from verl.utils import hf_processor, hf_tokenizer  # noqa: E402

TUTOR = Path(pcfg.TEACHER_MODEL_DEFAULT)
tok = hf_tokenizer(str(TUTOR), trust_remote_code=False)
proc = hf_processor(str(TUTOR), trust_remote_code=False, use_fast=True)


def actual_ids(run: Path) -> dict[int, set[str]]:
    out = {}
    for st in (1, 2, 3):
        f = run / "step-statistics" / f"{st}.json"
        if f.is_file():
            r = json.loads(f.read_text(encoding="utf-8"))
            out[st] = set(r.get("step_source_ids") or r.get("routeA_metrics", {}).get("source_ids") or [])
    return out


def build(data_cfg, data_dir: Path):
    ds = create_rl_dataset(
        data_paths=[str(data_dir / "train.parquet")], data_config=data_cfg, tokenizer=tok, processor=proc, is_train=True
    )
    return ds, create_rl_sampler(data_cfg, ds)


def ids_from(ds, order, bs: int) -> dict[int, set[str]]:
    out = {}
    for st in (1, 2, 3):
        idxs = order[(st - 1) * bs: st * bs]
        out[st] = {str(ds.dataframe[int(i)]["extra_info"].get("source_id") or "") for i in idxs}
    return out


def overlap(a: dict, b: dict) -> str:
    return "/".join(str(len(a.get(s, set()) & b.get(s, set()))) for s in (1, 2, 3))


def find_resolved(run: Path):
    cands = sorted(glob.glob(str(run / "**" / ".hydra" / "config.yaml"), recursive=True))
    cands += sorted(glob.glob(str(run / "hydra-preflight" / "**" / "*.yaml"), recursive=True))
    for c in cands:
        try:
            cfg = OmegaConf.load(c)
            if "data" in cfg and "train_files" in cfg.data:
                return c, cfg
        except Exception:
            continue
    return None, None


def data_diff(a, b) -> list[str]:
    da = OmegaConf.to_container(a, resolve=False)
    db = OmegaConf.to_container(b, resolve=False)
    keys = sorted(set(da) | set(db))
    return [f"{k}: {da.get(k)!r} -> {db.get(k)!r}" for k in keys if da.get(k) != db.get(k)]


pilot = actual_ids(PILOT)
print(f"pilot_actual_ids_per_step: {[len(pilot.get(s, ())) for s in (1, 2, 3)]}")

cfg0 = _compose_verl_data_config(base=BASE, repo=REPO, tutor_model=TUTOR, data_dir=BASE / "data" / "routeA2_t035", reward_mode="simple")
bs = int(cfg0.data.train_batch_size)
ds0, samp0 = build(cfg0.data, BASE / "data" / "routeA2_t035")
first = list(iter(samp0))
second = list(iter(samp0))
print(f"H0 kept={len(ds0)} bs={bs} seed={cfg0.data.get('seed', None)} shuffle={cfg0.data.get('shuffle')} sampler={type(samp0).__name__} overlap={overlap(ids_from(ds0, first, bs), pilot)}")
print(f"H2 second_pass overlap={overlap(ids_from(ds0, second, bs), pilot)}")

results = {"H0": ids_from(ds0, first, bs), "H2": ids_from(ds0, second, bs)}
for seed in (0, 1, 42, 1234):
    c = copy.deepcopy(cfg0.data)
    OmegaConf.set_struct(c, False)
    c.seed = seed
    ds, s = build(c, BASE / "data" / "routeA2_t035")
    ids = ids_from(ds, list(iter(s)), bs)
    results[f"H3_seed{seed}"] = ids
    print(f"H3 seed={seed} kept={len(ds)} overlap={overlap(ids, pilot)}")

c = copy.deepcopy(cfg0.data)
OmegaConf.set_struct(c, False)
c.filter_overlong_prompts = False
ds4, s4 = build(c, BASE / "data" / "routeA2_t035")
results["H4"] = ids_from(ds4, list(iter(s4)), bs)
print(f"H4 filter_overlong=False kept={len(ds4)} overlap={overlap(results['H4'], pilot)}")

path1, cfg1 = find_resolved(PILOT)
print(f"H1 pilot_resolved_config={path1}")
if cfg1 is not None:
    print("H1 data diff (dry-run -> pilot resolved): " + json.dumps(data_diff(cfg0.data, cfg1.data), ensure_ascii=False)[:1500])
    try:
        ds1, s1 = build(cfg1.data, BASE / "data" / "routeA2_t035")
        results["H1"] = ids_from(ds1, list(iter(s1)), bs)
        print(f"H1 kept={len(ds1)} overlap={overlap(results['H1'], pilot)}")
    except Exception as exc:
        print(f"H1 build failed: {type(exc).__name__}: {str(exc)[:200]}")

path_t, cfg_t = find_resolved(T026)
print(f"T026_resolved_config={path_t}")
if cfg_t is not None and cfg1 is not None:
    print("T026 vs pilot data diff: " + json.dumps(data_diff(cfg_t.data, cfg1.data), ensure_ascii=False)[:1500])

print("--- veRL code lines (sampler / dataloader)")
for name, obj in (("create_rl_sampler", create_rl_sampler),):
    for i, ln in enumerate(inspect.getsource(obj).splitlines()):
        if any(k in ln for k in ("seed", "shuffle", "Generator", "Sampler", "sampler", "class_path")):
            print(f"  {name}:{i}: {ln.strip()[:150]}")
try:
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    src = inspect.getsource(RayPPOTrainer._create_dataloader).splitlines()
    for i, ln in enumerate(src):
        if any(k in ln for k in ("sampler", "seed", "shuffle", "StatefulDataLoader", "generator", "create_rl")):
            print(f"  _create_dataloader:{i}: {ln.strip()[:150]}")
except Exception as exc:
    print(f"  _create_dataloader: n/a ({type(exc).__name__})")
for i, ln in enumerate(inspect.getsource(main_ppo).splitlines()):
    if "create_rl_sampler(" in ln or "create_rl_dataset(" in ln or "train_sampler" in ln:
        print(f"  main_ppo:{i}: {ln.strip()[:150]}")

match = [k for k, v in results.items() if overlap(v, pilot) == "16/16/16"]
print(f"matching_hypotheses: {match}")
if match:
    k = match[0]
    data_t026 = BASE / "data" / "routeA_t026"
    c = copy.deepcopy(cfg1.data if (k == "H1" and cfg1 is not None) else cfg0.data)
    OmegaConf.set_struct(c, False)
    if k.startswith("H3_seed"):
        c.seed = int(k[len("H3_seed"):])
    if k == "H4":
        c.filter_overlong_prompts = False
    dst, st_ = build(c, data_t026)
    order = list(iter(st_))
    if k == "H2":
        order = list(iter(st_))
    t026_ids = ids_from(dst, order, bs)
    print(f"T026_same_recipe kept={len(dst)} overlap_with_pilot={overlap(t026_ids, pilot)}")
print("status: T035_SAMPLER_PROBE_DONE")
