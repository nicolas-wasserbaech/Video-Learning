"""Ensemble-Warnsignal (learn/ensemble.py): Messung ohne Verhaltensänderung, Kennzahlen, Auswertung."""

import numpy as np
import pytest
import torch

from vidlearn.learn.ensemble import (EnsembleMonitor, auc, calibrate, chunk_disagreement, feature_z, signal_report,
                                     warn_stats)  # fmt: skip
from vidlearn.learn.features import FEATURE_NAMES
from vidlearn.learn.policy import PolicyConfig, fit_arrays


def _tiny_policy(seed: int, horizon: int = 4, exec_steps: int = 2):
    rng = np.random.default_rng(0)
    n = 60
    x = rng.normal(size=(n, len(FEATURE_NAMES))).astype(np.float32)
    y = (0.02 * rng.normal(size=(n, horizon, 5))).astype(np.float32)
    y[..., 4] = rng.random((n, horizon)) > 0.5
    cfg = PolicyConfig(horizon=horizon, exec_steps=exec_steps, steps=60, hidden=16, layers=1, seed=seed, obs_noise=0.0)
    return fit_arrays(x, y, np.arange(n) // 10, cfg, "cpu", progress=False)[0]


@pytest.fixture(scope="module")
def policies():
    return [_tiny_policy(s) for s in range(3)]


def test_chunk_disagreement_in_cm_grip_and_yaw():
    c = np.zeros((3, 4, 5))
    assert chunk_disagreement(c)[:3] == (0.0, 0.0, 0.0)
    c[1, :, 0] = 0.01  # eine Policy plant 1 cm weiter in x: Paare 1, 0, 1 cm
    c[2, 0, 4] = 1.0  # in einer von vier Zeilen schließt nur eine Policy
    c[1, :, 3] = np.radians(9.0)
    d, grip, yaw, ext = chunk_disagreement(c)
    assert d == pytest.approx(2 / 3) and grip == pytest.approx(0.25) and yaw == pytest.approx(6.0)
    assert ext == pytest.approx(1 / 3)  # mittlere Planweite der letzten Zeile in cm


def test_shared_noise_reproduces_the_generator_sample(policies):
    """Vorgegebenes Startrauschen = dieselbe Stichprobe wie aus dem Generator; der Generator steht danach gleich."""
    pol = policies[0]
    f = np.random.default_rng(1).normal(size=(1, len(FEATURE_NAMES))).astype(np.float32)
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    a = pol.predict(f, g1)
    b = pol.predict(f, noise=pol.draw_noise(1, g2))
    assert np.array_equal(a, b)
    assert torch.equal(torch.randn(3, generator=g1), torch.randn(3, generator=g2))


def test_monitor_keeps_the_plan_and_measures_only_model_disagreement(policies):
    pol = policies[0]
    f = np.random.default_rng(2).normal(size=len(FEATURE_NAMES)).astype(np.float32)
    plain = pol.predict(f[None], torch.Generator().manual_seed(7))[0]
    same = EnsembleMonitor([pol, pol])  # gleiches Modell, gleiches Rauschen → keine Uneinigkeit
    assert np.array_equal(same.plan(pol, lambda v: f, torch.Generator().manual_seed(7), 0), plain)
    assert same.d == [0.0]
    mon = EnsembleMonitor(policies[1:])
    assert np.array_equal(mon.plan(pol, lambda v: f, torch.Generator().manual_seed(7), 3), plain)
    assert mon.d[0] > 0
    s = mon.summary()
    assert s["n"] == 1 and s["d_max"] == pytest.approx(mon.d[0], abs=1e-3) and s["series"]["t"] == [3]


def test_input_check_measures_the_excess_beyond_the_seen_range(policies):
    """Eingangsprüfung: Überschreitung des gesehenen Bereichs in σ (innerhalb 0), mit Merkmalsnamen; der Bereich wird
    beim Training in der Policy gespeichert."""
    pol = policies[0]
    lo, hi = np.asarray(pol.meta["x_range"][0]), np.asarray(pol.meta["x_range"][1])
    assert lo.shape == (len(FEATURE_NAMES),) and np.all(lo < hi)
    assert feature_z(pol, (lo + hi) / 2)[0] == 0.0
    f = (lo + hi) / 2
    i = FEATURE_NAMES.index("other_dz")
    f[i] = hi[i] + 3 * pol.x_std[i]
    z, name = feature_z(pol, f)
    assert z == pytest.approx(3) and name == "other_dz"
    rng = [list(pol.x_mean - pol.x_std), list(pol.x_mean + pol.x_std)]  # vorgegebener Bereich (ältere Policies)
    f = pol.x_mean.copy()
    f[i] += 8 * pol.x_std[i]
    assert feature_z(pol, f, rng)[0] == pytest.approx(7)


def test_sequencer_with_monitor_acts_exactly_as_without(policies, tmp_path):
    """Mit Warnsignal dieselbe Episode (Erfolg, Schritte, Endlage); die Episode bekommt die Messung dazu."""
    from vidlearn.learn.sequencer import make_seq_agent, run_spec_episode
    from vidlearn.sim.env import TabletopEnv
    from vidlearn.sim.tasks import spec_task_desc

    paths = [str(p.save(tmp_path / f"s{i}.pt")) for i, p in enumerate(policies)]
    desc = spec_task_desc(2, [{"obj": 0, "goal": "zone"}])
    env = TabletopEnv(task=desc, control_mode="ee_abs", max_steps=None)
    out = []
    for spec in ({"kind": "seq_bc", "path": paths[0]}, {"kind": "seq_bc", "path": paths[0], "ensemble": paths}):
        agent = make_seq_agent(spec)
        r = run_spec_episode(env, agent, 10001, 12)
        out.append((r, env.data.qpos.copy()))
    env.close()
    (a, qa), (b, qb) = out
    assert np.array_equal(qa, qb)
    w = b.pop("warn")
    assert a == b and "warn" not in a
    assert w["n"] == 6 and len(w["series"]["d"]) == 6  # neu geplant alle exec_steps = 2 Schritte


def test_auc_calibration_and_warning_rates():
    assert auc([1, 2, 3, 4], [False, False, True, True]) == 1.0
    assert auc([4, 3, 2, 1], [False, False, True, True]) == 0.0
    assert auc([1, 1], [True, False]) == 0.5
    assert auc([1, 2], [True, True]) is None
    eps = [{"success": True, "warn": {"n": 3, "d_max": v, "z_max": 1.0}} for v in np.linspace(0, 1, 101)]
    eps += [{"success": False, "warn": {"n": 3, "d_max": 2.0, "z_max": 9.0, "z_feat": "obj_z"}}] * 5
    thr = calibrate(eps, "d_max", 0.95)
    assert thr == pytest.approx(0.95)
    st = warn_stats(eps, thr, "d_max")
    assert st["recall"] == 1.0 and st["fail_unwarned"] == 0.0 and st["precision"] == pytest.approx(5 / 10)
    lines, t = signal_report(eps, {"Test": eps})
    assert t["d_max"] == pytest.approx(0.95) and any("obj_z (5)" in ln for ln in lines)


# ---------------------------------------------------------------- Datensteuerung (Vorrat bewerten, auswählen, anhängen)
def _demo(n_eps: int, t: int, seed: int, name: str):
    """Kleiner Fähigkeitsdatensatz mit Zufallsbeobachtungen (Format wie dataset.load_dataset)."""
    from vidlearn.learn.dataset import DemoData
    from vidlearn.learn.skills import SKILL_GROUNDING
    from vidlearn.sim.tasks import SPEC_COLORS

    rng = np.random.default_rng(seed)
    n = n_eps * t
    poses = np.zeros((n, 3, 7), np.float32)
    poses[..., :3] = rng.uniform(-0.2, 0.6, (n, 3, 3))
    poses[..., 3] = 1.0
    obs = {"tcp_pos": rng.uniform(0.2, 0.6, (n, 3)).astype(np.float32),
           "tcp_quat": np.tile(np.float32([0, 1, 0, 0]), (n, 1)), "gripper_width": rng.uniform(0, 0.08, n).astype(np.float32),
           "object_poses": poses, "goal": rng.uniform(0.0, 0.5, (n, 3)).astype(np.float32),
           "object_half": np.full((n, 3, 3), 0.025, np.float32)}  # fmt: skip
    eps = [{"source": name, "seed": k, "start": k * t, "end": (k + 1) * t} for k in range(n_eps)]
    meta = {"name": name, "grounding": SKILL_GROUNDING.to_dict(), "cubes": list(SPEC_COLORS[:3]),
            "stats": {"auf Würfel": {"tries": n_eps + 1, "ok": n_eps}}, "per_source": {name: [n_eps + 1, n_eps]}}  # fmt: skip
    return DemoData(obs, rng.uniform(0, 0.5, (n, 5)).astype(np.float32), np.repeat(np.arange(n_eps), t), eps, meta)


def test_concat_datasets_keeps_episodes_apart():
    """Zusatzdaten anhängen: Episoden bleiben getrennt (Aktions-Chunks enden an der eigenen Episode), Statistiken
    summiert, Einzelnamen gemerkt (Policy-meta "datasets")."""
    from vidlearn.learn.dataset import concat_datasets

    a, b = _demo(3, 7, 0, "basis"), _demo(2, 5, 1, "zusatz")
    c = concat_datasets([a, b])
    assert len(c) == 31 and len(c.episodes) == 5 and c.episode.tolist() == [0] * 7 + [1] * 7 + [2] * 7 + [3] * 5 + [4] * 5
    assert c.episodes[3]["start"] == 21 and c.episodes[4]["end"] == 31
    assert c.meta["parts"] == ["basis", "zusatz"] and c.meta["name"] == "basis+zusatz"
    assert c.meta["stats"]["auf Würfel"] == {"tries": 7, "ok": 5} and c.meta["per_source"]["zusatz"] == [3, 2]
    xa, ya = a.training_arrays(4)
    xb, yb = b.training_arrays(4)
    xc, yc = c.training_arrays(4)
    np.testing.assert_array_equal(xc, np.concatenate([xa, xb]))
    np.testing.assert_array_equal(yc, np.concatenate([ya, yb]))
    assert concat_datasets([a]) is a
    bad = _demo(1, 3, 2, "x")
    bad.meta["cubes"] = ["red"]
    with pytest.raises(ValueError):
        concat_datasets([a, bad])


def test_select_jobs_by_disagreement_and_at_random():
    """'uneinig' nimmt die Szenen mit der größten relativen Uneinigkeit, 'zufall' gleich viele zufällige aus demselben
    Vorrat; Szenen ohne Bewertung fallen weg, zurück kommen die unveränderten Aufträge in der Reihenfolge des Vorrats."""
    from vidlearn.learn.skills import STEER_SEED0, make_skill_jobs, select_jobs

    jobs = make_skill_jobs(20, 3, STEER_SEED0)
    scored = [{**j, "act": i % 3, "success": i % 2 == 0, "steps": 100, "disturbed": False, "rel_max": float(i),
               "d_max": 1.0, "d_mean": 0.5, "z_max": 0.0, "z_feat": "obj_dx"} for i, j in enumerate(jobs)]  # fmt: skip
    scored[-1]["rel_max"] = None  # Aufbau fehlgeschlagen
    n = len(jobs)
    assert select_jobs(scored, 4, "uneinig") == jobs[n - 5 : n - 1]
    rnd = select_jobs(scored, 6, "zufall", seed=1)
    assert len(rnd) == 6 and jobs[-1] not in rnd and all(j in jobs for j in rnd)
    assert rnd == select_jobs(scored, 6, "zufall", seed=1) and rnd != select_jobs(scored, 6, "zufall", seed=2)
    assert len(select_jobs(scored, 10 * n, "uneinig")) == n - 1
    with pytest.raises(ValueError):
        select_jobs(scored, 3, "beste")


def test_scoring_a_skill_scene_measures_disagreement(policies, tmp_path):
    """Eine Vorrats-Szene: die handelnde Policy spielt, die übrigen messen die Uneinigkeit (Felder für die Auswahl)."""
    from vidlearn.learn import skills

    paths = [str(p.save(tmp_path / f"s{i}.pt")) for i, p in enumerate(policies)]
    job = {**skills.make_skill_jobs(4, 1, skills.STEER_SEED0)[0], "start": False, "act": 1}
    skills._sinit(paths)
    try:
        r = skills._srun(job)
    finally:
        skills._S.clear()
    assert r["rel_max"] > 0 and r["d_max"] > 0 and isinstance(r["success"], bool) and 0 < r["steps"] <= 400
    assert r["seed"] == job["seed"] and r["act"] == 1 and "error" not in r
