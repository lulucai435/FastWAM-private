"""Full-feature, two-stage quality screening on scene-held-out source actions.

Acquisition sees only the 97 action and current/shared-prefix state features.
Ranking is a separate antisymmetric predictor, consulted only after paying for
the 165 action. Kernel algebra preserves all nonzero training feature modes;
there is no fixed three-dimensional PCA projection in either head.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
PAIRED_ROOT = ROOT.parent / "action_quality_gate_20261115_v1"
FAMILIES = ("phase_action", "prefix_action", "world_action")
PRIMARY_FAMILY = "world_action"
CANDIDATE_PRIORITY = ("world_action", "prefix_action", "phase_action")
THRESHOLDS = (.25, .5, .75)
PRIMARY_THRESHOLD = .5
L2 = .1
EPS = 1e-12


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def old_module(paired_root=PAIRED_ROOT):
    spec = importlib.util.spec_from_file_location("frozen_quality_v1", Path(paired_root) / "analyze.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scene_weights(groups):
    groups = np.asarray(groups)
    weights = np.array([1. / np.count_nonzero(groups == group) for group in groups])
    return weights / weights.sum()


def context_names(family):
    if family not in FAMILIES:
        raise ValueError(family)
    return ("state",) + (() if family == "phase_action" else ("prefix",)) + (
        ("world",) if family == "world_action" else ())


class FullScaler:
    """Training-only coordinate scaling. Drop only constant coordinates."""
    def fit(self, values, difference=False):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
            raise ValueError("Invalid scaler training array")
        self.mean = np.zeros(values.shape[1]) if difference else values.mean(0)
        self.scale = np.sqrt(np.mean(values ** 2, 0)) if difference else values.std(0)
        self.active = self.scale > EPS
        self.difference = difference
        return self

    def transform(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.mean) or not np.isfinite(values).all():
            raise ValueError("Invalid scaler prediction array")
        return (values[:, self.active] - self.mean[self.active]) / self.scale[self.active]

    def kernel(self, left, right):
        a, b = self.transform(left), self.transform(right)
        return a @ b.T / max(1, a.shape[1])

    def info(self):
        return dict(input_dimensions=len(self.mean), retained_dimensions=int(self.active.sum()),
                    compression="none; training-constant coordinates only excluded",
                    scaling="uncentered training-pair RMS" if self.difference else "training-only zscore",
                    mean_sha256=hashlib.sha256(self.mean.tobytes()).hexdigest(),
                    scale_sha256=hashlib.sha256(self.scale.tobytes()).hexdigest())


class FullKernel:
    """Modality-normalized full linear features and full action interactions."""
    def fit(self, modalities, family, ranking=False):
        self.names = context_names(family)
        self.ranking = ranking
        self.training = {name: np.asarray(modalities[name], dtype=np.float64).copy()
                         for name in self.names + ("action",)}
        self.scalers = {name: FullScaler().fit(self.training[name], difference=ranking and name == "action")
                        for name in self.training}
        return self

    def transform(self, modalities):
        k_action = self.scalers["action"].kernel(modalities["action"], self.training["action"])
        k_context = sum(self.scalers[name].kernel(modalities[name], self.training[name])
                        for name in self.names) / len(self.names)
        if self.ranking:
            # Both terms change sign exactly when the candidate order reverses.
            return k_action * (1. + k_context) / 2.
        return (k_action + k_context + k_action * k_context) / 3.

    def info(self):
        return dict(modalities={name: scaler.info() for name, scaler in self.scalers.items()},
                    interaction="all action coordinates x all context coordinates, implicit exact product kernel",
                    kernel="K_delta*(1+mean(K_context))/2" if self.ranking
                    else "(K_action+mean(K_context)+K_action*mean(K_context))/3")


class KernelLogistic:
    """L2 logistic in the complete nonzero Gram eigenspace (not PCA3)."""
    def fit(self, gram, labels, groups, intercept=True):
        gram = np.asarray(gram, dtype=np.float64)
        labels = np.asarray(labels, dtype=float)
        if gram.shape != (len(labels), len(labels)) or not np.isfinite(gram).all():
            raise ValueError("Invalid training Gram matrix")
        weights = scene_weights(groups)
        eigenvalues, vectors = np.linalg.eigh((gram + gram.T) / 2.)
        tolerance = max(EPS, max(0., float(eigenvalues.max())) * 1e-10)
        if eigenvalues.min() < -max(1e-8, tolerance * 100):
            raise ValueError("Kernel is not positive semidefinite")
        keep = eigenvalues > tolerance
        self.projection = vectors[:, keep] / np.sqrt(eigenvalues[keep])[None, :]
        design = gram @ self.projection
        self.intercept = bool(intercept)
        if intercept:
            design = np.column_stack((np.ones(len(design)), design))
        start = np.zeros(design.shape[1])
        if intercept:
            prior = np.clip(weights @ labels, 1e-6, 1 - 1e-6)
            start[0] = np.log(prior / (1 - prior))
        penalized = np.ones(len(start))
        if intercept:
            penalized[0] = 0.

        def objective(beta):
            eta = design @ beta
            loss = weights @ (np.logaddexp(0., eta) - labels * eta)
            loss += .5 * L2 * np.sum(penalized * beta ** 2)
            gradient = design.T @ (weights * (expit(eta) - labels)) + L2 * penalized * beta
            return float(loss), gradient

        if len(start):
            fit = minimize(objective, start, method="L-BFGS-B", jac=True,
                           options=dict(maxiter=500, ftol=1e-12, gtol=1e-8, maxls=50))
            gradient = float(np.max(np.abs(objective(fit.x)[1])))
            if not fit.success and gradient > 1e-5:
                raise RuntimeError(("Logistic fit failed", str(fit.message), gradient))
            self.beta = fit.x
            fit_info = dict(success=bool(fit.success), iterations=int(fit.nit), gradient_inf=gradient)
        else:
            self.beta = start
            fit_info = dict(success=True, iterations=0, gradient_inf=0.)
        self.fit_info = dict(**fit_info, training_rows=len(labels), gram_rank=int(keep.sum()),
                             gram_rank_rule="all eigenvalues above numerical PSD tolerance; no fixed-rank cutoff",
                             intercept=self.intercept, l2=L2,
                             scene_equal_success_prevalence=float(weights @ labels), class_balanced=False)
        return self

    def predict(self, gram):
        design = np.asarray(gram) @ self.projection
        if self.intercept:
            design = np.column_stack((np.ones(len(design)), design))
        return expit(design @ self.beta)


def slice_modalities(modalities, indices):
    return {name: values[indices] for name, values in modalities.items()}


def combine_modalities(first, second):
    return {name: np.concatenate((first[name], second[name])) for name in first}


def source_action(arrays, row):
    action = np.asarray(arrays["source_action97"], dtype=np.float32)
    if action.shape == (1, 32, 14):
        action = action[0]
    if action.shape != (32, 14) or not np.isfinite(action).all():
        raise ValueError(("source_action97 shape", row["state_id"]))
    if hashlib.sha256(np.ascontiguousarray(action).tobytes()).hexdigest() != row["low"]["action_sha256"]:
        raise ValueError(("Source action/outcome mismatch", row["state_id"]))
    return action[:8].reshape(-1).astype(np.float64)


def low_modalities(row, arrays):
    previous = row.get("previous_budget")
    state = np.r_[np.log1p(row["index"]), row["index"] > 0, previous is not None,
                  0 if previous is None else previous / 165., np.asarray(arrays["proprio"]).ravel()]
    return dict(state=state, action=source_action(arrays, row),
                prefix=np.asarray(arrays["prefix_hidden"]).ravel().astype(np.float64),
                world=np.asarray(arrays["world"]).ravel().astype(np.float64))


def load_data(paired_root=PAIRED_ROOT, supplement_root=None):
    paired_root = Path(paired_root)
    old = old_module(paired_root)
    rows, flat, receipts, excluded = old.load_dataset(paired_root)
    low = {key: value[::2].copy() for key, value in flat.items()}
    delta = {key: value[::2].copy() for key, value in flat.items()}
    delta["action"] = flat["action"][1::2] - flat["action"][::2]
    ordinary, supplemental_features, supplemental_receipts = [], [], []
    if supplement_root is not None:
        supplement_root = Path(supplement_root)
        cases_path = supplement_root / "SUPPLEMENT_CASES.json"
        cases_hash, manifest_hash = sha(cases_path), sha(supplement_root / "MANIFEST.json")
        for row in read(cases_path)["rows"]:
            if type(row.get("low_success")) is not bool:
                raise ValueError("Ordinary candidate needs a real Boolean low_success label")
            if "success" in row["low"] and row["low_success"] != row["low"]["success"]:
                raise ValueError("Ordinary candidate source outcome mismatch")
            folder = supplement_root / "features_supplement" / row["state_id"]
            receipt = read(folder / "COMPLETE.json")
            if receipt["state_id"] != row["state_id"]:
                raise ValueError("Supplement state receipt mismatch")
            canonical_row_sha = hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
            if "row_sha256" in receipt and receipt["row_sha256"] != canonical_row_sha:
                raise ValueError("Supplement row digest mismatch")
            if receipt.get("supplement_cases_sha256", receipt.get("cases_sha256")) != cases_hash:
                raise ValueError("Supplement cases digest mismatch")
            if receipt["manifest_sha256"] != manifest_hash or receipt["input_sha256"] != row["current"]["sha256"]:
                raise ValueError("Supplement manifest/input mismatch")
            if sha(folder / "FEATURES.npz") != receipt["features_sha256"]:
                raise ValueError("Supplement feature digest mismatch")
            if "source_action_sha256" in receipt and receipt["source_action_sha256"] != row["low"]["action_sha256"]:
                raise ValueError("Supplement receipt source action mismatch")
            if "metadata_sha256" in receipt and sha(folder / "METADATA.json") != receipt["metadata_sha256"]:
                raise ValueError("Supplement metadata digest mismatch")
            with np.load(folder / "FEATURES.npz", allow_pickle=False) as values:
                supplemental_features.append(low_modalities(row, values))
            ordinary.append(row)
            supplemental_receipts.append(receipt)
    supp = {key: np.stack([value[key] for value in supplemental_features]) if ordinary
            else np.empty((0, low[key].shape[1])) for key in low}
    for key in low:
        if supp[key].shape[1] != low[key].shape[1] or not np.isfinite(supp[key]).all():
            raise ValueError(("Supplement dimension/finiteness mismatch", key))
    pair_keys = {(r["current"].get("input_sha256", r["current"]["sha256"]), r[budget]["action_sha256"])
                 for r in rows for budget in ("low", "high")}
    supplemental_keys = [(r["current"].get("input_sha256", r["current"]["sha256"]), r["low"]["action_sha256"]) for r in ordinary]
    if pair_keys.intersection(supplemental_keys) or len(set(supplemental_keys)) != len(supplemental_keys):
        raise ValueError("Duplicated ordinary source input/action candidate")
    return dict(rows=rows, low=low, delta=delta, ordinary=ordinary, supplement=supp,
                receipts=receipts, supplemental_receipts=supplemental_receipts, excluded=excluded)


def benchmark_head(function, warmup=5, repetitions=30):
    for _ in range(warmup):
        function()
    elapsed = []
    for _ in range(repetitions):
        start = time.perf_counter_ns()
        function()
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
    return dict(repetitions=repetitions, warmup=warmup, cpu_threads_requested=1,
                thread_setting="OPENBLAS_NUM_THREADS/OMP_NUM_THREADS/MKL_NUM_THREADS=1 before NumPy import in standalone CLI",
                mean_ms=float(np.mean(elapsed)), median_ms=float(np.median(elapsed)),
                p95_ms=float(np.quantile(elapsed, .95)),
                scope="one candidate/pair: CPU feature scaling, kernel construction and logistic inference; no GPU extraction/transfer or file IO")


def fit_fold(data, held_out, family, benchmark=False):
    rows, ordinary = data["rows"], data["ordinary"]
    pair_groups = np.asarray([r["group"] for r in rows])
    supp_groups = np.asarray([r["group"] for r in ordinary], dtype=str)
    train, test = np.flatnonzero(pair_groups != held_out), np.flatnonzero(pair_groups == held_out)
    supp_train, supp_test = np.flatnonzero(supp_groups != held_out), np.flatnonzero(supp_groups == held_out)
    groups = np.r_[pair_groups[train], supp_groups[supp_train]]
    if not len(groups) or held_out in groups:
        raise ValueError("No training groups or held-out group leaked")
    train_low = combine_modalities(slice_modalities(data["low"], train), slice_modalities(data["supplement"], supp_train))
    test_low = combine_modalities(slice_modalities(data["low"], test), slice_modalities(data["supplement"], supp_test))
    labels = np.array([rows[i]["low_success"] for i in train] + [ordinary[i]["low_success"] for i in supp_train], dtype=int)
    acquisition_kernel = FullKernel().fit(train_low, family)
    acquisition = KernelLogistic().fit(acquisition_kernel.transform(train_low), labels, groups)
    q_low = acquisition.predict(acquisition_kernel.transform(test_low))
    timing = {}
    if benchmark and len(q_low):
        one_low = slice_modalities(test_low, [0])
        timing["acquisition"] = benchmark_head(lambda: acquisition.predict(acquisition_kernel.transform(one_low)))
    discordant = np.array([i for i in train if rows[i]["low_success"] != rows[i]["high_success"]], dtype=int)
    rank_probability = np.full(len(test), .5)
    if len(discordant):
        train_delta = slice_modalities(data["delta"], discordant)
        rank_kernel = FullKernel().fit(train_delta, family, ranking=True)
        gram = rank_kernel.transform(train_delta)
        # Include both candidate orders and keep zero intercept. The resulting
        # score is exactly antisymmetric for any unseen candidate pair.
        augmented_gram = np.block([[gram, -gram], [-gram, gram]])
        rank_labels = np.array([rows[i]["high_success"] for i in discordant], dtype=int)
        ranker = KernelLogistic().fit(augmented_gram, np.r_[rank_labels, 1 - rank_labels],
                                     np.tile(pair_groups[discordant], 2), intercept=False)
        test_gram = rank_kernel.transform(slice_modalities(data["delta"], test))
        rank_probability = ranker.predict(np.c_[test_gram, -test_gram])
        swapped = ranker.predict(np.c_[-test_gram, test_gram])
        if not np.allclose(rank_probability + swapped, 1., atol=1e-12, rtol=0.):
            raise AssertionError("Pair score must be antisymmetric")
        ranking_info = dict(preprocessing=rank_kernel.info(), fit=ranker.fit_info,
                            swapped_probability_sum_max_error=float(np.max(np.abs(rank_probability + swapped - 1.))) if len(test) else 0.)
        if benchmark and len(test):
            one_delta = slice_modalities(data["delta"], [test[0]])
            def rank_once():
                gram_one = rank_kernel.transform(one_delta)
                return ranker.predict(np.c_[gram_one, -gram_one])
            timing["paid_pair_ranking"] = benchmark_head(rank_once)
    else:
        ranking_info = dict(fallback="No discordant training pairs; ties retain97")
    info = dict(held_out_group=str(held_out), training_groups=np.unique(groups).tolist(),
                acquisition_training_pair_state_indices=train.tolist(), acquisition_training_supplement_indices=supp_train.tolist(),
                test_pair_state_indices=test.tolist(), test_supplement_indices=supp_test.tolist(),
                acquisition_training_candidates=len(groups), acquisition_training_successes=int(labels.sum()),
                ranking_training_state_indices=discordant.tolist(), ranking_training_groups=np.unique(pair_groups[discordant]).tolist(),
                acquisition=dict(preprocessing=acquisition_kernel.info(), fit=acquisition.fit_info), ranking=ranking_info,
                cpu_single_sample_timing=timing)
    return test, supp_test, q_low[:len(test)], q_low[len(test):], rank_probability, info


def cross_validate(data, family):
    q_low, preference = np.full(len(data["rows"]), np.nan), np.full(len(data["rows"]), np.nan)
    q_supplement = np.full(len(data["ordinary"]), np.nan)
    groups = sorted({row["group"] for row in data["rows"] + data["ordinary"]})
    folds = []
    for fold_index, held_out in enumerate(groups):
        test, supp_test, q, q_supp, fold_preference, info = fit_fold(data, held_out, family, benchmark=fold_index == 0)
        q_low[test], q_supplement[supp_test] = q, q_supp
        preference[test] = fold_preference
        folds.append(info)
    if not all(np.isfinite(values).all() for values in (q_low, preference, q_supplement)):
        raise ValueError("Incomplete out-of-fold predictions")
    return q_low, preference, q_supplement, folds


def decisions(q_low, preference_after_acquisition, threshold=PRIMARY_THRESHOLD):
    q_low = np.asarray(q_low)
    preference_after_acquisition = np.asarray(preference_after_acquisition)
    if q_low.shape != preference_after_acquisition.shape:
        raise ValueError("Acquisition and ranking lengths differ")
    acquired = q_low < threshold
    selected_high = np.zeros(len(q_low), dtype=bool)
    selected_high[acquired] = preference_after_acquisition[acquired] > .5 + EPS
    return acquired, selected_high


def rank_metrics(rows, preference):
    delta = np.array([r["delta_sr"] for r in rows])
    direction = np.asarray(preference) - .5
    result = {}
    for name, wanted in (("rescue", 1), ("harm", -1)):
        values = direction[delta == wanted]
        result[name] = dict(pairs=len(values), correct=int((values * wanted > EPS).sum()),
                            ties=int((np.abs(values) <= EPS).sum()),
                            accuracy=float(np.mean(values * wanted > EPS)) if len(values) else None)
    mask = delta != 0
    result["discordant_pair_accuracy"] = float(np.mean(direction[mask] * delta[mask] > EPS)) if mask.any() else None
    return result


def evaluate(rows, q_low, preference, threshold, old):
    acquired, selected = decisions(q_low, preference, threshold)
    summary = old.summarize_choice(rows, acquired, selected)
    low = np.array([r["low_success"] for r in rows])
    high = np.array([r["high_success"] for r in rows])
    summary.update(threshold=threshold, acquire_operator="q97<threshold", select_high_operator="paid pair preference>0.5+1e-12",
                   rescue_states_acquired=int((acquired & ~low & high).sum()),
                   rescue_states_missed_before_ranking=int((~acquired & ~low & high).sum()),
                   acquired_rescue_states_rejected_by_ranker=int((acquired & ~selected & ~low & high).sum()),
                   random_force_high_expected=old.random_expected(rows, int(acquired.sum())),
                   random_acquire_same_ranker_expected=old.random_expected(rows, int(acquired.sum()), preference > .5 + EPS))
    return summary


def choose_rollout_candidate(models, mode):
    eligible = [family for family in CANDIDATE_PRIORITY
                if mode == "augmented" and models[family]["retrospective_functional_and_block_screen"]]
    return dict(selected_family=eligible[0] if eligible else None, eligible_families=eligible,
                priority=list(CANDIDATE_PRIORITY), required_dataset="augmented", threshold=PRIMARY_THRESHOLD,
                status="exploratory development shortlist; independent new-rollout test still required",
                rule="First passing augmented family in fixed world,prefix,phase order; no threshold/parameter selection")


def analyze(paired_root=PAIRED_ROOT, supplement_root=None, output=None):
    paired_root = Path(paired_root)
    output = Path(output) if output is not None else ROOT / ("results_augmented" if supplement_root else "results_paired_only")
    old, data = old_module(paired_root), load_data(paired_root, supplement_root)
    rows, ordinary = data["rows"], data["ordinary"]
    low_labels = np.array([r["low_success"] for r in rows], dtype=int)
    mode = "augmented" if supplement_root is not None else "paired_only"
    results = dict(scope="retrospective development saved-state screen; not new-rollout SR or deployment speed",
                   mode=mode, states=len(rows), paired_scene_groups=len({r["group"] for r in rows}),
                   ordinary_candidates=len(ordinary), ordinary_scene_groups=len({r["group"] for r in ordinary}),
                   primary_family=PRIMARY_FAMILY, primary_threshold=PRIMARY_THRESHOLD,
                   primary_is_this_dataset=mode == "augmented", thresholds=list(THRESHOLDS), l2=L2,
                   source_hashes={"analyze_v2.py": sha(__file__), "paired_cases": sha(paired_root / "CASES.json"),
                                  "paired_manifest": sha(paired_root / "MANIFEST.json"),
                                  "frozen_v1_analyze": sha(paired_root / "analyze.py")},
                   models={}, excluded=data["excluded"], supplemental_receipts=data["supplemental_receipts"])
    if supplement_root:
        results["source_hashes"]["supplement_cases"] = sha(Path(supplement_root) / "SUPPLEMENT_CASES.json")
        results["source_hashes"]["supplement_manifest"] = sha(Path(supplement_root) / "MANIFEST.json")
    none = np.zeros(len(rows), dtype=bool)
    results["baselines"] = dict(always97=old.summarize_choice(rows, none, none),
        always165_direct=old.summarize_choice(rows, none, ~none, direct=True),
        first10_plans_high_direct=old.summarize_choice(rows, none, np.array([r["index"] < 10 for r in rows]), direct=True),
        source_label_oracle_with_acquisition_cost=old.summarize_choice(rows,
            np.array([not r["low_success"] and r["high_success"] for r in rows]),
            np.array([not r["low_success"] and r["high_success"] for r in rows])))
    prior = read(paired_root / "results" / "RESULTS.json")
    results["frozen_v1_pca3_controls"] = {name: dict(all=model["subgroups"]["all"]["thresholds"]["0.5"],
        history=model["subgroups"]["history_plan"]["thresholds"]["0.5"])
        for name, model in prior["models"].items() if name.endswith("/quality_bce")}
    results["source_hashes"]["frozen_v1_results"] = sha(paired_root / "results" / "RESULTS.json")
    predictions = []
    for family in FAMILIES:
        started = time.perf_counter()
        q, preference, q_ordinary, folds = cross_validate(data, family)
        groups = {}
        for group_name, subset in (("all", np.ones(len(rows), dtype=bool)),
                ("first_plan", np.array([r["index"] == 0 for r in rows])),
                ("history_plan", np.array([r["index"] > 0 for r in rows])),
                ("prefix_all97", np.array([not r.get("prefix_has_high", False) for r in rows]))):
            if not subset.any():
                continue
            subset_rows = [r for r, include in zip(rows, subset) if include]
            groups[group_name] = dict(low_quality=old.classification_metrics(low_labels[subset], q[subset]),
                paid_pair_ranking=rank_metrics(subset_rows, preference[subset]),
                all_pairs_paid_diagnostic=old.summarize_choice(subset_rows, np.ones(subset.sum(), dtype=bool), preference[subset] > .5 + EPS),
                thresholds={str(t): evaluate(subset_rows, q[subset], preference[subset], t, old) for t in THRESHOLDS})
        main, history = groups["all"]["thresholds"]["0.5"], groups["history_plan"]["thresholds"]["0.5"]
        gate = bool(main["net_rescue"] > 0 and history["net_rescue"] > 0 and main["mean_action_blocks"] < 165)
        ordinary_metrics = old.classification_metrics([r["low_success"] for r in ordinary], q_ordinary) if ordinary else None
        ordinary_backend_metrics = {}
        for backend in sorted({r.get("source_backend", "unspecified") for r in ordinary}):
            mask = np.array([r.get("source_backend", "unspecified") == backend for r in ordinary])
            ordinary_backend_metrics[backend] = old.classification_metrics(
                [r["low_success"] for r, keep in zip(ordinary, mask) if keep], q_ordinary[mask])
        results["models"][family] = dict(subgroups=groups, ordinary_low_quality=ordinary_metrics,
            ordinary_low_quality_by_source_backend=ordinary_backend_metrics, folds=folds,
            retrospective_functional_and_block_screen=gate, eligible_for_new_rollout=bool(gate and mode == "augmented"),
            online_ready=False, fit_and_oof_wall_s=time.perf_counter() - started)
        acquired, selected = decisions(q, preference)
        for i, row in enumerate(rows):
            predictions.append(dict(dataset="paired", state_id=row["state_id"], group=row["group"], family=family,
                task=row["task"], scene=row["scene"], index=row["index"], low_success=row["low_success"],
                high_success=row["high_success"], delta_sr=row["delta_sr"], low_quality=float(q[i]),
                paid_pair_preference_offline=float(preference[i]), acquired=bool(acquired[i]), selected_high=bool(selected[i]),
                paid_pair_preference_used=float(preference[i]) if acquired[i] else None,
                hypothetical_action_blocks=232 if acquired[i] else 97))
        for i, row in enumerate(ordinary):
            predictions.append(dict(dataset="ordinary", state_id=row["state_id"], group=row["group"], family=family,
                task=row["task"], scene=row["scene"], index=row["index"], low_success=row["low_success"],
                high_success=None, delta_sr=None, low_quality=float(q_ordinary[i]), paid_pair_preference_offline=None,
                acquired=bool(q_ordinary[i] < PRIMARY_THRESHOLD), selected_high=None,
                paid_pair_preference_used=None, hypothetical_action_blocks=None))
    primary = results["models"][PRIMARY_FAMILY]
    results["primary_conclusion"] = dict(family=PRIMARY_FAMILY, required_dataset="augmented", threshold=PRIMARY_THRESHOLD,
        can_advance_to_new_rollout=primary["eligible_for_new_rollout"],
        reason="Reported primary is augmented world_action; positive all/history net rescue and mean saved-state blocks<165 required",
        latency_still_required=True, closed_loop_still_required=True)
    results["rollout_candidate_selection"] = choose_rollout_candidate(results["models"], mode)
    write(output / "RESULTS.json", results)
    write(output / "PREDICTIONS.json", predictions)
    with (output / "PREDICTIONS.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    report = ["# 完整特征与分离评分头：离线开发筛查", "",
        f"模式 `{mode}`；{len(rows)} 对旧开发状态、{results['paired_scene_groups']} 个场景；额外 {len(ordinary)} 个普通97候选、{results['ordinary_scene_groups']} 个场景。", "",
        "所有变换均在训练场景内拟合。同场景补充样本随该场景一起留出。保留完整前8动作和各模态的全部非恒定维度；Gram分解只去数值零秩，不固定压成3维。", "",
        "退出头只读97候选和当前/公共前缀特征；独立排序头只用训练场景中结局不同的真实成对干预样本，并在获取165之后才允许使用。", "",
        "主阈值固定0.5；辅助0.25/0.75全部报告，不按结果选阈值。固定主模型为补充数据版world_action。以下均不是新rollout SR或实际速度。", "",
        "|模型（阈值0.5）|获取165|最终选165|救回|伤害|净救回|历史救回/伤害|平均block|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for family, model in results["models"].items():
        a = model["subgroups"]["all"]["thresholds"]["0.5"]
        h = model["subgroups"]["history_plan"]["thresholds"]["0.5"]
        report.append(f"|{family}|{a['acquisitions']}|{a['selected_high']}|{a['rescue']}|{a['harm']}|{a['net_rescue']}|{h['rescue']}/{h['harm']}|{a['mean_action_blocks']:.2f}|")
    report += ["", f"固定主模型是否达到新rollout入口条件：**{results['primary_conclusion']['can_advance_to_new_rollout']}**。",
        "入口条件为 augmented 模型在0.5阈值同时满足全体净救回>0、历史plan净救回>0、保存状态平均block<165。world_action仍为报告主模型；探索性候选按预定world→prefix→phase顺序取第一个通过者。辅助模型不会被改称主模型，辅助阈值不参与选择。", "",
        f"预定探索性候选：`{results['rollout_candidate_selection']['selected_family']}`。候选筛选不是独立确认，新场景rollout才负责验证。", "",
        "获取两个候选累计232 block，所有获取均计成本。相同获取次数随机期望、绝对低候选质量、全付费排序诊断及阶段分层均见RESULTS.json。普通候选没有165标签，不能计救回或推断其升级结果。", "",
        "旧PCA3冻结结果作为完整旧流程对照；新流程同时改变表示、训练目标和退出/排序拆分，不能把全部变化单独归因于取消PCA。paired_only与augmented的差别仅是退出头加入普通97候选，排序头训练数据不变。", "",
        "这些数据反复用于开发；场景留出仍不等于独立确认。标签是候选前8动作后固定97的延续结局，既非逐动作人工质量，也不能直接证明多次动态选预算后的闭环效果。源动作标签只绑定实际source_action，eager重放terminal hidden不进主模型。"]
    (output / "REPORT_ZH.md").write_text("\n".join(report) + "\n")
    print("QUALITY_V2_ANALYSIS_COMPLETE", mode, len(rows), len(ordinary), str(output), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired-root", type=Path, default=PAIRED_ROOT)
    parser.add_argument("--supplement-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    analyze(args.paired_root, args.supplement_root, args.output)
