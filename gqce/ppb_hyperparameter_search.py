"""Validation-only baseline grid search, immutable selection, and fixed-seed assessment."""

import copy
import itertools
import json
from pathlib import Path
import shutil
import tempfile

from benchmark_data import digest, file_digest, load_manifest, make_manifest, write_json

BASELINES = ("rf", "lightgbm", "mpnn", "attentivefp", "dmpnn", "ngnn")
FORMAL_SEEDS = (2022, 2032, 2042)


def add_commands(commands, run_parser):
    defaults = {a.dest: a.default for a in run_parser._actions if a.dest != "help"}
    for name in ("hpo-search", "hpo-freeze", "hpo-evaluate", "hpo-run"):
        p = commands.add_parser(
            name, help="Baseline validation search and fixed-configuration evaluation"
        )
        p.set_defaults(**defaults)
        p.add_argument("--manifest", default=defaults["manifest"])
        p.add_argument("--output", default="result/ppb_experiments_hpo")
        p.add_argument("--methods", nargs="+", choices=BASELINES, default=list(BASELINES))
        p.add_argument("--search-seed", type=int, default=9001)
        p.add_argument("--seeds", type=int, nargs="+", default=list(FORMAL_SEEDS))
        p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        p.add_argument("--epochs", type=int, default=400)
        p.add_argument("--min-epochs", type=int, default=0)
        p.add_argument("--patience", type=int, default=20)
        p.add_argument("--lr-patience", type=int, default=5)
        p.add_argument("--batch-size", type=int, default=16)
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--trees", type=int, default=500)
        p.add_argument("--execute", action="store_true")
        p.add_argument("--resume", action="store_true")
        p.add_argument("--reuse-from", type=Path, nargs="*", default=[])


def grid(method):
    if method not in BASELINES:
        raise ValueError("Only the six classical baselines participate in HPO")
    if method == "rf":
        return [
            dict(min_samples_leaf=a, max_features=b)
            for a, b in itertools.product((1, 3, 5), (0.33, 1.0))
        ]
    if method == "lightgbm":
        return [
            dict(num_leaves=a, min_child_samples=b)
            for a, b in itertools.product((15, 31, 63), (10, 20))
        ]
    return [
        dict(mpnn_depth=a, initial_lr=b) for a, b in itertools.product((2, 3, 4), (0.001, 0.0005))
    ]


def apply_parameters(base, method, parameters):
    if parameters not in grid(method):
        raise ValueError("Candidate parameters are outside the declared search space")
    settings = dict(base, tune=False)
    if method in ("rf", "lightgbm"):
        settings["tabular_params"] = dict(parameters)
    else:
        lr = parameters["initial_lr"]
        settings.update(mpnn_depth=parameters["mpnn_depth"], lr_stages=[lr, lr / 2, lr / 10])
    return settings


def case_indices(manifest, seeds):
    cases = [c for c in manifest["cases"] if c["train_fraction"] == 1 and c["model_seed"] in seeds]
    if len(cases) != len(seeds) or len({digest(c["indices"]) for c in cases}) != 1:
        raise ValueError("Formal seeds must exist and use one identical full-data split")
    return cases


def make_job(method, settings, case, manifest_id, code, runtime, phase, profile=None):
    identity = dict(
        method=method,
        settings=settings,
        case=case,
        manifest_id=manifest_id,
        implementation=code,
        runtime=runtime,
        phase=phase,
    )
    if profile is not None:
        identity["frozen_profile_id"] = profile
    run_id = f"{method}-{phase}-seed{case['model_seed']}-{digest(identity)[:12]}"
    return dict(
        run_id=run_id,
        identity=identity,
        groups=["main"] if phase == "fixed_evaluation" else ["hpo_search"],
    )


def make_search(cli):
    from ppb_experiments import implementation_hash, settings_from
    from ppb_experiment_training import runtime_protocol

    base_manifest = load_manifest(cli.manifest)
    if len(cli.seeds) != 3 or len(set(cli.seeds)) != 3 or cli.search_seed in cli.seeds:
        raise ValueError("Use three distinct formal seeds and a separate search seed")
    cases = case_indices(base_manifest, cli.seeds)
    if len(set(cli.methods)) != len(cli.methods) or not cli.methods:
        raise ValueError("Methods must be nonempty and unique")
    settings = settings_from(cli, base_manifest["sources"].get("smoke", False))
    settings["tune"] = False
    search_manifest = make_manifest(
        base_manifest["rows"],
        base_manifest["task_name"],
        base_manifest["split_type"],
        base_manifest["sources"],
        [1.0],
        [cli.search_seed],
        [cli.search_seed + 10000],
    )
    if search_manifest["cases"][0]["indices"] != cases[0]["indices"]:
        raise ValueError("Search changed the original data split")
    runtime, code = runtime_protocol(settings["device"]), implementation_hash()
    spec = dict(
        schema="ppb_experiments_validation_hpo_v1",
        source_manifest_id=base_manifest["manifest_id"],
        split_sha256=digest(cases[0]["indices"]),
        search_seed=cli.search_seed,
        formal_seeds=cli.seeds,
        methods=cli.methods,
        base_settings=settings,
        runtime=runtime,
        implementation=code,
        search_space={m: grid(m) for m in cli.methods},
        tie_break="higher validation Macro-F1, then shallower/lower-LR GNN, larger-leaf/fewer-feature RF, fewer-leaf/larger-minimum LightGBM",
    )
    spec["spec_id"] = digest(spec)
    jobs = []
    for method in cli.methods:
        for params in grid(method):
            job = make_job(
                method,
                apply_parameters(settings, method, params),
                search_manifest["cases"][0],
                search_manifest["manifest_id"],
                code,
                runtime,
                "validation_search",
            )
            job["candidate_parameters"] = params
            jobs.append(job)
    plan = dict(
        schema="ppb_experiments_hpo_search_plan_v1",
        manifest_id=search_manifest["manifest_id"],
        smoke=settings["smoke"],
        jobs=jobs,
        spec_id=spec["spec_id"],
    )
    plan["plan_id"] = digest(plan)
    root = Path(cli.output).resolve()
    plan.update(manifest_path=str(root / "manifests/search.json"), output_root=str(root / "search"))
    return spec, base_manifest, search_manifest, plan


def verify_digest(value, field):
    payload = {k: v for k, v in value.items() if k != field}
    if value[field] != digest(payload):
        raise ValueError(f"Modified {field}")


def read_spec(root):
    spec = json.loads((root / "search_spec.json").read_text(encoding="utf-8"))
    verify_digest(spec, "spec_id")
    source = load_manifest(root / "manifests/base.json")
    if source["manifest_id"] != spec["source_manifest_id"]:
        raise ValueError("Source manifest changed")
    return spec, source


def search(cli):
    from ppb_experiments import execute_plan, preflight

    spec, base, search_manifest, plan = make_search(cli)
    root = Path(cli.output).resolve()
    print(
        f"[hpo] {len(plan['jobs'])} search fits; seed={cli.search_seed}; validation only; formal fits={3 * len(cli.methods)}",
        flush=True,
    )
    if not cli.execute:
        return
    path = root / "search_spec.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != spec:
        raise ValueError(
            "Existing search uses a different specification; choose another output directory"
        )
    write_json(path, spec)
    write_json(root / "manifests/base.json", base)
    write_json(root / "manifests/search.json", search_manifest)
    write_json(root / "search_plan.json", plan)
    preflight(set(cli.methods))
    execute_plan(plan, Path(plan["output_root"]), cli.resume, collect=False)


def tie_key(method, parameters):
    if method == "rf":
        return (-parameters["min_samples_leaf"], parameters["max_features"])
    if method == "lightgbm":
        return (parameters["num_leaves"], -parameters["min_child_samples"])
    return (parameters["mpnn_depth"], parameters["initial_lr"])


def freeze(cli):
    from ppb_experiments import implementation_hash, verify_result, write_csv

    root = Path(cli.output).resolve()
    spec, base = read_spec(root)
    if implementation_hash() != spec["implementation"]:
        raise ValueError("Source code changed after search; do not mix search implementations")
    plan = json.loads((root / "search_plan.json").read_text(encoding="utf-8"))
    # Reconstruct expected jobs so missing or replaced candidates cannot alter selection.
    manifest = load_manifest(root / "manifests/search.json")
    expected = []
    for method in spec["methods"]:
        for parameters in spec["search_space"][method]:
            job = make_job(
                method,
                apply_parameters(spec["base_settings"], method, parameters),
                manifest["cases"][0],
                manifest["manifest_id"],
                spec["implementation"],
                spec["runtime"],
                "validation_search",
            )
            job["candidate_parameters"] = parameters
            expected.append(job)
    if plan["jobs"] != expected or plan["spec_id"] != spec["spec_id"]:
        raise ValueError("Search plan differs from the locked specification")
    ranked = {m: [] for m in spec["methods"]}
    rows = []
    for job in expected:
        directory = root / "search/runs" / job["run_id"]
        path = directory / "result.json"
        if not path.is_file():
            raise ValueError(f"Search is incomplete: {job['run_id']}")
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["identity"] != job["identity"] or result.get("status") != "complete":
            raise ValueError("Candidate result identity/status mismatch")
        verify_result(result, manifest, job["identity"]["case"], directory=directory)
        score = result["metrics"]["valid"]["macro_f1"]
        ranked[job["identity"]["method"]].append((score, job, path))
        rows.append(
            dict(
                method=job["identity"]["method"],
                search_seed=spec["search_seed"],
                parameters=json.dumps(job["candidate_parameters"], sort_keys=True),
                validation_macro_f1=score,
                run_id=job["run_id"],
                result_sha256=file_digest(path),
            )
        )
    profiles = {}
    for method, candidates in ranked.items():
        score, job, path = sorted(
            candidates, key=lambda c: (-c[0], tie_key(method, c[1]["candidate_parameters"]))
        )[0]
        profiles[method] = dict(
            parameters=job["candidate_parameters"],
            settings=job["identity"]["settings"],
            validation_macro_f1=score,
            source_run_id=job["run_id"],
            source_result_sha256=file_digest(path),
        )
    frozen = dict(
        schema="ppb_experiments_frozen_baselines_v1",
        spec_id=spec["spec_id"],
        source_manifest_id=base["manifest_id"],
        split_sha256=spec["split_sha256"],
        search_seed=spec["search_seed"],
        formal_seeds=spec["formal_seeds"],
        runtime=spec["runtime"],
        implementation=spec["implementation"],
        profiles=profiles,
    )
    frozen["frozen_id"] = digest(frozen)
    path = root / "frozen_configs.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != frozen:
        raise ValueError("Frozen configuration differs; do not overwrite a finished selection")
    write_json(path, frozen)
    write_csv(root / "search_candidates.csv", rows)
    for method, profile in profiles.items():
        print(
            f"[frozen] {method}: {profile['parameters']}; valid_macro_f1={profile['validation_macro_f1']:.6f}",
            flush=True,
        )
    return frozen


def evaluation_plan(root):
    from ppb_experiments import implementation_hash
    from ppb_experiment_training import runtime_protocol

    spec, manifest = read_spec(root)
    frozen = json.loads((root / "frozen_configs.json").read_text(encoding="utf-8"))
    verify_digest(frozen, "frozen_id")
    if (
        frozen["spec_id"] != spec["spec_id"]
        or frozen["source_manifest_id"] != manifest["manifest_id"]
    ):
        raise ValueError("Frozen profile is bound to another search/data manifest")
    if frozen["implementation"] != implementation_hash():
        raise ValueError("Source code changed after configuration freezing")
    if set(frozen["profiles"]) != set(spec["methods"]):
        raise ValueError("Frozen profile method set differs from the search")
    jobs = []
    for method, profile in frozen["profiles"].items():
        if profile["settings"] != apply_parameters(
            spec["base_settings"], method, profile["parameters"]
        ):
            raise ValueError("Frozen settings do not match the searched candidate")
        settings = profile["settings"]
        if runtime_protocol(settings["device"]) != frozen["runtime"]:
            raise ValueError("Runtime differs from the search environment")
        for case in case_indices(manifest, frozen["formal_seeds"]):
            jobs.append(
                make_job(
                    method,
                    copy.deepcopy(settings),
                    case,
                    manifest["manifest_id"],
                    frozen["implementation"],
                    frozen["runtime"],
                    "fixed_evaluation",
                    frozen["frozen_id"],
                )
            )
    plan = dict(
        schema="ppb_experiments_fixed_hpo_evaluation_v1",
        manifest_id=manifest["manifest_id"],
        smoke=manifest["sources"].get("smoke", False),
        frozen_id=frozen["frozen_id"],
        jobs=jobs,
    )
    plan["plan_id"] = digest(plan)
    plan.update(
        manifest_path=str(root / "manifests/base.json"), output_root=str(root / "evaluation")
    )
    return plan


def compatible(source, job):
    from ppb_experiments import implementation_hash

    old, new = source["identity"], job["identity"]
    if source.get("status") != "complete" or old["method"] != new["method"]:
        return False
    if (
        old["manifest_id"] != new["manifest_id"]
        or old["case"] != new["case"]
        or old["runtime"] != new["runtime"]
    ):
        return False
    if (
        old["implementation"] != implementation_hash()
        or old.get("phase") == "validation_search"
    ):
        return False
    method = new["method"]
    settings = new["settings"]
    if method in ("rf", "lightgbm"):
        previous = old["settings"]
        params = source["selected_parameters"]
        if any(previous[k] != settings[k] for k in ("trees", "class_weight", "smoke")):
            return False
        if any(params.get(k) != v for k, v in settings["tabular_params"].items()):
            return False
        if params.get("n_estimators") != settings["trees"]:
            return False
        if method == "lightgbm" and (
            params.get("learning_rate") != 0.05 or params.get("reg_lambda") != 1.0
        ):
            return False
        return True
    a = {k: v for k, v in source["selected"]["settings"].items() if k != "tune"}
    b = {k: v for k, v in settings.items() if k != "tune"}
    return a == b and old["implementation"] == new["implementation"]


def import_results(plan, roots):
    from ppb_experiments import verify_result

    manifest = load_manifest(plan["manifest_path"])
    output = Path(plan["output_root"])
    decisions = []
    available = []
    for location in roots:
        location = location.resolve()
        runs = location / "runs" if (location / "runs").is_dir() else location
        if runs == output / "runs":
            raise ValueError("Reuse source must be separate from the evaluation destination")
        available.extend(sorted(runs.glob("*/result.json")))
    for job in plan["jobs"]:
        destination = output / "runs" / job["run_id"]
        if destination.exists():
            decisions.append(dict(run_id=job["run_id"], action="keep_existing_evaluation_progress"))
            continue
        for path in available:
            source = json.loads(path.read_text(encoding="utf-8"))
            if not compatible(source, job):
                continue
            verify_result(source, manifest, job["identity"]["case"], directory=path.parent)
            filename = (
                "selected_model.joblib"
                if job["identity"]["method"] in ("rf", "lightgbm")
                else "selected_model.pt"
            )
            if not (path.parent / filename).is_file():
                continue
            staging = output / "staging"
            staging.mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix="reuse-", dir=staging))
            shutil.copytree(
                path.parent,
                stage,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("RUNNING.lock", "*.tmp"),
            )
            write_json(stage / "source_result.json", source)
            result = copy.deepcopy(source)
            result.update(
                identity=job["identity"],
                directory=str(destination),
                selection="frozen_configuration",
                reuse_source=dict(
                    directory=str(path.parent),
                    identity=source["identity"],
                    sha256=file_digest(path),
                ),
            )
            write_json(stage / "result.json", result)
            write_json(stage / "config.json", dict(job, manifest_path=plan["manifest_path"]))
            destination.parent.mkdir(parents=True, exist_ok=True)
            stage.rename(destination)
            decisions.append(
                dict(
                    run_id=job["run_id"],
                    action="reuse_compatible_completed_result",
                    source=str(path),
                )
            )
            print(f"[hpo-reuse] {job['run_id']}", flush=True)
            break
        else:
            decisions.append(
                dict(
                    run_id=job["run_id"],
                    action="train_fixed_configuration",
                    reason="No verified compatible completed result",
                )
            )
    write_json(output / "reuse_decisions.json", decisions)


def evaluate(cli):
    from ppb_experiments import execute_plan, preflight

    root = Path(cli.output).resolve()
    plan = evaluation_plan(root)
    print(f"[hpo] fixed evaluation: {len(plan['jobs'])} jobs; no per-seed tuning", flush=True)
    if not cli.execute:
        return
    preflight({j["identity"]["method"] for j in plan["jobs"]})
    if cli.reuse_from:
        import_results(plan, cli.reuse_from)
    execute_plan(plan, Path(plan["output_root"]), cli.resume)


def dispatch(cli):
    from ppb_experiments import claim_lock

    root = Path(cli.output).resolve()
    mutating = cli.execute or cli.command == "hpo-freeze"
    if mutating:
        root.mkdir(parents=True, exist_ok=True)
        claim_lock(root / "HPO.lock", cli.resume)
    try:
        if cli.command == "hpo-search":
            search(cli)
        elif cli.command == "hpo-freeze":
            freeze(cli)
        elif cli.command == "hpo-evaluate":
            evaluate(cli)
        else:
            search(cli)
            if cli.execute:
                freeze(cli)
                evaluate(cli)
    finally:
        if mutating:
            (root / "HPO.lock").unlink()
