"""
RAG Pipeline Optimization with Token Recall evaluation.
"""

import argparse
import json
import logging
import pathlib
import time
import copy
import os
import asyncio
import re
import string
from collections import Counter
from typing import Dict, Any, List, Union, Tuple, cast
import numpy as np
from ConfigSpace import ConfigurationSpace, Integer, Categorical, ForbiddenGreaterThanRelation, Configuration, ForbiddenAndConjunction, ForbiddenEqualsClause
from smac import HyperparameterOptimizationFacade, Scenario

from learn2rag.evaluation.tools import read_dataset_qa
from learn2rag.pipeline.config import opt_config
from learn2rag.pipeline.operators import BasicPipeline
from learn2rag.pipeline.prov import Prov
from learn2rag.optimization.optimization_progress import OptimizationProgress

def normalize_answer(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def get_tokens(text: str) -> List[str]:
    return normalize_answer(text).split()


def token_recall(prediction: str, reference: str) -> float:
    reference_tokens = Counter(get_tokens(reference))
    prediction_tokens = Counter(get_tokens(prediction))
    common_tokens = reference_tokens & prediction_tokens
    num_common = sum(common_tokens.values())
    num_reference = sum(reference_tokens.values())

    return num_common / num_reference if num_reference else 1.0


def evaluate_token_recall(
    predictions: List[str], goldens: List[str]
) -> List[float]:
    return [token_recall(p, g) for p, g in zip(predictions, goldens)]

def load_registry(registry_source: Union[str, pathlib.Path, Dict[str, Any]] = "registry.json") -> dict[str, Any]:
    if isinstance(registry_source, dict):
        return registry_source


    p = pathlib.Path(registry_source)
    if not p.is_file():
       logging.error("registry file not found")
    with p.open() as f:
        return cast(Dict[str, Any], json.load(f))

# Fixing run_pipeline() to use BasicPipeline()
def run_pipeline (question: str, user: str) -> Tuple[str, str, float, float]: 
    prov = Prov()
    result = asyncio.run(
        BasicPipeline()(
            inputs={
                "question": question,
                "user": user,
            },
            prov=prov,
        )
    )

    answer = result["answer"]
    documents = result["documents"]

    search_time = sum(
        activity.endedAtTime - activity.startedAtTime
        for activity in prov.items
        if activity.label == "SearchOperator"
    )
    gen_time = sum(
        activity.endedAtTime - activity.startedAtTime
        for activity in prov.items
        if activity.label == "GenerationOperator"
    )

    context_parts = []
    for document in documents:
        payload = getattr(document, "payload", {}) or {}
        path = payload.get("path", "unknown") if isinstance(payload, dict) else "unknown"
        content = payload.get("content", "") if isinstance(payload, dict) else ""
        context_parts.append(f"Source: {path}\nContent: {content}")

    context = "\n\n".join(context_parts)

    return answer, context, search_time, gen_time


#I removed seed because there are no use for it
# removed dataset_name becuase it just use in yser config and now we inject it
def objective(config: Configuration,
    questions: List[Dict[str, Any]],
    state: Dict[str, Any],
    answers_dir: pathlib.Path, 
    prompt_map: Dict[str, Any],
    user: str
) -> float:
    state["trial_count"] += 1
    tid = state["trial_count"]
    cfg = dict(config)
    logging.info(f"Trial {tid}: {cfg}")
    t_start = time.time()
    state["progress"].trial_started(tid)

    if (
            (cfg["rewrite"] == "False" and cfg["rewrite_mode"] != "none") or
            (cfg["rewrite"] == "True" and cfg["rewrite_mode"] == "none") or
            (cfg["reranking"] == "False" and cfg["reranking_mode"] != "none") or
            (cfg["reranking"] == "True" and cfg["reranking_mode"] == "none") or
            (cfg["search_mode"] =="dense" and cfg["fusion_mode"] != "none") or
            (cfg["search_mode"] == "dense_sparse" and cfg["fusion_mode"] == "none")
    ):
        logging.warning(f"Trial {tid}: Invalid config skipped: {cfg}")
        cost = 1.0
        state["best_cost"] = min(state["best_cost"], cost)
        state["convergence"].append({"trial": tid, "cost": float(cost), "best_cost": float(state["best_cost"])})
        state["history"].append({
            "trial_id": tid,
            "config": cfg,
            "avg_token_recall_golden": 0.0,
            "cost": float(cost),
            "time_s": round(time.time() - t_start, 2),
            "search_s": 0.0,
            "gen_s": 0.0,
            "scoring_s": 0.0,
        })
        return float(cost)

    working_cfg = copy.deepcopy(opt_config)
    working_cfg.update({
        "top_k": cfg["top_k"],
        "search_mode": cfg["search_mode"],
        "reranking_mode": cfg["reranking_mode"],
        "rewrite_mode": cfg["rewrite_mode"],
        "fusion_mode": cfg["fusion_mode"],
        "reranking": cfg["reranking"],
        "rewrite": cfg["rewrite"],
        "prompt": prompt_map[cfg["prompt_template"]],
    })

    opt_config.clear()
    opt_config.update(working_cfg)

    predictions, goldens = [], []
    qa_pairs = []

    t_search, t_gen = 0.0, 0.0

    for q in questions:
        # Preserve the original “skip empty question” guard
        if not q.get("question"):
            continue
        try:
            answer, context, t_s, t_g = run_pipeline(q["question"], user)
            t_search += t_s
            t_gen += t_g
            predictions.append(answer)
            goldens.append(q["ground_truth"])
            qa_pairs.append({**q, "generated_answer": answer, "retrieved_context": context})
        except Exception as e:
            # Same behaviour as the old version: record a blank answer. TODO : check if we need this
            logging.warning(f"Trial {tid}, q{q.get('id','?')} failed: {e}")
            predictions.append("")
            goldens.append(q["ground_truth"])
            qa_pairs.append({**q, "generated_answer": "", "retrieved_context": ""})

    if not predictions:
        cost = 1.0
        state["best_cost"] = min(state["best_cost"], cost)
        state["convergence"].append({"trial": tid, "cost": float(cost), "best_cost": float(state["best_cost"])})
        state["history"].append({
            "trial_id": tid,
            "config": cfg,
            "avg_token_recall_golden": 0.0,
            "cost": float(cost),
            "time_s": round(time.time() - t_start, 2),
            "search_s": round(t_search, 2),
            "gen_s": round(t_gen, 2),
            "scoring_s": 0.0,
        })
        return float(cost)

    t_score = time.time()
    recall_scores = evaluate_token_recall(predictions, goldens)
    scoring_time = time.time() - t_score

    avg_token_recall = float(np.mean(recall_scores))
    cost = 1.0 - avg_token_recall
    total_time = time.time() - t_start

    trial_answers = {
        "trial_id": tid,
        "config": cfg,
        "cost": float(cost),
        "avg_token_recall_golden": float(avg_token_recall),
        "qa_pairs": qa_pairs,
    }
    answers_file = answers_dir / f"trial_{tid}_answers.json"
    with open(answers_file, "w") as f:
        json.dump(trial_answers, f, indent=2, default=str)

    state["best_cost"] = min(state["best_cost"], cost)
    state["convergence"].append({"trial": tid, "cost": float(cost), "best_cost": float(state["best_cost"])})
    state["history"].append({
        "trial_id": tid, "config": cfg,
        "avg_token_recall_golden": float(avg_token_recall),
        "cost": float(cost), "time_s": round(total_time, 2),
        "search_s": round(t_search, 2), "gen_s": round(t_gen, 2),
        "scoring_s": round(scoring_time, 2),
    })

    logging.info(
        f"Trial {tid}: token_recall_golden={avg_token_recall:.4f} cost={cost:.4f} "
        f"time={total_time:.1f}s (search={t_search:.1f} gen={t_gen:.1f} score={scoring_time:.1f})"
    )
    return float(cost)


def param_importance(smac: HyperparameterOptimizationFacade, output_path: pathlib.Path) -> Dict[str, Any]:
    params = list(smac.scenario.configspace.keys())
    configs, costs = [], []
    for key, val in smac.runhistory.items():
        configs.append(dict(smac.runhistory.get_config(key.config_id)))
        costs.append(val.cost)
    if len(configs) < 3:
        return {}

    raw = {}
    for p in params:
        groups : Dict[str, List[float]] = {}
        for c, cost in zip(configs, np.array(costs)):
            groups.setdefault(str(c[p]), []).append(cost)
        means = [np.mean(g) for g in groups.values()]
        raw[p] = float(np.var(means)) if len(means) > 1 else 0.0

    total = sum(raw.values())
    imp = {p: round(v / total, 4) for p, v in raw.items()} if total > 0 else raw
    ranking = sorted(imp, key=lambda k: imp[k], reverse=True)
    result = {"method": "variance_based", "ranking": ranking, "individual": imp}
    with open(output_path / "parameter_importance.json", "w") as f:
        json.dump(result, f, indent=2)
    return result

def run(
        dataset_name: str, max_questions: int, n_trials: int,
        output_dir: Union[str, pathlib.Path],
        registry_path: Union[str, pathlib.Path, Dict[str, Any]],
        user: str = 'anonymous',
        previous_config: Dict[str, Any] | None = None) -> Tuple[
        Dict[str, Any], List[Any], Dict[str, Any]]:
    logging.info(f"registry_path is : {registry_path}")
    registry = load_registry(registry_path)
    datasets = registry["datasets"]
    if dataset_name not in datasets:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(datasets.keys())}")
    dcfg = datasets[dataset_name]
    fields = dcfg["fields"]
    base_path = pathlib.Path(dcfg["path"])

    out = pathlib.Path(output_dir) / dataset_name
    out.mkdir(parents=True, exist_ok=True)
    answers_dir = out / "trial_answers"
    answers_dir.mkdir(parents=True, exist_ok=True)
    if base_path.suffix.lower() == '.csv':
        target_path = base_path
    else:
        target_path = base_path / 'source' / dcfg.get("subdirectory", "")

    logging.debug(f"target path for dataset is {target_path} ")

    qa = read_dataset_qa(target_path, split=dcfg["split"])
    if max_questions:
        qa = qa.select(range(min(max_questions, len(qa))))

    questions = [
        {
            "question": r[fields["q"]],
            "ground_truth": r[fields["a"]],
            "id": r.get(fields["id"], str(i)),
        }
        for i, r in enumerate(qa)
    ]
    prompt_map = registry["prompts"]

    cs = ConfigurationSpace(seed=42)
    cs.add([
        #Categorical("chunk_size", [250, 1000, 2000], default=1000),
        #Categorical("chunk_overlap", [50, 200], default=50),
        Integer("top_k", (1, 20), default=4),
        Categorical("search_mode", ["dense", "dense_sparse"], default="dense_sparse"),
        Categorical("reranking_mode", ["none", "reranking_with_flagreranker", "reranking_with_sentence_transformers"], default="none"),
        Categorical("rewrite_mode", ["none", "subqueries"], default="none"),
        Categorical("fusion_mode", ["none", "DBSF", "RRF"], default="DBSF"),
        Categorical("reranking", ["True", "False"], default="False"),
        Categorical("rewrite", ["True", "False"], default="False"),
        Categorical("prompt_template", list(prompt_map.keys()), default="default"),
    ])
    #cs.add(ForbiddenGreaterThanRelation(cs["chunk_overlap"], cs["chunk_size"]))
    for sm in ["dense"]:
        for fm in ["DBSF", "RRF"]:
            cs.add(ForbiddenAndConjunction(
                ForbiddenEqualsClause(cs["search_mode"], sm),
                ForbiddenEqualsClause(cs["fusion_mode"], fm),
            ))

    for sm in ["dense_sparse"]:
        cs.add(ForbiddenAndConjunction(
            ForbiddenEqualsClause(cs["search_mode"], sm),
            ForbiddenEqualsClause(cs["fusion_mode"], "none"),
        ))

    for rrm in ["reranking_with_flagreranker", "reranking_with_sentence_transformers"]:
        cs.add(ForbiddenAndConjunction(
            ForbiddenEqualsClause(cs["reranking"], "False"),
            ForbiddenEqualsClause(cs["reranking_mode"], rrm),
        ))

    cs.add(ForbiddenAndConjunction(
        ForbiddenEqualsClause(cs["reranking"], "True"),
        ForbiddenEqualsClause(cs["reranking_mode"], "none"),
    ))

    for rwm in ["subqueries"]:
        cs.add(ForbiddenAndConjunction(
            ForbiddenEqualsClause(cs["rewrite"], "False"),
            ForbiddenEqualsClause(cs["rewrite_mode"], rwm),
        ))

    cs.add(ForbiddenAndConjunction(
        ForbiddenEqualsClause(cs["rewrite"], "True"),
        ForbiddenEqualsClause(cs["rewrite_mode"], "none"),
    ))


    scenario = Scenario(
        cs,
        deterministic=True,
        n_trials=n_trials,
        #walltime_limit=7200,
        seed=42,
        output_directory=out / "smac_output",
    )
    state: Dict[str, Any] = {"trial_count": 0, "best_cost": 1.0, "convergence": [], "history": []}

    results_path = out / "optimization_results.json"
    default_config = cs.get_default_configuration()
    initial_configs = [default_config]

    logging.info(f"Default configuration: {dict(default_config)}")

    if previous_config is not None:
        previous_best = Configuration(cs, values=previous_config)

        if previous_best != default_config:
            initial_configs.append(previous_best)
            logging.info(f"Previous best configuration: {dict(previous_best)}")

    initial_design = HyperparameterOptimizationFacade.get_initial_design(
        scenario=scenario,
        n_configs=0,
        additional_configs=initial_configs
    )

    smac = HyperparameterOptimizationFacade(
        scenario=scenario,
        target_function=lambda config, seed=0: objective(
            config, questions, state, answers_dir,prompt_map, user),
        initial_design = initial_design, logging_level=False, overwrite=True
    )
    status_logger = logging.getLogger("status")
    progress = OptimizationProgress(
        total_trials=n_trials,
        logger=status_logger,
    )
    state["progress"] = progress
    progress.start()
    t0 = time.time()
    incumbent = smac.optimize()
    if isinstance(incumbent, list):
        best_cfg = incumbent[0].get_dictionary()
    else:
        best_cfg = incumbent.get_dictionary()
    best_config_raw = best_cfg.copy()
    best_cfg["prompt"] = prompt_map[best_cfg.pop("prompt_template")]
    importance = param_importance(smac, out)
    total_time = time.time() - t0
    #best_cfg = incumbent.get_dictionary()
    #results_path = out / "optimization_results.json"
    results_path.write_text(json.dumps({
        "best_config": best_cfg,
        "best_config_raw": best_config_raw,
        "run_history": state["history"],
        "convergence": state["convergence"],
        "parameter_importance": importance,
        "total_time_s": round(total_time, 2),
        "dataset": dataset_name,
        "metric": "token_recall_golden",
        "answers_dir":str(answers_dir),
    }, indent=2, default = str))
    progress.finish()
    return best_cfg, state["history"], importance

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", nargs='?', default="learn2rag.optimization")
    parser.add_argument("--dataset", type=str, default="WikiEval")
    parser.add_argument("--max_questions", type=int, default=2)
    parser.add_argument("--n_trials", type=int, default=2)
    parser.add_argument("--logging-config", type=str)
    parser.add_argument("--registry", type=str, default="registry.json")
    parser.add_argument("--output_dir", type=str, default="optimization_results_token_recall")
    args, _ = parser.parse_known_args()

    final_output_dir = pathlib.Path(args.output_dir)

    env_out = os.environ.get("PIPELINE_OPT_CONFIG")
    if not final_output_dir.exists() and env_out:
        final_output_dir = pathlib.Path(env_out).parent

    incumbent, history, importance = run(
        args.dataset, args.max_questions, args.n_trials,
        final_output_dir, args.registry
    )
    best = min(history, key=lambda x: x["cost"])
    print(f"\nBest config: {dict(incumbent)}")
    print(f"Token Recall (golden): {best['avg_token_recall_golden']:.4f}")
    if importance:
        print(f"\nParameter importance:")
        for i, p in enumerate(importance["ranking"], 1):
            print(f"  {i}. {p}: {importance['individual'][p]:.4f}")