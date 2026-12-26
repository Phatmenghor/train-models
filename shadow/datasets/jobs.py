"""Job handlers: dataset_download, dataset_import, dataset_clean, dataset_validate."""
from __future__ import annotations

import json

from shadow import jobs
from shadow.datasets import catalog, importers, store, validate


@jobs.handler("dataset_download")
def download_job(context: jobs.JobContext, params: dict) -> dict:
    """params: source_id, limit? (sample only that many recordings), language?"""
    def progress(fraction: float, name: str) -> None:
        context.check()  # pause/cancel keeps the .part file, so a retry resumes
        context.progress(fraction, "download", name)

    result = catalog.download(params["source_id"], progress, params.get("limit"),
                              params.get("language", ""))
    context.log(f"Downloaded {params['source_id']} ({result['license']})")
    return result


@jobs.handler("dataset_import")
def import_job(context: jobs.JobContext, params: dict) -> dict:
    """params: dataset, path, kind, km_path?, source?, license?, consent?, speaker?, fields?, columns?"""
    result = importers.run_import(params, context.job_id, context.directory, context.check,
                                  lambda n: context.progress(0.5, "import", f"{n} records"))
    context.log(f"Imported {result['imported']} records into {result['dataset']}")
    return result


def _each(context: jobs.JobContext, name: str, stage: str, work) -> int:
    """Run `work` on every record in batches, checkpointing the last finished id."""
    total = next((d["records"] for d in store.list_datasets() if d["name"] == name), None)
    if total is None:
        raise KeyError(f"No dataset {name}")
    checkpoint = context.directory / f"{stage}.json"
    state = json.loads(checkpoint.read_text()) if checkpoint.exists() else {"last": 0, "done": 0}
    while batch := store.records(name, state["last"], 100):
        context.check()
        store.update_many([(item["id"], fields) for item in batch if (fields := work(item))])
        state = {"last": batch[-1]["id"], "done": state["done"] + len(batch)}
        checkpoint.write_text(json.dumps(state))
        context.progress(0.9 * state["done"] / total, stage, f"{state['done']}/{total}")
    checkpoint.unlink(missing_ok=True)  # an explicit re-run of a completed job starts over
    return state["done"]


def _validate(context: jobs.JobContext, name: str) -> dict:
    kind, root = store.get(name)["kind"], store.directory(name)
    count = _each(context, name, "validate", lambda item: validate.check_record(item, kind, root))
    context.progress(0.92, "duplicates", "Comparing records")
    duplicates = validate.find_duplicates(name, check=context.check)
    # Duplicate flags change the scores of the flagged records.
    store.update_many([(item["id"], validate.check_record(item, kind, root)) for item in store.iter_records(name)
                       if any(issue.startswith("near_duplicate") for issue in item["issues"])])
    stats = store.stats(name)
    return {"dataset": name, "validated": count, **duplicates, "issues": stats["issues"],
            "mean_quality_score": stats["mean_quality_score"]}


@jobs.handler("dataset_validate")
def validate_job(context: jobs.JobContext, params: dict) -> dict:
    """params: dataset"""
    return _validate(context, params["dataset"])


@jobs.handler("dataset_clean")
def clean_job(context: jobs.JobContext, params: dict) -> dict:
    """Normalize Unicode (originals are kept per record), then validate. params: dataset"""
    name = params["dataset"]
    kind = store.get(name)["kind"]
    changed = context.directory / "changed.txt"

    def clean(item: dict) -> dict:
        if changes := validate.clean_record(item, kind):
            with changed.open("a") as handle:
                handle.write(f"{item['id']}\n")
        return changes

    _each(context, name, "clean", clean)
    count = len(set(changed.read_text().split())) if changed.exists() else 0
    return {**_validate(context, name), "normalized": count}
