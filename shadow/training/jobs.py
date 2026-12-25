"""Job handlers "train" and "distill". `params` are the fields of TrainConfig."""
from __future__ import annotations

from shadow import jobs
from shadow.training import trainer, voice
from shadow.training.config import DISTILL, load_config


def execute(cfg, ctx, run=None) -> dict:
    run = run or trainer.run_directory(cfg)
    return voice.train_voice(cfg, ctx, run) if cfg.task == "voice" else trainer.train(cfg, ctx, run)


@jobs.handler("train")
def train_job(ctx: jobs.JobContext, params: dict) -> dict:
    cfg = load_config(params)
    # One run folder per job, so a retried or resumed job continues from its own checkpoints.
    return execute(cfg, ctx, trainer.run_directory(cfg, ctx.job_id))


@jobs.handler("distill")
def distill_job(ctx: jobs.JobContext, params: dict) -> dict:
    if params.get("method") not in DISTILL:
        raise ValueError(f"A distill job needs method: one of {', '.join(DISTILL)}")
    return train_job(ctx, params)
