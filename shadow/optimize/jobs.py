"""Job handler "optimize". params: model, operation, dataset?, split?, samples?, max_chrf_drop?, min_chrf?,
register_as?, accept_unverified?"""
from __future__ import annotations

from shadow import jobs
from shadow.optimize import core


@jobs.handler("optimize")
def optimize_job(ctx: jobs.JobContext, params: dict) -> dict:
    return core.optimize(params, ctx)
