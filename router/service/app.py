"""HTTP surface.

Two endpoints carry the idea:

    POST /route     decide and explain, without calling a model. Free, instant,
                    and the one you reach for when someone asks "why did it
                    pick that?" -- you can replay any request as a dry run.
    POST /complete  decide, call the chosen model, report estimate vs actual.

The split exists because a routing decision is a valuable artefact on its own.
Being able to audit routing without spending anything is what makes the policy
weights tunable in practice.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from router.engine import NoEligibleModel
from router.features import extract
from router.policy import PolicyError
from router.providers.base import ProviderError
from router.registry import RegistryError
from router.runtime import RouterRuntime
from router.compression import compress
from router.service.schemas import ModelOut, OptimizeRequest, RouteRequest

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _model_out(spec) -> ModelOut:
    return ModelOut(
        id=spec.id,
        provider=spec.provider,
        model_name=spec.model_name,
        display_name=spec.display_name,
        enabled=spec.enabled,
        price_in_per_mtok=spec.price_in_per_mtok,
        price_out_per_mtok=spec.price_out_per_mtok,
        context_window=spec.context_window,
        max_output_tokens=spec.max_output_tokens,
        ttft_ms=spec.ttft_ms,
        output_tokens_per_sec=spec.output_tokens_per_sec,
        quality=spec.quality,
        quality_by_task=dict(spec.quality_by_task),
        capabilities=sorted(spec.capabilities),
    )


def create_app(runtime: RouterRuntime | None = None) -> FastAPI:
    app = FastAPI(
        title="Intelligent Multi-Model Router",
        version="0.1.0",
        description=(
            "Routes each request to the cheapest model that is good enough for "
            "it, under an explicit cost/latency/quality policy -- and explains "
            "every decision."
        ),
    )
    app.state.runtime = runtime or RouterRuntime()

    def rt(request: Request) -> RouterRuntime:
        return request.app.state.runtime

    # A request the policy forbids is a 422 with the per-model reasons, not an
    # opaque 500. The reasons are the actionable part: they tell you whether to
    # loosen the policy, enable a model, or shrink the request.
    @app.exception_handler(NoEligibleModel)
    async def _no_eligible(_: Request, exc: NoEligibleModel) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": "no_eligible_model",
                "detail": str(exc),
                "rejected": [rejection.as_dict() for rejection in exc.rejections],
            },
        )

    @app.exception_handler(PolicyError)
    async def _policy_error(_: Request, exc: PolicyError) -> JSONResponse:
        return JSONResponse(
            status_code=400, content={"error": "policy_error", "detail": str(exc)}
        )

    @app.exception_handler(RegistryError)
    async def _registry_error(_: Request, exc: RegistryError) -> JSONResponse:
        return JSONResponse(
            status_code=400, content={"error": "registry_error", "detail": str(exc)}
        )

    @app.exception_handler(ProviderError)
    async def _provider_error(_: Request, exc: ProviderError) -> JSONResponse:
        # 502: routing succeeded, the upstream model call did not.
        return JSONResponse(
            status_code=502, content={"error": "provider_error", "detail": str(exc)}
        )

    @app.get("/healthz")
    async def healthz(request: Request) -> dict[str, Any]:
        return {"status": "ok", **rt(request).describe()}

    @app.get("/models", response_model=list[ModelOut])
    async def models(
        request: Request, enabled_only: bool = Query(default=False)
    ) -> list[ModelOut]:
        registry = rt(request).registry
        specs = registry.enabled() if enabled_only else registry.all()
        return [_model_out(spec) for spec in specs]

    @app.get("/policies")
    async def policies(request: Request) -> dict[str, Any]:
        policy_set = rt(request).policies
        return {
            "default": policy_set.default_name,
            "policies": [policy.as_dict() for policy in policy_set.all()],
        }

    @app.post("/route")
    async def route(request: Request, body: RouteRequest) -> dict[str, Any]:
        try:
            decision, prepared = rt(request).route_detailed(
                body.to_spec(), body.policy
            )
        except (PolicyError, RegistryError):
            # Both subclass ValueError, so they must be re-raised ahead of the
            # generic handler below or they lose their own error shape.
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {**decision.as_dict(), "compression": prepared.as_dict()}

    @app.post("/route/compare")
    async def compare(request: Request, body: RouteRequest) -> dict[str, Any]:
        """Route the same request under every policy, side by side.

        The clearest demonstration that the weights do real work -- and the
        fastest way to spot a policy that has collapsed into agreeing with
        everything else.
        """
        runtime = rt(request)
        spec = body.to_spec()
        try:
            features = extract(spec)
        except (PolicyError, RegistryError):
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        results: dict[str, Any] = {}
        for name in runtime.policies.names():
            try:
                decision = runtime.router.route(spec, name)
            except NoEligibleModel as exc:
                results[name] = {
                    "eligible": False,
                    "detail": str(exc),
                    "rejected": [r.as_dict() for r in exc.rejections],
                }
                continue
            results[name] = {
                "eligible": True,
                "model_id": decision.model_id,
                "display_name": decision.spec.display_name,
                "est_cost_usd": round(decision.chosen.candidate.est_cost_usd, 8),
                "est_latency_ms": round(decision.chosen.candidate.est_latency_ms, 1),
                "quality": round(decision.chosen.candidate.quality, 4),
                "total_score": round(decision.chosen.total, 4),
            }
        return {
            "request": {
                "task": features.task,
                "complexity": features.complexity,
                "tier": features.tier(),
                "required_quality": features.required_quality,
                "prompt_preview": " ".join(body.prompt.split())[:160],
            },
            "by_policy": results,
        }

    @app.post("/complete")
    async def complete(request: Request, body: RouteRequest) -> dict[str, Any]:
        try:
            outcome = await rt(request).complete(body.to_spec(), body.policy)
        except (PolicyError, RegistryError):
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return outcome.as_dict()

    @app.post("/optimize")
    async def optimize(body: OptimizeRequest) -> dict[str, Any]:
        """Compress text and show exactly what changed.

        Separate from /route so the rewrite can be inspected before it is
        trusted with real traffic -- returns the before and after text plus
        every rule that fired, not just a token count.
        """
        try:
            result = compress(body.text, body.level)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            **result.as_dict(),
            "original_text": body.text,
            "optimized_text": result.text,
        }

    @app.get("/stats")
    async def stats(
        request: Request, recent: int = Query(default=25, ge=0, le=200)
    ) -> dict[str, Any]:
        return rt(request).telemetry.snapshot(recent=recent)

    @app.delete("/stats")
    async def reset_stats(request: Request) -> dict[str, str]:
        rt(request).telemetry.reset()
        return {"status": "reset"}

    @app.get("/", include_in_schema=False)
    async def dashboard() -> FileResponse:
        return FileResponse(_STATIC_DIR / "dashboard.html")

    return app


app = create_app()
