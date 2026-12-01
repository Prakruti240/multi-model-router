"""Command line interface.

    python -m router.cli models
    python -m router.cli policies
    python -m router.cli route "why does this UFT script fail with error 809?"
    python -m router.cli compare "translate this to French"
    python -m router.cli complete "summarise the release notes" --policy cost_saver
    python -m router.cli optimize "Could you please kindly analyse the report" --level safe
    python -m router.cli serve

Output is deliberately ASCII-only: this is expected to run in a Windows
console, where a stray box-drawing character raises UnicodeEncodeError under
the legacy code page and takes the whole command down with it.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from router.compression import LEVELS, compress
from router.engine import NoEligibleModel
from router.features import RequestSpec
from router.policy import PolicyError
from router.registry import RegistryError
from router.providers.base import ProviderError
from router.runtime import RouterRuntime
from router.settings import load_settings


def _usd(value: float) -> str:
    return f"${value:.6f}"


def _request_from_args(args: argparse.Namespace) -> RequestSpec:
    return RequestSpec(
        prompt=args.prompt,
        system=args.system,
        task=args.task,
        max_output_tokens=args.max_output_tokens,
        has_images=args.images,
        needs_tools=args.tools,
        needs_json=args.json_mode,
        needs_thinking=args.thinking,
        effort=args.effort,
        optimize=args.optimize,
    )


def _print_models(runtime: RouterRuntime) -> None:
    print(f"{len(runtime.registry)} models ({len(runtime.registry.enabled())} enabled)\n")
    header = (
        f"{'id':<16} {'provider':<10} {'in/out $/MTok':>16} "
        f"{'ctx':>9} {'q':>5} {'tok/s':>6}  on"
    )
    print(header)
    print("-" * len(header))
    for spec in runtime.registry:
        price = f"{spec.price_in_per_mtok:.2f}/{spec.price_out_per_mtok:.2f}"
        print(
            f"{spec.id:<16} {spec.provider:<10} {price:>16} "
            f"{spec.context_window:>9,} {spec.quality:>5.2f} "
            f"{spec.output_tokens_per_sec:>6.0f}  {'y' if spec.enabled else 'n'}"
        )


def _print_policies(runtime: RouterRuntime) -> None:
    for policy in runtime.policies.all():
        default = "  (default)" if policy.name == runtime.policies.default_name else ""
        weights = policy.weights
        print(f"\n{policy.name}{default}")
        print(
            f"  weights     cost={weights.cost:.2f} "
            f"latency={weights.latency:.2f} quality={weights.quality:.2f}"
        )
        constraints = policy.constraints.as_dict()
        print(f"  constraints {constraints or 'none'}")
        if policy.description:
            print(f"  {policy.description}")


def _print_decision(decision: Any, *, verbose: bool) -> None:
    features = decision.features
    chosen = decision.chosen
    baseline = decision.baseline

    print(f"\n  ->  {decision.model_id}  ({decision.spec.display_name})")
    print(f"      provider      {decision.spec.provider} / {decision.spec.model_name}")
    print(f"      policy        {decision.policy.name}")
    print(
        f"      request       task={features.task} ({features.task_source}) "
        f"complexity={features.complexity:.2f} [{features.tier()}] "
        f"quality bar={features.required_quality:.2f}"
    )
    print(
        f"      tokens        ~{features.est_input_tokens} in / "
        f"~{features.est_output_tokens} out"
    )
    print(
        f"      estimate      {_usd(chosen.candidate.est_cost_usd)}  "
        f"{chosen.candidate.est_latency_ms:.0f} ms  "
        f"quality {chosen.candidate.quality:.2f}"
    )
    print(
        f"      vs flagship   {_usd(baseline.est_cost_usd)} on {baseline.model_id} "
        f"-> {baseline.savings_pct:.1f}% cheaper"
    )
    print(
        f"      scores        cost={chosen.cost_score:.2f} "
        f"latency={chosen.latency_score:.2f} quality={chosen.quality_score:.2f} "
        f"=> {chosen.total:.3f}"
    )
    print(f"      signals       {', '.join(features.signals) or 'none fired'}")

    if verbose:
        if decision.runners_up:
            print("\n      runners-up:")
            for candidate in decision.runners_up:
                flag = "" if candidate.sufficient else "  [below quality bar]"
                print(
                    f"        {candidate.model_id:<16} score={candidate.total:.3f}  "
                    f"{_usd(candidate.candidate.est_cost_usd)}  "
                    f"{candidate.candidate.est_latency_ms:>6.0f} ms{flag}"
                )
        if decision.rejections:
            print("\n      gated out:")
            for rejection in decision.rejections:
                print(
                    f"        {rejection.model_id:<16} {rejection.reason}"
                    f"{' -- ' + rejection.detail if rejection.detail else ''}"
                )


def _print_compression(prepared) -> None:
    result = prepared.prompt_compression
    if result.level == "off":
        return
    if not prepared.saved_tokens:
        print(f"      compression   {result.level}: no gain ({result.skipped_reason})")
        return
    rules = ", ".join(f"{rule} x{count}" for rule, count in result.transformations)
    print(
        f"      compression   {result.level}: {result.original_tokens} -> "
        f"{result.optimized_tokens} tokens "
        f"(-{prepared.saved_tokens}, {result.reduction_pct:.1f}%)"
    )
    if rules:
        print(f"      rules fired   {rules}")
    print(f"      sent          {prepared.prompt}")


def cmd_route(runtime: RouterRuntime, args: argparse.Namespace) -> int:
    decision, prepared = runtime.route_detailed(_request_from_args(args), args.policy)
    if args.json:
        payload = decision.as_dict()
        payload["compression"] = prepared.as_dict()
        print(json.dumps(payload, indent=2))
    else:
        _print_decision(decision, verbose=args.verbose)
        _print_compression(prepared)
    return 0


def cmd_compare(runtime: RouterRuntime, args: argparse.Namespace) -> int:
    results = runtime.router.route_all_policies(_request_from_args(args))
    width = max(len(name) for name in results)
    print(
        f"\n{'policy':<{width}}  {'picks':<16} {'cost':>12} {'latency':>9} "
        f"{'quality':>8} {'score':>7}"
    )
    print("-" * (width + 58))
    for name, result in results.items():
        if isinstance(result, NoEligibleModel):
            print(f"{name:<{width}}  no eligible model")
            continue
        candidate = result.chosen
        print(
            f"{name:<{width}}  {result.model_id:<16} "
            f"{_usd(candidate.candidate.est_cost_usd):>12} "
            f"{candidate.candidate.est_latency_ms:>7.0f}ms "
            f"{candidate.candidate.quality:>8.2f} {candidate.total:>7.3f}"
        )

    first = next((r for r in results.values() if not isinstance(r, NoEligibleModel)), None)
    if first is not None:
        features = first.features
        print(
            f"\ntask={features.task} complexity={features.complexity:.2f} "
            f"[{features.tier()}] quality bar={features.required_quality:.2f}"
        )
    return 0


def cmd_complete(runtime: RouterRuntime, args: argparse.Namespace) -> int:
    outcome = asyncio.run(runtime.complete(_request_from_args(args), args.policy))
    if args.json:
        print(json.dumps(outcome.as_dict(), indent=2))
        return 0

    _print_decision(outcome.decision, verbose=args.verbose)
    if outcome.prepared is not None:
        _print_compression(outcome.prepared)
    completion = outcome.completion
    print(
        f"\n      actual        {_usd(completion.cost_usd)}  "
        f"{completion.latency_ms:.0f} ms  "
        f"{completion.input_tokens} in / {completion.output_tokens} out"
    )
    print(f"\n{completion.text}\n")
    return 0


def cmd_optimize(runtime: RouterRuntime, args: argparse.Namespace) -> int:
    result = compress(args.text, args.level)
    if args.json:
        print(json.dumps({**result.as_dict(), "optimized_text": result.text}, indent=2))
        return 0

    print(f"\n  level         {result.level}")
    print(f"  tokens        {result.original_tokens} -> {result.optimized_tokens}")
    if result.applied:
        print(f"  saved         {result.saved_tokens} ({result.reduction_pct:.1f}%)")
    else:
        print(f"  saved         0  (skipped: {result.skipped_reason})")
    if result.transformations:
        print("\n  rules fired:")
        for rule, count in result.transformations:
            print(f"    {rule:<28} x{count}")
    print(f"\n  before: {args.text}")
    print(f"\n  after:  {result.text}\n")
    return 0


def cmd_models(runtime: RouterRuntime, args: argparse.Namespace) -> int:
    _print_models(runtime)
    return 0


def cmd_policies(runtime: RouterRuntime, args: argparse.Namespace) -> int:
    _print_policies(runtime)
    return 0


def cmd_serve(runtime: RouterRuntime, args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print("uvicorn is not installed: pip install -r requirements.txt", file=sys.stderr)
        return 1
    from router.service.app import create_app

    host = args.host or runtime.settings.host
    port = args.port or runtime.settings.port
    print(f"dashboard: http://{host}:{port}/   (provider mode: {runtime.settings.provider_mode})")
    uvicorn.run(create_app(runtime), host=host, port=port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="router",
        description="Route each request to the cheapest model good enough for it.",
    )
    parser.add_argument("--models", help="path to a models.yaml")
    parser.add_argument("--policies", help="path to a policies.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_request_args(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("prompt")
        sub.add_argument("--policy", help="policy name (default: the file's default)")
        sub.add_argument("--system", default=None, help="system prompt")
        sub.add_argument("--task", default=None, help="override task detection")
        sub.add_argument("--max-output-tokens", type=int, default=4096)
        sub.add_argument("--images", action="store_true", help="request includes images")
        sub.add_argument("--tools", action="store_true", help="request needs tool use")
        sub.add_argument("--json-mode", action="store_true", help="request needs JSON output")
        sub.add_argument("--thinking", action="store_true", help="request needs adaptive thinking")
        sub.add_argument(
            "--effort", choices=["low", "medium", "high", "xhigh", "max"], default=None
        )
        sub.add_argument(
            "--optimize",
            choices=list(LEVELS),
            default=None,
            help="prompt compression level (default: OPTIMIZE_PROMPTS)",
        )
        sub.add_argument("--json", action="store_true", help="emit the full decision as JSON")
        sub.add_argument("-v", "--verbose", action="store_true", help="show runners-up and rejections")

    route = subparsers.add_parser("route", help="decide without calling a model")
    add_request_args(route)
    route.set_defaults(func=cmd_route)

    compare = subparsers.add_parser("compare", help="route under every policy")
    add_request_args(compare)
    compare.set_defaults(func=cmd_compare)

    complete = subparsers.add_parser("complete", help="route, then call the chosen model")
    add_request_args(complete)
    complete.set_defaults(func=cmd_complete)

    optimize = subparsers.add_parser(
        "optimize", help="compress a prompt and show what changed"
    )
    optimize.add_argument("text")
    optimize.add_argument("--level", choices=list(LEVELS), default="safe")
    optimize.add_argument("--json", action="store_true")
    optimize.set_defaults(func=cmd_optimize)

    models = subparsers.add_parser("models", help="list the registry")
    models.set_defaults(func=cmd_models)

    policies = subparsers.add_parser("policies", help="list the policies")
    policies.set_defaults(func=cmd_policies)

    serve = subparsers.add_parser("serve", help="run the API and dashboard")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    settings = load_settings()
    if args.models:
        settings = settings.model_copy(update={"models_path": args.models})
    if args.policies:
        settings = settings.model_copy(update={"policies_path": args.policies})

    try:
        runtime = RouterRuntime(settings)
        return args.func(runtime, args)
    except NoEligibleModel as exc:
        print(f"\nno eligible model: {exc}\n", file=sys.stderr)
        for rejection in exc.rejections:
            print(
                f"  {rejection.model_id:<16} {rejection.reason}"
                f"{' -- ' + rejection.detail if rejection.detail else ''}",
                file=sys.stderr,
            )
        return 2
    except (RegistryError, PolicyError) as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except ProviderError as exc:
        print(f"provider error: {exc}", file=sys.stderr)
        return 3
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
