import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from similarity_evaluator import HybridSimilarityEvaluator

SENTINEL = "END"
LONG_PROMPT_WORD_LIMIT = 180


def configure_console_utf8() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def read_multiline(label: str, allow_empty: bool = False) -> str:
    print(f"\n=== Paste {label} ===", flush=True)
    print(
        f"Press Enter, type {SENTINEL} on a new line, and press Enter when done:",
        flush=True,
    )
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == SENTINEL:
            break
        lines.append(line)

    text = "\n".join(lines).strip()
    if not text and not allow_empty:
        print(f"{label} was empty. Please try again.", flush=True)
        return read_multiline(label, allow_empty=False)
    return text


def load_text_file(path_str: str) -> str:
    path = Path(path_str)
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError(f"{path} is empty.")
    return text


def should_auto_force_stage2(resp_a: str, resp_b: str) -> bool:
    return (
        len(resp_a.split()) > LONG_PROMPT_WORD_LIMIT
        or len(resp_b.split()) > LONG_PROMPT_WORD_LIMIT
    )


def default_output_path() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("results") / f"compare_{stamp}.json"


def print_summary(result: dict[str, Any], out_path: Path) -> None:
    print("\n" + "=" * 60)
    print(f"Stage:              {result['stage_stopped']}")
    if "cosine_similarity" in result:
        print(f"Cosine similarity:  {result['cosine_similarity']}")
    print(f"Strict similarity:  {result['similarity']}")
    print(f"F1 overlap %:       {result['similarity_percent']}%")

    details = result.get("details")
    if details:
        breakdown = details["breakdown"]
        print(f"Breakdown counts:   {breakdown['counts']}")
        print(f"Breakdown %:        {breakdown['percentages']}")

        contradicting = details["contradicting"]
        minor_diff = details["minor_diff"]
        neutral = details["neutral"]
        similar = details["similar"]

        print(f"\n--- Contradicting Claims ({len(contradicting)}) ---")
        if not contradicting:
            print("  (none)")
        for item in contradicting:
            print(f"  [{item['direction']}] {item['claim']}")
            print(f"     Src: {item['quote_in_source']}")
            print(f"     Ref: {item['quote_in_reference']}")
            print(f"     Why: {item['reason']}")

        print(f"\n--- Minor Differences ({len(minor_diff)}) ---")
        if not minor_diff:
            print("  (none)")
        for item in minor_diff:
            print(f"  [{item['direction']}] {item['claim']}")
            print(f"     Src: {item['quote_in_source']}")
            print(f"     Ref: {item['quote_in_reference']}")
            print(f"     Why: {item['reason']}")

        print(f"\n--- Neutral Claims ({len(neutral)}) ---")
        if not neutral:
            print("  (none)")
        for item in neutral:
            print(f"  [{item['direction']}] {item['claim']}")

        print(f"\n--- Similar Claims: {len(similar)} ---")
    else:
        print("Details:            Exited before Stage 2 (use --force-stage2 for claim diff).")

    print(f"\nSaved full JSON to: {out_path.resolve()}")
    print("=" * 60, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare any two LLM responses or prompts using HybridSimilarityEvaluator."
    )
    parser.add_argument("file_a", nargs="?", help="Optional path to Response/Prompt A.")
    parser.add_argument("file_b", nargs="?", help="Optional path to Response/Prompt B.")
    parser.add_argument("--prompt", default=None, help="Optional original user prompt for context.")
    parser.add_argument("--out", default=None, help="Optional output JSON file path.")
    parser.add_argument(
        "--judge-model",
        default="gemini-3.5-flash-lite",
        help="Primary Gemini judge model.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--force-stage2",
        action="store_true",
        help="Skip Stage 0/1A/1B short-circuits and run full claim-level diff.",
    )
    mode.add_argument(
        "--auto",
        action="store_true",
        help="Use normal Stage 0/1A/1B routing even on long texts.",
    )
    parser.add_argument(
        "--no-strict-gate",
        action="store_true",
        help="Return F1 score instead of forcing similarity to 0.0 on contradictions.",
    )
    parser.add_argument(
        "--minor-diff-weight",
        type=float,
        default=0.5,
        help="Partial credit for minor_diff claims in F1 scoring (0.0 to 1.0).",
    )
    parser.add_argument("--low-sim-threshold", type=float, default=0.50)
    parser.add_argument("--high-entailment-threshold", type=float, default=0.90)
    return parser.parse_args()


def resolve_force_stage2(
    args: argparse.Namespace, resp_a: str, resp_b: str, interactive: bool
) -> bool:
    if args.force_stage2:
        return True
    if args.auto:
        return False

    auto_flag = should_auto_force_stage2(resp_a, resp_b)
    if not interactive:
        if auto_flag:
            print(
                f"Input exceeds {LONG_PROMPT_WORD_LIMIT} words; "
                "forcing Stage 2 to avoid local encoder truncation.",
                flush=True,
            )
        return auto_flag

    hint = "Y" if auto_flag else "N"
    choice = input(
        f"\nForce full Stage 2 claim diff? [y/n, Enter={hint}]: "
    ).strip().lower()
    if choice == "y":
        return True
    if choice == "n":
        return False
    return auto_flag


def run_once(
    evaluator: HybridSimilarityEvaluator,
    resp_a: str,
    resp_b: str,
    user_prompt: str | None,
    args: argparse.Namespace,
    interactive: bool,
) -> None:
    force_stage2 = resolve_force_stage2(args, resp_a, resp_b, interactive)
    result = evaluator.evaluate(
        resp_a=resp_a,
        resp_b=resp_b,
        user_prompt=user_prompt or None,
        low_sim_threshold=args.low_sim_threshold,
        high_entailment_threshold=args.high_entailment_threshold,
        strict_contradiction_gate=not args.no_strict_gate,
        minor_diff_weight=args.minor_diff_weight,
        force_stage2=force_stage2,
    )

    out_path = Path(args.out) if args.out else default_output_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print_summary(result, out_path)


def main() -> None:
    configure_console_utf8()
    args = parse_args()

    if bool(args.file_a) != bool(args.file_b):
        raise SystemExit("Provide both file_a and file_b, or provide neither for interactive mode.")

    evaluator = HybridSimilarityEvaluator(judge_model=args.judge_model)

    # File / CLI mode
    if args.file_a and args.file_b:
        resp_a = load_text_file(args.file_a)
        resp_b = load_text_file(args.file_b)
        run_once(evaluator, resp_a, resp_b, args.prompt, args, interactive=False)
        return

    # Interactive paste-A-then-paste-B mode
    while True:
        resp_a = read_multiline("Prompt / Response A")
        resp_b = read_multiline("Prompt / Response B")
        user_prompt = args.prompt
        if user_prompt is None:
            raw_prompt = input(
                "\nOptional original user prompt (press Enter to skip): "
            ).strip()
            user_prompt = raw_prompt or None

        run_once(evaluator, resp_a, resp_b, user_prompt, args, interactive=True)

        again = input("\nCompare another pair? [y/N]: ").strip().lower()
        if again != "y":
            break


if __name__ == "__main__":
    main()