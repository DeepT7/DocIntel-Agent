"""Interactive terminal harness for the RAG graph.

Run with ``python -m app.reasoning.rag_graph`` (or ``python -m app.reasoning.cli``).
"""

import time

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

from app.core.text import clean_text
from app.core.tracing import flush_traces
from app.reasoning.rag_graph import run_rag


def run_cli() -> None:
    """Interactive terminal harness: ask, inspect sources, read rendered answers."""
    console = Console()
    console.print(
        Panel.fit(
            "[bold]LangGraph RAG[/bold] — Q&A over LangChain/LangGraph documents\n"
            "Follow-up questions keep context. Commands: "
            "[cyan]:reset[/cyan] clear history · [cyan]:web[/cyan] toggle web · "
            "[cyan]:think[/cyan] toggle reasoning · [cyan]exit[/cyan]/[cyan]quit[/cyan] quit.",
            border_style="cyan",
        )
    )

    history: list[dict] = []
    allow_external = False
    thinking = False

    while True:
        turns = len(history) // 2
        prompt = f"\n[bold cyan]Question[/bold cyan][dim]({turns} turns)[/dim][bold cyan] >[/bold cyan] "
        try:
            query = clean_text(console.input(prompt)).strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break

        lowered = query.lower()
        if lowered in {"exit", "quit", ":q"}:
            break
        if lowered in {":reset", "reset", "clear"}:
            history.clear()
            console.print("[dim]Conversation history cleared.[/dim]")
            continue
        if lowered in {":web", "web"}:
            allow_external = not allow_external
            console.print(f"[dim]Web search: {'ON' if allow_external else 'OFF'}[/dim]")
            continue
        if lowered in {":think", "think"}:
            thinking = not thinking
            console.print(f"[dim]Thinking: {'ON' if thinking else 'OFF'}[/dim]")
            continue
        if not query:
            continue

        started = time.perf_counter()
        console.print("[dim]Retrieving and generating an answer...[/dim]")
        try:
            result = run_rag(
                query,
                chat_history=history,
                allow_external=allow_external,
                thinking=thinking,
            )
        except Exception as error:  # keep the REPL alive on provider failures
            console.print(f"[bold red]Error:[/bold red] {error}")
            continue
        elapsed = time.perf_counter() - started

        standalone = result.get("standalone_query", query)
        if standalone and standalone != query:
            console.print(f"[dim]↳ Standalone query:[/dim] [italic]{standalone}[/italic]")

        console.print(Rule("[bold green]Answer[/bold green]", style="green"))
        console.print(Markdown(result.get("answer", "")))

        sources = result.get("sources", [])
        if sources:
            table = Table(title=f"Sources ({len(sources)})", show_lines=False, expand=True)
            table.add_column("#", justify="right", style="dim", no_wrap=True)
            table.add_column("Title", style="bold", overflow="fold")
            table.add_column("Section", overflow="fold")
            table.add_column("URL", style="cyan", overflow="fold")
            for index, source in enumerate(sources, start=1):
                table.add_row(
                    str(index),
                    source.get("title", ""),
                    source.get("section_title_clean") or source.get("section_heading", ""),
                    source.get("url", ""),
                )
            console.print(table)

        console.print(f"[dim]⏱  {elapsed * 1000:.0f} ms[/dim]")

        answer = result.get("answer", "")
        if answer and not answer.startswith("I could not find"):
            history.append({"role": "user", "content": query})
            history.append({"role": "assistant", "content": answer})

    flush_traces()
    console.print("[dim]Bye.[/dim]")


if __name__ == "__main__":
    run_cli()
