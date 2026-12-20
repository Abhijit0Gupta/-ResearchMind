from time import perf_counter
from agents import (
    build_reader_agent, build_search_agent, writer_chain, critic_chain
)


def run_research_pipeline(topic: str) -> dict:
    topic = topic.strip()
    if not topic:
        raise ValueError("Please enter a research topic.")

    state = {}
    started = perf_counter()
    stage = "Search Agent"

    def run_step(name, action):
        print(f"\n{'=' * 50}\n{name} is working...", flush=True)
        start = perf_counter()
        result = action()
        print(f"{name} completed in {perf_counter() - start:.2f}s", flush=True)
        print(result, flush=True)
        return result

    try:
        state["search_results"] = run_step(stage, lambda: build_search_agent().invoke(
            {"messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]},
            config={"recursion_limit": 12}
        )["messages"][-1].content)

        stage = "Reader Agent"
        state["scraped_content"] = run_step(stage, lambda: build_reader_agent().invoke(
            {"messages": [("user", f"Select the most relevant URL about {topic}, scrape it once, and summarize the content with its source URL.\n\nSearch Results:\n{state['search_results']}")]},
            config={"recursion_limit": 12}
        )["messages"][-1].content)

        stage = "Writer Chain"
        research = (
            f"SEARCH RESULTS:\n{state['search_results']}\n\n"
            f"DETAILED SCRAPED CONTENT:\n{state['scraped_content']}"
        )
        state["report"] = run_step(stage, lambda: writer_chain.invoke(
            {"topic": topic, "research": research}
        ))

        stage = "Critic Chain"
        state["feedback"] = run_step(stage, lambda: critic_chain.invoke(
            {"report": state["report"]}
        ))
    except Exception as exc:
        raise RuntimeError(f"{stage} failed: {exc}") from exc
    finally:
        print(f"\nTotal elapsed time: {perf_counter() - started:.2f}s", flush=True)

    return state


if __name__ == "__main__":
    try:
        run_research_pipeline(input("\nEnter a research topic: "))
    except (ValueError, RuntimeError) as exc:
        print(f"\nError: {exc}")
        raise SystemExit(1) from None