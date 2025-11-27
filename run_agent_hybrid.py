import json
import click
from agent.graph_hybrid import HybridAnalyticsGraph


@click.command()
@click.option("--batch", type=str, required=True, help="Path to input JSONL questions.")
@click.option("--out", type=str, required=True, help="Path to output JSONL results.")
def run(batch, out):
    graph = HybridAnalyticsGraph()

    outputs = []
    with open(batch, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            result = graph.run(item)
            outputs.append(result)

    with open(out, "w", encoding="utf-8") as f:
        for obj in outputs:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"Done. Outputs written to: {out}")


if __name__ == "__main__":
    run()
