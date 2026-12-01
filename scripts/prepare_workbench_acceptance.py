"""Bundle the frozen Workbench panel and trained 0.6B CPU acceptance notebook."""

from prepare_trained_harness_smoke import build

if __name__ == "__main__":
    print(
        build(
            job="tcin-workbench-acceptance",
            notebook="notebooks/workbench-acceptance.ipynb",
            title="TCIN Workbench Acceptance",
            kernel="tcin-harrier-0-6b",
            extra=[
                "testing/bench/run_v2.py",
                "testing/bench/v2_grader.py",
                "testing/bench/workbench_acceptance.py",
                "data/workbench-v2/manifest.json",
                "data/workbench-v2/original/cases.jsonl",
                "data/workbench-v2/annotated/outcomes.jsonl",
            ],
        )
    )
