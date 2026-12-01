"""Stage the paired 8B representation probe using the established capacity job packager."""

from prepare_qwen_capacity import build

if __name__ == "__main__":
    print(
        build("tcin-qwen-representation-v1", "qwen-representation-v1.ipynb", probe=True)
    )
