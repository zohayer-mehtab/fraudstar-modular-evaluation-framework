"""Run a preserved pipeline with portable dataset paths."""
import argparse
import ast
from pathlib import Path
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", choices=["base", "graph"], required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int)
    args, remaining = parser.parse_known_args()
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    folder = args.data_dir.resolve()
    if not folder.is_dir():
        parser.error("dataset directory does not exist")
    filename = "attentive_subtab_v2_core.py" if args.pipeline == "base" else "attentive_subtab_v3_graph.py"
    source = Path(__file__).resolve().parents[1] / "reference" / filename
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    class PortableSettings(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, str) and node.value.startswith("D:/Datasets/"):
                return ast.copy_location(ast.Constant(str(folder)), node)
            return node
        def visit_AnnAssign(self, node):
            self.generic_visit(node)
            if args.batch_size is not None and isinstance(node.target, ast.Name) and node.target.id == "batch_size":
                node.value = ast.Constant(args.batch_size)
            return node
    tree = ast.fix_missing_locations(PortableSettings().visit(tree))
    sys.path.insert(0, str(source.parent))
    sys.argv = [str(source), "--data-dir", str(folder)] + remaining
    namespace = {"__name__": "__main__", "__file__": str(source), "__package__": None}
    exec(compile(tree, str(source), "exec"), namespace)

if __name__ == "__main__":
    main()
