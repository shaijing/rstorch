"""Reproduce a declaration snapshot and compare the Rust AST with torchgen."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schema_ast(func):
    from torchgen.model import ListType, OptionalType

    def ty(t):
        if isinstance(t, ListType):
            return {"List": {"element": ty(t.elem), "size": t.size}}
        if isinstance(t, OptionalType):
            return {"Optional": ty(t.elem)}
        return {"Base": str(t)}

    def value(v):
        a = v.annotation
        alias = None if a is None else dict(
            before=list(a.alias_set), after=list(a.alias_set_after), writes=a.is_write
        )
        return dict(name=v.name, ty=ty(v.type), alias=alias)

    kw = {a.name for a in func.arguments.flat_kwarg_only + list(func.arguments.out)}
    return dict(name="aten::" + str(func.name.name), overload=func.name.overload_name,
                arguments=[dict(value=value(a), default=a.default, keyword_only=a.name in kw)
                           for a in func.schema_order_arguments()],
                returns=[value(v) for v in func.returns])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site", type=Path, help="site-packages containing torchgen")
    p.add_argument("snapshot", type=Path)
    p.add_argument("--generator", default="target/debug/rth-gen")
    p.add_argument("--export", type=Path, help="write a new snapshot without overwriting")
    args = p.parse_args()
    sys.path.insert(0, str(args.site.resolve()))
    from torchgen.gen import compute_declaration_yaml, format_yaml, parse_native_yaml
    from torchgen.model import DispatchKey
    import yaml

    root = args.site / "torchgen/packaged/ATen/native"
    native, tags = root / "native_functions.yaml", root / "tags.yaml"
    ignored = "MPS SparseMPS SparseCsrMPS XPU MTIA".split()
    functions = parse_native_yaml(str(native), str(tags),
                                  {DispatchKey[k] for k in ignored}).native_functions
    expected = {str(f.func.name): schema_ast(f.func) for f in functions}
    generated = format_yaml([compute_declaration_yaml(f) for f in functions]).encode()
    if args.export:
        with args.export.open("xb") as out:
            out.write(generated)

    def audit(path):
        return json.loads(subprocess.check_output([args.generator, path, "--audit"]))

    report = audit(args.snapshot)
    actual = {}
    # Registered releases may synthesize metadata methods after parsing.
    native_names = {d["operator_name"] + ("." + d["overload_name"] if d["overload_name"] else "")
                    for d in yaml.load(args.snapshot.read_bytes(), Loader=getattr(yaml,"CSafeLoader",yaml.SafeLoader))}
    for row in report["records"]:
        if row["namespace"] == "aten" and row["variant"] == "base" and row["schema"]:
            key = row["operator"] + ("." + row["overload"] if row["overload"] else "")
            if key in native_names:
                actual[key] = row["ast"]
    for key in sorted(expected.keys() | actual.keys()):
        if expected.get(key) != actual.get(key):
            sys.exit(f"AST mismatch for {key}: torchgen={expected.get(key)} Rust={actual.get(key)}")

    if generated != args.snapshot.read_bytes():
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "generated.yaml"
            path.write_bytes(generated)
            if audit(path)["records"] != report["records"]:
                sys.exit("Binding audit differs despite equivalent dispatcher ASTs")
        if yaml.safe_load(generated) != yaml.safe_load(args.snapshot.read_bytes()):
            sys.exit("Declaration metadata differs with equivalent binding audits")
        sys.exit("Serialization differs with equivalent YAML data")

    import platform
    import runpy
    version = runpy.run_path(str(args.site / "torch/version.py"))
    print(json.dumps(dict(torch=version["__version__"], commit=version["git_version"],
                          python=platform.python_version(), pyyaml=yaml.__version__,
                          ignored=ignored, schemas=len(expected), native_sha256=digest(native),
                          tags_sha256=digest(tags), sha256=digest(args.snapshot)), indent=2))


if __name__ == "__main__":
    main()
