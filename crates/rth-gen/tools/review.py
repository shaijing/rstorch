"""Compare two rth-gen --audit files by dispatcher identity, including variants."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def index(report):
    if report["format"] != 1:
        raise ValueError("unsupported audit format")
    rows = {}
    for row in report["records"]:
        key = f"{row['namespace']}::{row['operator']}"
        if row["overload"]:
            key += "." + row["overload"]
        key += "/" + row["variant"]
        if key in rows:
            raise ValueError(f"duplicate identity {key}")
        rows[key] = row
    return rows


def review(rows):
    groups = defaultdict(list)
    families = defaultdict(list)
    excluded, defaults = {}, {}
    for key, row in rows.items():
        groups[key.split("/")[0]].append((key, row))
        if row["reason"] == "policy":
            excluded[key] = row["changes"]
        if row["ast"]:
            args = row["ast"]["arguments"]
            writes = [a for a in args if (a["value"]["alias"] or {}).get("writes")]
            aliases = [v["alias"] for v in row["ast"]["returns"]]
            kind = ("out" if any(a["keyword_only"] for a in writes) else
                    "inplace" if writes and row["operator"].endswith("_") else
                    "mutable" if writes else "view" if any(aliases) else "functional")
            root = row["operator"].removesuffix("_") if kind == "inplace" else row["operator"]
            families[root].append(dict(key=key, kind=kind, decision=row["decision"],
                                       writes=[a["value"]["name"] for a in writes],
                                       aliases=aliases, signature=row["signature"]))
    for group in groups.values():
        for key, row in group:
            if row["decision"] != "selected":
                continue
            for d in row["defaults"]:
                explicit = [k for k, v in group if v["decision"] == "selected"
                            and not any(x["parameter"] == d["parameter"] for x in v["defaults"])]
                defaults[key + "/" + d["parameter"]] = dict(**d, explicit=explicit)
    return dict(counts=Counter(r["decision"] for r in rows.values()),
                excluded=excluded, defaults=defaults, families=families)


def compare(old, new):
    changes = defaultdict(dict)
    for key in sorted(old.keys() | new.keys()):
        a, b = old.get(key), new.get(key)
        left, right = (r and r["signature"] for r in (a, b))
        if bool(left) != bool(right):
            changes["added" if right else "removed"][key] = right or left
        if b and b["reason"] in ("argument_type", "return_type", "non_trailing_default",
                                 "call_target") and (not a or a["reason"] != b["reason"]):
            changes["new_unsupported"][key] = b["detail"]
        if not a or not b:
            continue
        if left and right:
            names = [[s.split("(")[0].split("<")[0] for s in sig["rust"]]
                     for sig in (left, right)]
            if names[0] != names[1] or left["symbol"] != right["symbol"]:
                changes["renamed"][key] = names
            if left != right:
                changes["signature"][key] = [left, right]
        for field in ("schema", "decision", "reason", "detail", "changes", "defaults",
                      "cpp_defaults"):
            if json.dumps(a.get(field), sort_keys=True) != json.dumps(b.get(field), sort_keys=True):
                changes[field][key] = [a.get(field), b.get(field)]
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--review", type=Path, help="also write a family and default audit")
    args = parser.parse_args()
    reports = [json.loads(path.read_text()) for path in (args.before, args.after)]
    old, new = map(index, reports)
    if args.review:
        args.review.write_text(json.dumps(review(new), indent=2, sort_keys=True) + "\n")
    changes = compare(old, new)
    sources = [{k: r[k] for k in ("version", "sha256")} for r in reports]
    print(json.dumps(dict(sources=sources, counts={k: len(v) for k, v in changes.items()},
                          changes=changes), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
