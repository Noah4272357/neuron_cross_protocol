import json, csv


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def table(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
