"""Replay the original balanced RaPP cohort on Colab."""
import argparse, csv, math
from datetime import datetime
from pathlib import Path
from statistics import fmean
import torch
from model import RaPP
from dataset import balanced, repvgg, loader, load, sha
BASE = Path(__file__).resolve().parent
REFERENCE = BASE / "reference" / "rapp.pt"
REFERENCE_HASH = "af47a4eef569d9e36413eb59210c20c7971df9eb77bd4008fd31ef768427d20b"


def print_table(headers, rows, right=(), separate_last=False):
    """Render display-only values; keep full precision in the saved CSV files."""
    rows = [[str(value) for value in row] for row in rows]
    widths = [max([len(str(h))] + [len(row[i]) for row in rows])
              for i, h in enumerate(headers)]
    rule = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    def line(values):
        return "| " + " | ".join(
            str(value).rjust(widths[i]) if i in right else str(value).ljust(widths[i])
            for i, value in enumerate(values)) + " |"
    print(rule, line(headers), rule, sep="\n", flush=True)
    for i, row in enumerate(rows):
        if separate_last and i == len(rows) - 1 and i:
            print(rule, flush=True)
        print(line(row), flush=True)
    print(rule, flush=True)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def metrics(rows):
    return dict(n=len(rows), mape_pct=fmean(r["ape_pct"] for r in rows),
                mae_ms=fmean(abs(r["residual_ms"]) for r in rows))



def balanced_report(out, rows):
    write(out / "predictions_vs_ground_truth.csv", rows)
    table = []
    for label in dict.fromkeys(r["model"] for r in rows):
        group = [r for r in rows if r["model"] == label]
        score = metrics(group)
        table.append(dict(model="RepVGG-B3g4" if label=="repvgg_b3g4" else label, mae_ms=score["mae_ms"], mape_pct=score["mape_pct"]))
    write(out / "balanced_table.csv", table)
    print_table(["Model", "MAE (ms)", "MAPE (%)"],
                [[r["model"], f"{r['mae_ms']:.2f}", f"{r['mape_pct']:.2f}"]
                 for r in table], right=(1, 2))

@torch.no_grad()
def predict(model, batches, items, scale, device):
    model.eval()
    values = torch.cat([model(d.to(device)).double() * scale for d in batches]).cpu().tolist()
    if len(values) != len(items) or not all(math.isfinite(v) for v in values):
        raise RuntimeError("Invalid RaPP predictions")
    rows = []
    for (r, _), v in zip(items, values):
        y = float(r["ground_truth_ms"])
        rows.append(dict(model=r["model"], batch_size=r["batch_size"],
                         source="User A100" if r["model"]=="repvgg_b3g4" else "DIPPM A100", graph_source=r.get("graph_source","archived_dippm_inferred_identity"), predicted_ms=v, ground_truth_ms=r["ground_truth_ms"],
                         residual_ms=v-y, ape_pct=100*abs(v-y)/y))
    return rows


def verify_repvgg(out, rows):
    with (BASE / "reference/repvgg_b3g4_predictions_vs_ground_truth.csv").open(newline="") as f:
        saved = list(csv.DictReader(f))
    current = [r for r in rows if r["model"] == "repvgg_b3g4"]
    def index(records):
        by_batch = {int(r["batch_size"]):r for r in records if r["model"] == "repvgg_b3g4"}
        if len(records)!=4 or set(by_batch)!={8,32,64,128}:
            raise ValueError("Missing or duplicate RepVGG batches")
        return by_batch
    old, fresh = index(saved), index(current)
    report = []
    for b in sorted(old):
        a, r = old[b], fresh[b]
        ref = float(a["predicted_ms"])
        pred = float(r["predicted_ms"])
        delta = abs(pred-ref)
        gt_ok = float(a["ground_truth_ms"]) == float(r["ground_truth_ms"])
        ok = gt_ok and delta <= 0.001 and a["graph_source"] == r["graph_source"]
        report.append(dict(batch_size=b, saved_ms=ref, fresh_ms=pred, abs_difference_ms=delta,
                           ground_truth_match=gt_ok, graph_source=r["graph_source"],
                           status="PASS" if ok else "FAIL"))
    write(out / "repvgg_verification.csv", report)
    if not all(r["status"]=="PASS" for r in report):
        raise RuntimeError("RepVGG replay failed. Inspect repvgg_verification.csv.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=["eval"], default="eval")
    parser.add_argument("--device", choices=["cpu","cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=BASE/"runs"/datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if sha(REFERENCE) != REFERENCE_HASH:
        raise ValueError("Jetson checkpoint checksum mismatch")
    ck = load(REFERENCE)
    model = RaPP()
    model.load_state_dict(ck["weights"], strict=True)
    model.to(args.device)
    items = balanced()
    batches = loader(items, ck["stats"], 4, 42)
    rows = predict(model, batches, items, ck["stats"]["scale"], args.device)
    extra = repvgg()
    rows.extend(predict(model, loader(extra, ck["stats"], 4, 42), extra, ck["stats"]["scale"], args.device))
    args.out.mkdir(parents=True, exist_ok=False)
    balanced_report(args.out, rows)
    print("Five inferred DIPPM models: 254 samples each. RepVGG-B3g4: four user A100 measurements, batches 8/32/64/128. Inputs at 8/32 are derived.")
    verify_repvgg(args.out, rows)


if __name__ == "__main__":
    main()
