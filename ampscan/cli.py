"""Portable AMPscan v3.1 CLI (`ampscan predict | scan | optimize | serve | version`).

Replaces legacy hardcoded developer paths with an installable, streaming CLI backed by
`AMPscanService` (OpenMP C 497-D + Distilled ONNX Fast + Adaptive Cascade + Meta ESM-2).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from ampscan import __version__
from ampscan.models.service import get_service, parse_fasta_records


def _read_inputs(seq_arg: str | None, infile: Path | None) -> list[tuple[str, str]]:
    if seq_arg:
        return parse_fasta_records(seq_arg)
    if infile:
        return parse_fasta_records(infile.read_text(encoding="utf-8"))
    if not sys.stdin.isatty():
        return parse_fasta_records(sys.stdin.read())
    raise SystemExit("Provide -s/--seq, -i/--input FASTA, or pipe sequences via stdin.")


def cmd_predict(args: argparse.Namespace) -> None:
    recs = _read_inputs(args.seq, args.input)
    svc = get_service()
    items = [{"id": sid, "seq": seq} for sid, seq in recs]
    out_rows = []
    # Process in safe chunks of 2,000 so huge FASTAs never OOM
    for start in range(0, len(items), 2000):
        res = svc.predict_batch(
            items[start : start + 2000],
            mode=args.mode,
            target_prior=args.prior,
            include_multitask=args.multitask,
        )
        out_rows.extend(res["results"])

    if args.format == "json":
        text = json.dumps(out_rows, indent=2)
        if args.output:
            args.output.write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return

    fields = ["id", "valid", "length", "p_amp", "label", "conformal_call", "routed_to_deep"]
    if args.multitask:
        fields.extend(["min_mic_uM", "mic_e_coli_uM", "p_hemolytic", "p_toxic_combined"])
    fields.append("error")

    fh = args.output.open("w", encoding="utf-8", newline="") if args.output else sys.stdout
    try:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r in out_rows:
            row = {k: r.get(k, "") for k in fields}
            if args.multitask and r.get("valid"):
                pm = r.get("potency_mic") or {}
                sf = r.get("safety") or {}
                row["min_mic_uM"] = pm.get("min_mic_uM", "")
                row["mic_e_coli_uM"] = pm.get("mic_e_coli_uM", "")
                row["p_hemolytic"] = sf.get("p_hemolytic", "")
                row["p_toxic_combined"] = sf.get("p_toxic_combined", "")
            w.writerow(row)
    finally:
        if args.output:
            fh.close()


def cmd_scan(args: argparse.Namespace) -> None:
    """Streaming per-protein sliding-window scanner with merged AMP domain peaks."""
    recs = _read_inputs(args.seq, args.input)
    svc = get_service()
    fh = args.output.open("w", encoding="utf-8", newline="") if args.output else sys.stdout
    try:
        if args.peaks_only:
            fields = [
                "protein_id",
                "protein_length",
                "domain_start",
                "domain_end",
                "domain_length",
                "n_windows",
                "max_p_amp",
                "mean_p_amp",
                "peak_window_seq",
            ]
        else:
            fields = ["protein_id", "protein_length", "start", "end", "p_amp", "seq"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        skipped = 0
        for pid, seq in recs:
            res = svc.scan_protein(
                f">{pid}\n{seq}",
                window=args.window,
                step=args.step,
                mode=args.mode,
                peak_threshold=args.threshold,
                target_prior=args.prior,
            )
            if not res["valid"]:
                skipped += 1
                print(f"[scan:skip] {pid}: {res['error']}", file=sys.stderr)
                continue
            if args.peaks_only:
                for pk in res["peaks"]:
                    w.writerow({"protein_id": pid, "protein_length": res["protein_length"], **{k: pk[k] for k in fields[2:]}})
            else:
                for win in res["windows"]:
                    if win["p_amp"] >= args.min_p:
                        w.writerow({"protein_id": pid, "protein_length": res["protein_length"], **win})
            fh.flush()
        if skipped:
            print(f"[scan] Finished with {skipped}/{len(recs)} proteins skipped.", file=sys.stderr)
    finally:
        if args.output:
            fh.close()


def cmd_optimize(args: argparse.Namespace) -> None:
    svc = get_service()
    res = svc.optimize_peptide(args.seq, objective=args.objective, top_k=args.top_k, target_prior=args.prior)
    if args.format == "json":
        print(json.dumps(res, indent=2))
        return
    if not res["valid"]:
        raise SystemExit(f"Invalid input: {res['error']}")
    wt = res["wild_type"]
    print(f"Wild-type ({wt['length']} aa): P(AMP)={wt['p_amp']:.4f} | Screened {res['n_mutants_screened']} mutants (objective={res['objective']})")
    print(f"{'Mut':8s} {'P(AMP)':>8s} {'dP':>8s} {'dQ':>6s} {'dGRAVY':>7s} {'dHemo':>8s} {'dMIC_Ec':>8s}  Sequence")
    for s in res["suggestions"]:
        dh = f"{s['delta_p_hemolytic']:+.4f}" if "delta_p_hemolytic" in s else "   n/a"
        dm = f"{s['delta_log10_mic_e_coli']:+.4f}" if "delta_log10_mic_e_coli" in s else "   n/a"
        print(
            f"{s['mutation']:8s} {s['p_amp']:8.4f} {s['delta_p_amp']:+8.4f} "
            f"{s['delta_charge_ph7']:+6.2f} {s['delta_gravy']:+7.3f} {dh:>8s} {dm:>8s}  {s['seq']}"
        )


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("services.predict_api.main:app", host=args.host, port=args.port, reload=args.reload)


def main() -> None:
    ap = argparse.ArgumentParser(prog="ampscan", description="AMPscan v3.1 AI/ML peptide screening & design CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pred = sub.add_parser("predict", help="Score single or batch peptides.")
    p_pred.add_argument("-s", "--seq", help="Peptide sequence or inline FASTA.")
    p_pred.add_argument("-i", "--input", type=Path, help="Input FASTA file.")
    p_pred.add_argument("-o", "--output", type=Path, help="Output file (defaults to stdout).")
    p_pred.add_argument("--mode", default="fast", choices=["fast", "cascade", "deep"])
    p_pred.add_argument("--prior", type=float, default=None, help="Optional Bayes prior-shift prevalence.")
    p_pred.add_argument("--multitask", action="store_true", help="Include MIC potency & CHAMP safety heads.")
    p_pred.add_argument("--format", default="tsv", choices=["tsv", "json"])
    p_pred.set_defaults(func=cmd_predict)

    p_scan = sub.add_parser("scan", help="Sliding-window protein scanner with peak merging.")
    p_scan.add_argument("-s", "--seq", help="Protein sequence or inline FASTA.")
    p_scan.add_argument("-i", "--input", type=Path, help="Input protein FASTA.")
    p_scan.add_argument("-o", "--output", type=Path, help="Output TSV.")
    p_scan.add_argument("--window", type=int, default=25)
    p_scan.add_argument("--step", type=int, default=1)
    p_scan.add_argument("--mode", default="fast", choices=["fast", "cascade", "deep"])
    p_scan.add_argument("--threshold", type=float, default=0.50, help="Peak-merging P(AMP) threshold.")
    p_scan.add_argument("--min-p", type=float, default=0.0, help="Filter windows below min-p.")
    p_scan.add_argument("--prior", type=float, default=None)
    p_scan.add_argument("--peaks-only", action="store_true", help="Output merged AMP domain peaks only.")
    p_scan.set_defaults(func=cmd_scan)

    p_opt = sub.add_parser("optimize", help="Exhaustive 19*L in-silico mutagenesis & design suggestions.")
    p_opt.add_argument("-s", "--seq", required=True, help="Wild-type canonical peptide.")
    p_opt.add_argument("--objective", default="balanced", choices=["balanced", "maximize_amp", "reduce_toxicity"])
    p_opt.add_argument("--top-k", type=int, default=10)
    p_opt.add_argument("--prior", type=float, default=None)
    p_opt.add_argument("--format", default="table", choices=["table", "json"])
    p_opt.set_defaults(func=cmd_optimize)

    p_srv = sub.add_parser("serve", help="Run AMPscan v3.1 FastAPI server.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--reload", action="store_true")
    p_srv.set_defaults(func=cmd_serve)

    p_ver = sub.add_parser("version", help="Print AMPscan version and health.")
    p_ver.set_defaults(func=lambda _a: print(json.dumps({"package_version": __version__, **get_service().health()}, indent=2)))

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
