import Link from "next/link";

export default function Methods() {
  return (
    <article className="mx-auto max-w-3xl space-y-7 py-6 leading-relaxed">
      <p className="eyebrow">Evaluation protocol</p>
      <h1 className="heading">Methods and limits</h1>
      <p>
        The external Cohort 2b benchmark compares models on the same 20,426
        canonical sequences. The internal v3 test set is a separate population.
        Its results by length describe a different experiment.
      </p>
      <h2 className="text-xl font-semibold">How to read the scores</h2>
      <p>
        ROC-AUC measures how well a model ranks positive examples above negative
        examples across thresholds. Accuracy and Matthews correlation
        coefficient (MCC) use a 0.50 cutoff. Lower Brier scores and expected
        calibration error (ECE) indicate better probability calibration.
      </p>
      <h2 className="text-xl font-semibold">Independence checks</h2>
      <p>
        The team grouped related sequences using MMseqs2 at 30% identity and 80%
        coverage of the shorter sequence. The audit counts matches between
        splits under those criteria. A count of zero cannot rule out every form
        of similarity.
      </p>
      <h2 className="text-xl font-semibold">
        What the benchmark cannot establish
      </h2>
      <p>
        Throughput depends on hardware and workload. A high classification score
        does not establish antimicrobial potency, human safety, or clinical
        effectiveness. Those claims require independent experimental evidence.
      </p>
      <Link href="/metrics" className="action">
        View benchmark report →
      </Link>
    </article>
  );
}
