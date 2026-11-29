import { useEffect, useState } from "react";
import { getHeldout, heldoutAudioUrl, predictHeldout } from "../api";
import type { HeldoutList, HeldoutResult } from "../types";

// Clips from RAVDESS actors 21-24. The live voice model never trained on these
// speakers and never used them to pick its epoch, temperature or threshold.
export function HeldoutSamples() {
  const [list, setList] = useState<HeldoutList | null>(null);
  const [results, setResults] = useState<Record<string, HeldoutResult>>({});
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [running, setRunning] = useState<string[]>([]);
  const [loadError, setLoadError] = useState("");

  useEffect(() => {
    getHeldout()
      .then(setList)
      .catch((err: Error) => setLoadError(err.message));
  }, []);

  async function predict(file: string) {
    setRunning((now) => [...now, file]);
    setErrors(({ [file]: _gone, ...rest }) => rest);
    try {
      const result = await predictHeldout(file);
      setResults((now) => ({ ...now, [file]: result }));
    } catch (err) {
      setErrors((now) => ({ ...now, [file]: err instanceof Error ? err.message : String(err) }));
    } finally {
      setRunning((now) => now.filter((name) => name !== file));
    }
  }

  async function predictAll() {
    for (const sample of list?.samples ?? []) {
      if (sample.available) await predict(sample.file);
    }
  }

  const samples = list?.samples ?? [];
  const ready = samples.filter((sample) => sample.available);
  const scored = Object.values(results);
  const right = scored.filter((result) => result.correct).length;
  const report = list?.report;

  return (
    <section className="heldout panel">
      <header className="heldout-head">
        <div>
          <p className="eyebrow">Try dataset samples</p>
          <h2>Unseen clips from RAVDESS</h2>
          <p className="fine">
            These actors (21 to 24) were kept out of training and out of every tuning choice, so the model hears them for
            the first time. Play a clip, run the voice model, and compare its answer with the true label.
            {report
              ? ` On all ${report.test_clips} clips from these actors it got ${report.correct} right; a few of its misses are included here on purpose.`
              : ""}
          </p>
        </div>
        <div className="heldout-actions">
          {scored.length ? (
            <p className="heldout-score">
              {right} of {scored.length} right
            </p>
          ) : null}
          <button type="button" className="detect-btn" disabled={!ready.length || running.length > 0} onClick={() => void predictAll()}>
            Run all
          </button>
        </div>
      </header>

      {loadError ? <p className="status error">{loadError}</p> : null}
      {list && !ready.length ? (
        <p className="status error">
          The clips are not in this studio yet. From backend/, run python -m app.heldout --copy-from followed by your RAVDESS
          folder.
        </p>
      ) : null}

      <ul className="heldout-grid">
        {samples.map((sample) => {
          const result = results[sample.file];
          const busy = running.includes(sample.file);
          return (
            <li key={sample.file} className={`heldout-card ${result ? (result.correct ? "right" : "wrong") : ""}`}>
              <div className="heldout-meta">
                <strong>
                  Actor {sample.actor} · {sample.emotion}
                </strong>
                <span>{sample.intensity} intensity</span>
              </div>
              <p className="fine">“{sample.sentence}”</p>
              {sample.available ? <audio controls preload="none" src={heldoutAudioUrl(sample.file)} /> : <p className="fine">Audio missing</p>}
              <dl className="heldout-labels">
                <div>
                  <dt>True label</dt>
                  <dd className={`tag ${sample.truth}`}>{sample.truth === "calm" ? "not distress" : "distress"}</dd>
                </div>
                <div>
                  <dt>Model says</dt>
                  <dd className={result ? `tag ${result.label}` : "tag none"}>
                    {result ? (result.label === "calm" ? "not distress" : "distress") : "?"}
                  </dd>
                </div>
              </dl>
              {result ? (
                <p className="fine">
                  {result.correct ? "Right" : "Wrong"}, {Math.round(result.confidence * 100)}% confident. P(distress){" "}
                  {result.probability.toFixed(2)}, threshold {result.threshold.toFixed(2)}.
                </p>
              ) : null}
              {errors[sample.file] ? <p className="status error">{errors[sample.file]}</p> : null}
              <button type="button" className="detect-btn" disabled={!sample.available || busy} onClick={() => void predict(sample.file)}>
                {busy ? "Listening..." : result ? "Run again" : "Run the model"}
              </button>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
