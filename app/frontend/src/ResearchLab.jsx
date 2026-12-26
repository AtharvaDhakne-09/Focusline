import React, { useRef, useState } from "react";

const CONDITIONS = [
  "No interruption",
  "Phone call",
  "Email notification",
  "Message notification",
  "Social media notification",
  "Cognitively demanding question",
  "Unrelated computer task",
  "Another person asking a question",
];
const PASSAGES = [
  "Clear thinking requires steady attention and careful work across each line.",
  "The quiet room held only the sound of keys and a clock near the door.",
  "Good notes preserve the reason behind a choice long after the moment ends.",
  "A short pause can help a writer notice a mistake before it moves forward.",
  "Measure the work in small steps so progress stays visible and honest.",
  "When a task breaks, return to the last clear point and rebuild from there.",
];

async function request(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status})`);
  }
  return data;
}

function fmt(value, digits = 2) {
  return value === null || value === undefined || Number.isNaN(Number(value))
    ? "NA"
    : Number(value).toFixed(digits);
}

export default function ResearchLab({ API }) {
  const [participant, setParticipant] = useState(null);
  const [displayName, setDisplayName] = useState("");
  const [consent, setConsent] = useState(false);
  const [condition, setCondition] = useState("No interruption");
  const [phase, setPhase] = useState("baseline");
  const [passageIndex, setPassageIndex] = useState(0);
  const [session, setSession] = useState(null);
  const [typedText, setTypedText] = useState("");
  const [events, setEvents] = useState([]);
  const [analysis, setAnalysis] = useState(null);
  const [baseline, setBaseline] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const startRef = useRef(0);

  const reference = PASSAGES[passageIndex];

  async function createParticipant(event) {
    event.preventDefault();
    setError("");
    if (!consent) {
      setError("Explicit research consent is required.");
      return;
    }
    setBusy(true);
    try {
      const data = await request(`${API}/v2/participants`, {
        method: "POST",
        body: JSON.stringify({
          display_name: displayName || null,
          consent_research: true,
          metadata: { client: "research-lab" },
        }),
      });
      setParticipant(data);
      setBaseline(null);
      setSession(null);
      setAnalysis(null);
    } catch (reason) {
      setError(reason.message);
    } finally {
      setBusy(false);
    }
  }

  async function refreshBaseline() {
    if (!participant) return;
    try {
      const data = await request(`${API}/v2/participants/${participant.participant_id}/baseline`);
      setBaseline(data);
    } catch (reason) {
      setError(reason.message);
    }
  }

  async function startSession() {
    if (!participant) return;
    setError("");
    setBusy(true);
    try {
      const data = await request(`${API}/v2/sessions`, {
        method: "POST",
        body: JSON.stringify({
          participant_id: participant.participant_id,
          condition,
          phase,
          task_type: "copy_typing",
          reference_text: reference,
          source: "web-research-lab",
          synthetic: false,
        }),
      });
      setSession(data);
      setTypedText("");
      setEvents([]);
      setAnalysis(null);
      startRef.current = performance.now();
    } catch (reason) {
      setError(reason.message);
    } finally {
      setBusy(false);
    }
  }

  function recordEvent(eventType, event) {
    if (!session) return;
    if (event.key.length > 1 && !["Backspace", "Enter", "Tab", "Delete", " "].includes(event.key)) {
      return;
    }
    const timestamp = Math.round((performance.now() - startRef.current) * 100) / 100;
    setEvents((current) => [
      ...current,
      {
        key: event.key,
        event_type: eventType,
        timestamp_ms: Math.max(0, timestamp),
        code: event.code || "",
        char: event.key.length === 1 ? event.key : null,
        is_modified: Boolean(event.shiftKey || event.ctrlKey || event.altKey || event.metaKey),
      },
    ]);
  }

  async function submitSession() {
    if (!session) return;
    setError("");
    setBusy(true);
    try {
      if (events.length === 0) throw new Error("No keystroke events were captured.");
      await request(`${API}/v2/sessions/${session.session_id}/events`, {
        method: "POST",
        body: JSON.stringify({ events }),
      });
      const completed = await request(`${API}/v2/sessions/${session.session_id}/complete`, {
        method: "POST",
        body: JSON.stringify({ submitted_text: typedText }),
      });
      setAnalysis(completed.analysis);
      setSession(null);
      await refreshBaseline();
    } catch (reason) {
      setError(reason.message);
    } finally {
      setBusy(false);
    }
  }

  async function deleteParticipantData() {
    if (!participant || !window.confirm("Delete this research participant and all sessions?")) return;
    setBusy(true);
    try {
      await request(`${API}/v2/participants/${participant.participant_id}`, { method: "DELETE" });
      setParticipant(null);
      setSession(null);
      setAnalysis(null);
      setBaseline(null);
    } catch (reason) {
      setError(reason.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel research-panel">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">RESEARCH LAB · KEYSTROKE COLLECTION</p>
          <h3>Typing and interruption study</h3>
        </div>
        <span className="status-pill">Local SQLite · synthetic-only models</span>
      </div>
      <p className="helper">
        Keystrokes are recorded locally for research analysis. Model outputs are validated on
        synthetic data only and are not medical advice. Do not present them as human empirical
        findings.
      </p>
      {error && <div className="error-banner">{error}</div>}

      {!participant ? (
        <form onSubmit={createParticipant} className="research-form">
          <label>
            Display name (optional)
            <input value={displayName} onChange={(e) => setDisplayName(e.target.value)} placeholder="Participant label" />
          </label>
          <label className="consent-line">
            <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
            I consent to local storage of my keystroke timing and typing session data for this research prototype.
          </label>
          <button className="primary-button" disabled={busy} type="submit">Create research participant <span>→</span></button>
        </form>
      ) : (
        <>
          <div className="research-meta">
            <span>Participant <b>{participant.participant_id.slice(0, 8)}</b></span>
            <span>Baseline <b>{baseline?.available ? `${baseline.sessions_used} session(s)` : "not yet available"}</b></span>
            <button className="secondary-button" onClick={refreshBaseline} type="button">Refresh baseline</button>
            <button className="danger-button" onClick={deleteParticipantData} type="button">Delete my research data</button>
          </div>

          <div className="form-grid">
            <label>
              Condition
              <select value={condition} onChange={(e) => setCondition(e.target.value)} disabled={Boolean(session)}>
                {CONDITIONS.map((item) => <option key={item}>{item}</option>)}
              </select>
            </label>
            <label>
              Phase
              <select value={phase} onChange={(e) => setPhase(e.target.value)} disabled={Boolean(session)}>
                <option value="baseline">baseline</option>
                <option value="normal">normal</option>
                <option value="post">post</option>
              </select>
            </label>
            <label>
              Passage
              <select value={passageIndex} onChange={(e) => setPassageIndex(Number(e.target.value))} disabled={Boolean(session)}>
                {PASSAGES.map((item, index) => <option key={item} value={index}>Passage {index + 1}</option>)}
              </select>
            </label>
          </div>

          {!session && !analysis && (
            <button className="primary-button" onClick={startSession} disabled={busy} type="button">Start typing session <span>→</span></button>
          )}

          {session && (
            <div className="typing-area">
              <div className="reference-box">
                <p className="eyebrow">TYPE THIS PASSAGE EXACTLY</p>
                <p>{reference}</p>
              </div>
              <textarea
                aria-label="Typing capture area"
                value={typedText}
                onChange={(e) => setTypedText(e.target.value)}
                onKeyDown={(e) => recordEvent("keydown", e)}
                onKeyUp={(e) => recordEvent("keyup", e)}
                placeholder="Start typing here. Every keydown and keyup is timestamped locally."
                rows={4}
                autoFocus
              />
              <div className="typing-actions">
                <span>{events.length} events captured</span>
                <button className="primary-button" onClick={submitSession} disabled={busy} type="button">Finish and analyse</button>
              </div>
            </div>
          )}

          {analysis && (
            <div className="analysis-result">
              <h4>Session analysis</h4>
              <div className="metric-grid">
                <div><span>Net WPM</span><b>{fmt(analysis.features.net_wpm)}</b></div>
                <div><span>Gross WPM</span><b>{fmt(analysis.features.gross_wpm)}</b></div>
                <div><span>Char accuracy</span><b>{fmt(analysis.features.char_accuracy, 3)}</b></div>
                <div><span>Error rate</span><b>{fmt(analysis.features.error_rate, 4)}</b></div>
                <div><span>Mean IKI (ms)</span><b>{fmt(analysis.features.iki_mean_ms, 1)}</b></div>
                <div><span>Pause p90 (ms)</span><b>{fmt(analysis.features.pause_p90_ms, 1)}</b></div>
                <div><span>Speed change vs baseline</span><b>{fmt(analysis.baseline_deviations.speed_change_percent, 1)}%</b></div>
                <div><span>Error-rate change</span><b>{fmt(analysis.baseline_deviations.error_rate_change, 4)}</b></div>
              </div>

              <h4>Detected errors (reference alignment + correction trace)</h4>
              {analysis.errors.length === 0 ? (
                <p className="helper">No alignment errors detected.</p>
              ) : (
                <div className="table-wrap">
                  <table className="research-table">
                    <thead>
                      <tr><th>Position</th><th>Category</th><th>Operation</th><th>Status</th><th>Typed</th><th>Latency (ms)</th></tr>
                    </thead>
                    <tbody>
                      {analysis.errors.map((item) => (
                        <tr key={item.error_id}>
                          <td>{item.position}</td>
                          <td>{item.category}</td>
                          <td>{item.operation}</td>
                          <td>{item.correction_status}</td>
                          <td>{item.typed_text || "∅"}</td>
                          <td>{fmt(item.correction_latency_ms, 0)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <h4>Real-time keydown classifier</h4>
              {analysis.error_classifier?.available ? (
                <p className="helper">
                  {analysis.error_classifier.summary.characters} characters scored;{" "}
                  {analysis.error_classifier.summary.predicted_errors} predicted error keystrokes vs{" "}
                  {analysis.error_classifier.summary.true_errors_alignment} alignment-labelled errors.
                  This classifier is a synthetic-pipeline prototype.
                </p>
              ) : (
                <p className="helper">{analysis.error_classifier?.reason || "Unavailable."}</p>
              )}

              <h4>Anomaly assessment</h4>
              {analysis.anomaly?.available ? (
                <p className="helper">
                  Isolation Forest score {fmt(analysis.anomaly.isolation_forest?.score, 3)}, flagged:{" "}
                  <b>{String(Boolean(analysis.anomaly.isolation_forest?.is_anomaly))}</b>.{" "}
                  {analysis.anomaly.note}
                </p>
              ) : (
                <p className="helper">{analysis.anomaly?.reason || "Baseline required."}</p>
              )}
            </div>
          )}
        </>
      )}
    </section>
  );
}
