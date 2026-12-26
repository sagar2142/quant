/**
 * The register of research questions — MASTER_PLAN §5.1, §5.5.
 *
 * A question is written down with what would answer it before anything is run,
 * and every attempt at it is counted from then on. That record is why a result
 * here can be believed, so it gets a screen of its own, next to the tools that
 * produce the results.
 */

import { formatDay, plural } from "../format";
import { useApi } from "../useApi";
import { Badge, Card, Page, ReadState, type Tone } from "./ui";

interface Question {
  id: string;
  statement: string;
  mechanism: string;
  prediction: string;
  success_criteria: Record<string, unknown>;
  kill_criteria: Record<string, unknown>;
  status: string;
  trials: number;
  registered: string;
  resolved: string | null;
  data_from: string;
  locked_from: string;
  locked_to: string;
  rejected_at_stage: string | null;
  rejection_reason: string | null;
}

interface Register {
  available: boolean;
  reason: string;
  questions: Question[];
}

const STATUSES: Record<string, { word: string; tone: Tone }> = {
  OPEN: { word: "Open", tone: "plain" },
  CONFIRMED: { word: "Confirmed", tone: "good" },
  REJECTED: { word: "Rejected", tone: "bad" },
  ABANDONED: { word: "Dropped", tone: "warn" },
};

/** Criteria are stored as named values. Shown as written, names made readable. */
function criteria(entries: Record<string, unknown>): string {
  const parts = Object.entries(entries).map(
    ([name, value]) =>
      `${name.replace(/_/g, " ")}: ${typeof value === "string" ? value : JSON.stringify(value)}`,
  );
  return parts.length > 0 ? parts.join("; ") : "None written down";
}

function Entry({ question }: { question: Question }) {
  const status = STATUSES[question.status] ?? { word: question.status, tone: "plain" as Tone };
  return (
    <details className="entry">
      <summary>
        <span className="entry-title">{question.statement}</span>
        <Badge tone={status.tone}>{status.word}</Badge>
        <span className="entry-sub">
          Registered {formatDay(question.registered, true)}, {plural(question.trials, "test")} so
          far
          {question.resolved ? `, closed ${formatDay(question.resolved, true)}` : ""}
        </span>
      </summary>
      <div className="entry-body">
        <dl className="terms">
          {question.rejection_reason && (
            <>
              <dt>Why it was rejected</dt>
              <dd>
                {question.rejection_reason}
                {question.rejected_at_stage ? ` (stage: ${question.rejected_at_stage})` : ""}
              </dd>
            </>
          )}
          <dt>Why it might work</dt>
          <dd>{question.mechanism}</dd>
          <dt>Prediction</dt>
          <dd>{question.prediction}</dd>
          <dt>Confirmed if</dt>
          <dd>{criteria(question.success_criteria)}</dd>
          <dt>Rejected if</dt>
          <dd>{criteria(question.kill_criteria)}</dd>
          <dt>Data used</dt>
          <dd>From {formatDay(question.data_from, true)}</dd>
          <dt>Locked year</dt>
          <dd>
            {formatDay(question.locked_from, true)} to {formatDay(question.locked_to, true)}, read
            once, in the final test
          </dd>
        </dl>
      </div>
    </details>
  );
}

export function Questions() {
  const register = useApi<Register>("/research/questions");
  const found = register.data;

  return (
    <Page>
      <div className="headline">
        <h2>Research questions</h2>
        <p>
          Each one is written down with what would settle it before any test is run. Every test is
          counted, and the count raises the bar a result has to clear.
        </p>
      </div>

      <ReadState read={register} what="the register" />

      {found && !found.available && (
        <Card title="The register cannot be read">
          <div className="card-body">
            <p className="prose">{found.reason}</p>
            <div className="actions">
              <button type="button" className="ghost" onClick={register.reload}>
                Try again
              </button>
            </div>
          </div>
        </Card>
      )}

      {found?.available && (
        <Card
          title={plural(found.questions.length, "question")}
          aside={`${found.questions.filter((q) => q.status === "OPEN").length} open`}
        >
          {found.questions.length === 0 ? (
            <p className="empty">
              Nothing is registered yet. Register a question with{" "}
              <code>python -m apps.cli.preregister --register</code>.
            </p>
          ) : (
            <div style={{ marginTop: "var(--space-3)" }}>
              {found.questions.map((question) => (
                <Entry key={question.id} question={question} />
              ))}
            </div>
          )}
        </Card>
      )}
    </Page>
  );
}
