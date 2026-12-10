import { useEffect, useState } from 'react';
import { API_URL } from '../api';
import './Insights.css';

interface MetricEstimate {
  value: number;
  ci_low: number;
  ci_high: number;
}

type ModelMetrics = Record<string, MetricEstimate>;
type InsightsResponse = Record<string, ModelMetrics>;

interface MetricInfo {
  name: string;
  description: string;
  lowerIsBetter?: boolean;
}

const METRICS: MetricInfo[] = [
  {
    name: 'ROC-AUC',
    description:
      'How often the model ranks a very satisfied person above a less satisfied one (0.50 is a coin flip, 1.00 is perfect).',
  },
  {
    name: 'PR-AUC',
    description:
    'How well the model finds very satisfied people without too many false alarms.',
  },
  {
    name: 'Balanced accuracy',
    description:
      'Accuracy that counts both groups equally, so the larger group cannot inflate the score.',
  },
  {
    name: 'Brier score',
    description:
    'The average size of the probability errors, with confident misses costing the most. 0 is perfect.',
     lowerIsBetter: true,
  },
  {
    name: 'Precision (very satisfied)',
    description:
    'Of the people the model predicted would be very satisfied, how often it was right.',
  },
  {
    name: 'Recall (very satisfied)',
    description:
     'Of everyone who actually was very satisfied, how many the model caught.',
  },
  {
    name: 'F1 (very satisfied)',
    description:
      "Balance between precision and recall for the 'very satisfied' group.",
  },
  {
    name: 'Macro-F1',
    description:
      'Average F1 across both satisfied and non-satisfied groups, giving each equal weight.',
  },
];

const MODEL_ORDER = ['A0', 'A1', 'A2'];

const MODEL_LABELS: Record<string, { title: string; badge?: string }> = {
  A0: { title: 'A0 (Baseline)' },
  A1: { title: 'A1' },
  A2: { title: 'A2', badge: 'Recommender' },
};

function formatMetric(metric?: MetricEstimate): { point: string; ci: string } {
  if (!metric) {
    return { point: '—', ci: '' };
  }
  return {
    point: metric.value.toFixed(3),
    ci: `${metric.ci_low.toFixed(3)}–${metric.ci_high.toFixed(3)}`,
  };
}

export default function Insights() {
  const [data, setData] = useState<InsightsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function loadInsights() {
      try {
        setLoading(true);
        setError(null);
        const response = await fetch(`${API_URL}/insights`);
        if (!response.ok) {
          throw new Error(`Request failed (${response.status})`);
        }
        const json: InsightsResponse = await response.json();
        if (!cancelled) {
          setData(json);
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error ? err.message : 'Failed to load model insights.'
          );
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    loadInsights();
    return () => {
      cancelled = true;
    };
  }, []);

  const modelKeys = data
    ? [
        ...MODEL_ORDER.filter((key) => key in data),
        ...Object.keys(data).filter((key) => !MODEL_ORDER.includes(key)),
      ]
    : [];

  return (
    <section className="insights-page">
      <header className="insights-header">
        <span className="insights-eyebrow">MODEL INSIGHTS</span>
        <h1>Evaluation &amp; Model Comparison</h1>
        <p>
          How our specifications perform on held-out evaluation metrics, along with
          methodology notes and practical limitations.
        </p>
      </header>

      <div className="insights-notice" role="note">
  <p className="insights-takeaway">
    <strong>Key takeaway:</strong> Adding personal work-value ratings and
    person–job fit (A2) consistently outperforms baseline background and job features alone
    (A0 and A1) across ranking, accuracy, and calibration
    metrics.
  </p>
  <strong>How to read these metrics</strong>
  <ul>
    <li>
      Values show point estimates with 95% confidence intervals (the likely range
      of the true score) in parentheses below each score.
    </li>
    <li>
      Specifications are nested: each one includes everything in the one
      before it.
      <ul>
        <li>
          <strong>A0 (Baseline):</strong> background and job details:
          education level, demographics, salary, hours and weeks worked,
          benefits, and occupation category.
        </li>
        <li>
          <strong>A1:</strong> A0 plus O*NET job characteristics
          (occupational Work Values and Job Zone).
        </li>
        <li>
          <strong>A2 (Recommender):</strong> A1 plus personal importance
          ratings across 9 work values and person-job fit terms. This is the
          specification powering occupation recommendations.
        </li>
      </ul>
    </li>
    <li>
      Higher is better for most metrics, except{' '}
      <strong>Brier score</strong>, where lower values indicate smaller
      probability errors.
    </li>
  </ul>
</div>

      {loading && (
        <div className="insights-card">
          <p className="insights-status">Loading model metrics…</p>
        </div>
      )}

      {error && (
        <div className="insights-card insights-error" role="alert">
          <h2>Couldn&apos;t load model insights</h2>
          <p>{error}</p>
        </div>
      )}

      {!loading && !error && data && (
        <>
          <div className="insights-card">
            <h2>Metrics by Specification</h2>
            <p className="insights-card-intro">
              Comparison across model specifications with 95% confidence intervals.
            </p>

            <div className="insights-table-wrap">
              <table className="insights-table">
                <thead>
                  <tr>
                    <th scope="col">Metric</th>
                    {modelKeys.map((key) => {
                      const meta = MODEL_LABELS[key] ?? { title: key };
                      return (
                        <th scope="col" key={key}>
                          <div className="insights-col-header">
                            <span>{meta.title}</span>
                            {meta.badge && (
                              <span className="insights-badge">{meta.badge}</span>
                            )}
                          </div>
                        </th>
                      );
                    })}
                  </tr>
                </thead>
                <tbody>
                  {METRICS.map((metric) => (
                    <tr key={metric.name}>
                      <th scope="row" className="insights-metric-cell">
                        <span className="insights-metric-name">
                          {metric.name}
                          {metric.lowerIsBetter && (
                            <span className="insights-direction">
                              {' '}
                              (lower is better)
                            </span>
                          )}
                        </span>
                        <span className="insights-metric-desc">
                          {metric.description}
                        </span>
                      </th>
                      {modelKeys.map((key) => {
                        const formatted = formatMetric(data[key]?.[metric.name]);
                        return (
                          <td
                            key={`${key}-${metric.name}`}
                            className={`insights-score-cell ${
                              key === 'A2' ? 'is-highlight' : ''
                            }`}
                          >
                            <span className="insights-point">
                              {formatted.point}
                            </span>
                            {formatted.ci && (
                              <span className="insights-ci">
                                ({formatted.ci})
                              </span>
                            )}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="insights-card">
            <h2>Methodology &amp; Limitations</h2>
            <p className="insights-card-intro">
              Key context to keep in mind when interpreting model scores and
              match rankings.
            </p>

            <ul className="insights-notes">
  <li>
    <strong>Who the model learned from:</strong>{' '}
    Scores come from a model trained on National Survey of College
    Graduates (NSCG) data, so they reflect US college graduates and may
    not apply to people without a degree.
  </li>
  <li>
    <strong>Relative scores, not personal guarantees:</strong>{' '}
    Scores reflect relative patterns across survey data rather than
    guaranteed satisfaction in a specific role.
  </li>
  <li>
    <strong>Modest predictive power:</strong>{' '}
    The model ranks satisfaction better than chance, but many individual
    outcomes remain hard to predict.
  </li>
  <li>
    <strong>Occupational data coverage:</strong>{' '}
    Occupations without O*NET Work Values cannot be scored for
    person-job fit.
  </li>
  <li>
    <strong>Read factors together:</strong>{' '}
    Many factors overlap, so no single one should be read as the reason
    for a score.
  </li>
  <li>
    <strong>Support, not replacement:</strong>{' '}
    Use results alongside your own career judgment.
  </li>
</ul>
          </div>
        </>
      )}
    </section>
  );
}