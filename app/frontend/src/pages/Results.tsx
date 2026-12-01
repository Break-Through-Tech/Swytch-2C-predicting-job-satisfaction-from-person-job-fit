import { useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { loadResult } from '../api';
import type { Band, RecommendedOccupation, StoredResult } from '../api';
import Carousel from '../components/Carousel';
import './Results.css';

const BANDS: Band[] = ['strong', 'moderate', 'weak'];

const BAND_LABEL: Record<Band, string> = {
  strong: 'Strong match',
  moderate: 'Moderate match',
  weak: 'Weak match',
};

const BAND_DESCRIPTION: Record<Band, string> = {
  strong: 'The top third of occupations for what you value.',
  moderate: 'The middle third.',
  weak: 'The bottom third.',
};

// short versions of O*NET's Work Value definitions
const WORK_VALUE_MEANING: Record<string, string> = {
  Achievement: 'using your abilities and feeling accomplished',
  Independence: 'working on your own and making decisions',
  Recognition: 'advancement and potential for leadership',
  Relationships: 'helping others and friendly coworkers',
  'Working Conditions': 'pay, job security and good conditions',
};

// level_vs_typical_job is in standard deviations; within half of one either way reads as "about typical"
const NOTICEABLE_DIFFERENCE = 0.5;
const FEW_RESPONDENTS = 30;

const money = new Intl.NumberFormat('en-US', {
  style: 'currency',
  currency: 'USD',
  maximumFractionDigits: 0,
});

type Level = 'above' | 'about' | 'below';

function levelOf(levelVsTypicalJob: number): Level {
  if (levelVsTypicalJob >= NOTICEABLE_DIFFERENCE) return 'above';
  if (levelVsTypicalJob <= -NOTICEABLE_DIFFERENCE) return 'below';
  return 'about';
}

const LEVEL_TEXT: Record<Level, string> = {
  above: 'above typical',
  about: 'about typical',
  below: 'below typical',
};

function typicalPay(occupation: RecommendedOccupation): string {
  const { typical_salary: salary, typical_hours: hours } = occupation.typical_job;
  const parts = [];
  if (salary != null) parts.push(`${money.format(Math.round(salary / 1000) * 1000)} typical salary`);
  if (hours != null) parts.push(`${hours} hrs/week`);
  return parts.join(' · ');
}

interface CardProps {
  occupation: RecommendedOccupation;
  topWorkValues: Set<string>;
  showBand?: boolean;
}

function OccupationCard({ occupation, topWorkValues, showBand = false }: CardProps) {
  const offers = occupation.values.filter((value) => topWorkValues.has(value.work_value));
  return (
    <article className="match-card">
      <div className="match-card-header">
        <h3>{occupation.label}</h3>

        {showBand && (
          <span className={`band-chip band-${occupation.band}`}>
            {BAND_LABEL[occupation.band]}
          </span>
        )}
      </div>

      <p className="match-meta">{typicalPay(occupation)}</p>

      {offers.length > 0 && (
        <ul className="match-values" aria-label="Compared with the typical job">
          {offers.map((value) => {
            const level = levelOf(value.level_vs_typical_job);
            return (
              <li key={value.work_value} className={`level-chip level-${level}`}>
                {value.work_value}: {LEVEL_TEXT[level]}
              </li>
            );
          })}
        </ul>
      )}

      {occupation.n_respondents < FEW_RESPONDENTS && (
        <p className="match-note">
          Typical pay is based on only {occupation.n_respondents} survey responses.
        </p>
      )}
    </article>
  );
}

interface GroupProps {
  title: string;
  description: string;
  occupations: RecommendedOccupation[];
  topWorkValues: Set<string>;
}

/** An occupation tier hidden in a collapsed dropdown, with each card labeled by its band. */
function CollapsedTier({ title, description, occupations, topWorkValues }: GroupProps) {
  if (occupations.length === 0) return null;
  return (
    <details className="results-tier">
      <summary>
        {title} <span className="tier-count">({occupations.length})</span>
      </summary>

      <p className="tier-description">{description}</p>

      <Carousel label={title} count={occupations.length}>
        {occupations.map((occupation) => (
          <OccupationCard
            key={occupation.code}
            occupation={occupation}
            topWorkValues={topWorkValues}
            showBand
          />
        ))}
      </Carousel>
    </details>
  );
}

export default function Results() {
  const location = useLocation();
  // the Assessment page passes the result when it navigates here; after a refresh, fall back to session storage
  const [result] = useState<StoredResult | null>(
    () => (location.state as StoredResult | null) ?? loadResult()
  );

  if (!result) {
    return (
      <section className="results-page">
        <div className="results-header">
          <span className="results-eyebrow">YOUR MATCHES</span>
          <h1>No Matches Yet</h1>
          <p>Take the assessment to see occupations that fit what you value.</p>
        </div>

        <Link className="results-button" to="/">
          Take the assessment →
        </Link>
      </section>
    );
  }

  const { request, response, ratingNames } = result;
  const occupations = response.occupations;

  // the person's highest-rated items, and the O*NET Work Value each one is compared with
  const highestRating = Math.max(...Object.values(request.importance));
  const topRatings = Object.keys(request.importance).filter(
    (name) => request.importance[name] === highestRating
  );
  const pairs = (occupations[0] ?? response.current)?.values ?? [];
  const workValueFor = (rating: string) =>
    pairs.find((value) => value.related_ratings.includes(rating))?.work_value ?? null;
  const topWorkValues = new Set(
    topRatings.map(workValueFor).filter((value): value is string => value !== null)
  );

  const within = occupations.filter((occupation) => occupation.tier === 'within');
  const above = occupations.filter((occupation) => occupation.tier === 'above');
  const below = occupations.filter((occupation) => occupation.tier === 'below');

  return (
    <section className="results-page">

      {/* HEADER */}

      <div className="results-header">
        <span className="results-eyebrow">YOUR MATCHES</span>

        <h1>Occupations That Fit What You Value</h1>

        <p>
          Grouped by how likely people who value what you do are to be very
          satisfied in each occupation.{' '}
          <Link to="/" className="results-link">
            Edit your answers
          </Link>
        </p>
      </div>

      {/* HOW TO READ */}

      <div className="results-notice" role="note">
        <strong>How to read these matches</strong>

        <ul>
          {response.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      </div>

      {/* TOP VALUES */}

      <div className="results-card">
        <h2>What you rated most important</h2>

        <p className="results-card-intro">
          Each match shows how it compares with the typical job on the O*NET
          Work Value tied to these.
        </p>

        <ul className="top-values">
          {topRatings.map((rating) => {
            const workValue = workValueFor(rating);
            return (
              <li key={rating}>
                <strong>{ratingNames[rating] ?? rating}</strong>
                <span>
                  {workValue
                    ? `→ ${workValue} (${WORK_VALUE_MEANING[workValue] ?? ''})`
                    : '→ no matching O*NET Work Value, so not compared'}
                </span>
              </li>
            );
          })}
        </ul>
      </div>

      {/* CURRENT JOB */}

      {response.current && (
        <div className="results-current">
          <h2>Your current job</h2>

          <OccupationCard
            occupation={response.current}
            topWorkValues={topWorkValues}
            showBand
          />
        </div>
      )}

      {/* WITHIN REACH, BY BAND */}

      {BANDS.map((band) => {
        const inBand = within.filter((occupation) => occupation.band === band);
        if (inBand.length === 0) return null;
        return (
          <div className="results-band" key={band}>
            <div className="results-band-heading">
              <h2>
                <span className={`band-chip band-${band}`}>{BAND_LABEL[band]}</span>
                <span className="tier-count">{inBand.length} occupations</span>
              </h2>

              <p>{BAND_DESCRIPTION[band]}</p>
            </div>

            <Carousel label={`${BAND_LABEL[band]} occupations`} count={inBand.length}>
              {inBand.map((occupation) => (
                <OccupationCard
                  key={occupation.code}
                  occupation={occupation}
                  topWorkValues={topWorkValues}
                />
              ))}
            </Carousel>
          </div>
        );
      })}

      {/* OTHER TIERS, COLLAPSED */}

      <CollapsedTier
        title="Typically requires more education"
        description="Most jobs in these occupations call for a graduate degree. They're scored the same way, so a strong match here shows what more education could open up."
        occupations={above}
        topWorkValues={topWorkValues}
      />

      <CollapsedTier
        title="Typically doesn't require your degree"
        description="Most jobs in these occupations don't need a bachelor's degree. Few college graduates work in them, so treat these matches with extra caution."
        occupations={below}
        topWorkValues={topWorkValues}
      />

      {/* NOT SCORED */}

      {response.not_scored.length > 0 && (
        <div className="results-not-scored">
          <strong>Not scored</strong>

          <p>
            {response.not_scored.map((occupation) => occupation.label).join('; ')}.{' '}
            O*NET doesn't publish Work Values for these occupations, so their fit
            with your values can't be measured.
          </p>
        </div>
      )}
    </section>
  );
}
