import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  ApiError,
  getOccupations,
  getSchema,
  loadResult,
  recommend,
  saveResult,
} from '../api';
import type {
  OccupationSummary,
  Option,
  Ratings,
  RecommendRequest,
  SchemaField,
} from '../api';
import './Assessment.css';

const steps = ['Education', 'Work Values', 'Current Job', 'Review'];

const RATING_PREFIX = 'importance.'; // /schema names the nine importance ratings "importance.<name>"

interface FormData {
  degreeOptions: Option[];
  ratingFields: SchemaField[];
  occupations: OccupationSummary[];
}

const ratingKey = (field: SchemaField) => field.name.slice(RATING_PREFIX.length);
const ratingName = (field: SchemaField) => field.short_label ?? field.label;

// low to high, so the buttons read 1 (not important) to 4 (very important)
const ascending = (options: Option[] | null) =>
  [...(options ?? [])].sort((a, b) => Number(a.value) - Number(b.value));

/** The step to send someone back to when the backend rejects one of their answers. */
function stepForField(field: string): number {
  if (field.startsWith(RATING_PREFIX)) return 1;
  if (field === 'current_occupation_code') return 2;
  return 0;
}

export default function Assessment() {
  const navigate = useNavigate();

  // start from the last submitted answers, so "Edit answers" on the Results page keeps them
  const [previous] = useState(() => loadResult()?.request ?? null);

  const [form, setForm] = useState<FormData | null>(null);
  const [loadError, setLoadError] = useState('');
  const [reloadKey, setReloadKey] = useState(0);

  const [currentStep, setCurrentStep] = useState(0);
  const [degree, setDegree] = useState(previous?.highest_degree ?? '');
  const [ratings, setRatings] = useState<Ratings>(previous?.importance ?? {});
  const [currentCode, setCurrentCode] = useState<string | null>(
    previous?.current_occupation_code ?? null
  );
  const [occupationSearch, setOccupationSearch] = useState('');
  const [validationMessage, setValidationMessage] = useState('');
  const [submitting, setSubmitting] = useState(false);

  // the questions and occupations come from the backend, so the form always matches the model
  useEffect(() => {
    let cancelled = false;
    Promise.all([getSchema(), getOccupations()])
      .then(([fields, occupations]) => {
        if (cancelled) return;
        setForm({
          degreeOptions:
            fields.find((field) => field.name === 'highest_degree')?.options ?? [],
          ratingFields: fields.filter((field) => field.name.startsWith(RATING_PREFIX)),
          occupations,
        });
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setLoadError(error instanceof Error ? error.message : 'Something went wrong.');
        }
      });
    return () => {
      cancelled = true;
    };
  }, [reloadKey]);

  const retryLoad = () => {
    setLoadError('');
    setReloadKey((key) => key + 1);
  };

  // DERIVED STATE

  const ratingFields = form?.ratingFields ?? [];
  const ratingOptions = ascending(ratingFields[0]?.options ?? null);
  const ratedCount = ratingFields.filter(
    (field) => ratings[ratingKey(field)] !== undefined
  ).length;
  const allRated = ratingFields.length > 0 && ratedCount === ratingFields.length;

  const currentOccupation =
    form?.occupations.find((occupation) => occupation.code === currentCode) ?? null;
  const searchValue = currentOccupation?.label ?? occupationSearch;
  const searchTerm = searchValue.trim().toLowerCase();
  const filteredOccupations = (form?.occupations ?? []).filter((occupation) =>
    occupation.label.toLowerCase().includes(searchTerm)
  );

  const degreeLabel =
    form?.degreeOptions.find((option) => option.value === degree)?.label ?? degree;

  // VALIDATION

  /** The first unanswered required step and its message, or null when everything is ready. */
  function firstProblem(upToStep: number): [number, string] | null {
    if (upToStep >= 0 && !degree) {
      return [0, 'Please choose your highest degree.'];
    }
    if (upToStep >= 1 && !allRated) {
      return [1, 'Please rate every item before continuing.'];
    }
    if (upToStep >= 2 && searchTerm && !currentOccupation) {
      return [2, 'Pick an occupation from the list, or clear the search to skip this step.'];
    }
    return null;
  }

  // NAVIGATION

  const clearMessages = () => setValidationMessage('');

  const nextStep = () => {
    clearMessages();
    const problem = firstProblem(currentStep);
    if (problem) {
      setValidationMessage(problem[1]);
      return;
    }
    setCurrentStep((step) => Math.min(step + 1, steps.length - 1));
  };

  const previousStep = () => {
    clearMessages();
    setCurrentStep((step) => Math.max(step - 1, 0));
  };

  const editStep = (step: number) => {
    clearMessages();
    setCurrentStep(step);
  };

  // OCCUPATION HANDLERS

  const handleOccupationSearch = (value: string) => {
    setOccupationSearch(value);
    setCurrentCode(null);
    clearMessages();
  };

  const selectOccupation = (occupation: OccupationSummary) => {
    setCurrentCode(occupation.code);
    setOccupationSearch(occupation.label);
    clearMessages();
  };

  const clearOccupation = () => {
    setCurrentCode(null);
    setOccupationSearch('');
    clearMessages();
  };

  // SUBMISSION

  const submitAssessment = async () => {
    if (!form) return;
    clearMessages();
    const problem = firstProblem(steps.length);
    if (problem) {
      setCurrentStep(problem[0]);
      setValidationMessage(problem[1]);
      return;
    }

    const body: RecommendRequest = {
      importance: Object.fromEntries(
        form.ratingFields.map((field) => [ratingKey(field), ratings[ratingKey(field)]])
      ),
      highest_degree: degree,
      current_occupation_code: currentOccupation?.code ?? null,
    };

    setSubmitting(true);
    try {
      const response = await recommend(body);
      const result = {
        request: body,
        response,
        ratingNames: Object.fromEntries(
          form.ratingFields.map((field) => [ratingKey(field), ratingName(field)])
        ),
      };
      saveResult(result);
      navigate('/results', { state: result });
    } catch (error) {
      const [field, message] =
        error instanceof ApiError ? Object.entries(error.fields)[0] ?? [] : [];
      if (field && message) {
        setCurrentStep(stepForField(field));
        setValidationMessage(message);
      } else {
        setValidationMessage(
          error instanceof Error ? error.message : 'Something went wrong. Please try again.'
        );
      }
      setSubmitting(false);
    }
  };

  return (
    <section className="assessment-page">

      {/* ASSESSMENT HEADER */}

      <div className="assessment-header">
        <div className="assessment-header-top">
          <span className="assessment-eyebrow">OCCUPATION MATCHES</span>
        </div>

        <h1>Find Jobs That Fit What You Value</h1>

        <p>
          Answer a few questions about your education and what matters to you
          at work. We'll group occupations by how likely people who value
          what you do are to be very satisfied in them, based on a national
          survey of college graduates.
        </p>
      </div>

      <div className="assessment-card">

        {/* PROGRESS INDICATOR */}

        <div className="assessment-progress">
          {steps.map((step, index) => (
            <div
              className={`progress-step ${
                index === currentStep ? 'current' : ''
              } ${index < currentStep ? 'completed' : ''}`}
              key={step}
              aria-current={index === currentStep ? 'step' : undefined}
            >
              <div className="progress-number">
                {index < currentStep ? '✓' : index + 1}
              </div>

              <span>{step}</span>
            </div>
          ))}
        </div>

        <div className="assessment-body">

          {/* LOADING AND LOAD ERROR */}

          {loadError && (
            <div className="assessment-validation" role="alert">
              <p className="load-error-message">{loadError}</p>
              <button type="button" className="edit-response" onClick={retryLoad}>
                Try again
              </button>
            </div>
          )}

          {!form && !loadError && (
            <p className="occupation-hint" role="status">
              Loading the assessment…
            </p>
          )}

          {/* ========================================
              STEP 1: EDUCATION
              ======================================== */}

          {form && currentStep === 0 && (
            <>
              <div className="assessment-section-heading">
                <span className="section-number">01</span>

                <div>
                  <h2>What's your highest degree?</h2>

                  <p>
                    We use it to separate occupations that are within reach
                    from ones that typically need more education. You'll
                    still see both.
                  </p>
                </div>
              </div>

              <div className="assessment-field">
                <span className="field-label" id="degree-label">
                  Highest degree completed
                  <span className="required-label"> *</span>
                </span>

                <div
                  className="choice-options"
                  role="radiogroup"
                  aria-labelledby="degree-label"
                >
                  {form.degreeOptions.map((option) => (
                    <button
                      key={option.value}
                      type="button"
                      role="radio"
                      aria-checked={degree === option.value}
                      className={degree === option.value ? 'selected' : ''}
                      onClick={() => {
                        setDegree(String(option.value));
                        clearMessages();
                      }}
                    >
                      {option.label}
                    </button>
                  ))}
                </div>

                <p className="occupation-hint">
                  The survey behind this app covers people with a bachelor's
                  degree or higher, so those are the options available.
                </p>
              </div>
            </>
          )}

          {/* ========================================
              STEP 2: WORK VALUES
              ======================================== */}

          {form && currentStep === 1 && (
            <>
              <div className="assessment-section-heading">
                <span className="section-number">02</span>

                <div>
                  <h2>What matters to you in a job?</h2>

                  <p>
                    When thinking about a job, how important is each of the
                    following to you? These are the questions the National
                    Survey of College Graduates asks.
                  </p>
                </div>
              </div>

              {ratingOptions.length > 0 && (
                <div className="work-values-guide">
                  <span>
                    {ratingOptions[0].value} = {ratingOptions[0].label}
                  </span>
                  <span>
                    {ratingOptions[ratingOptions.length - 1].value} ={' '}
                    {ratingOptions[ratingOptions.length - 1].label}
                  </span>
                </div>
              )}

              <div className="work-values-list">
                {ratingFields.map((field) => {
                  const key = ratingKey(field);
                  const name = ratingName(field);
                  return (
                    <div className="work-value-row" key={key}>
                      <div className="work-value-info">
                        <h3>{name}</h3>
                      </div>

                      <div
                        className="work-value-rating"
                        role="radiogroup"
                        aria-label={`How important is ${name}?`}
                      >
                        {ascending(field.options).map((option) => (
                          <button
                            key={option.value}
                            type="button"
                            role="radio"
                            aria-checked={ratings[key] === option.value}
                            className={ratings[key] === option.value ? 'selected' : ''}
                            aria-label={`${name}: ${option.label}`}
                            title={option.label}
                            onClick={() => {
                              setRatings((previousRatings) => ({
                                ...previousRatings,
                                [key]: Number(option.value),
                              }));
                              clearMessages();
                            }}
                          >
                            {option.value}
                          </button>
                        ))}
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="work-values-completion">
                <span>
                  {ratedCount} of {ratingFields.length} rated
                </span>

                <div className="completion-track">
                  <div
                    className="completion-fill"
                    style={{
                      width: `${(ratedCount / Math.max(ratingFields.length, 1)) * 100}%`,
                    }}
                  />
                </div>
              </div>
            </>
          )}

          {/* ========================================
              STEP 3: CURRENT JOB (OPTIONAL)
              ======================================== */}

          {form && currentStep === 2 && (
            <>
              <div className="assessment-section-heading">
                <span className="section-number">03</span>

                <div>
                  <h2>What's your current job?</h2>

                  <p>
                    Optional. We'll show how your current occupation compares
                    with your matches. Skip this step if you'd rather not say
                    or aren't working right now.
                  </p>
                </div>
              </div>

              <div className="assessment-field">
                <label htmlFor="occupation-search">
                  Current occupation
                  <span> (optional)</span>
                </label>

                <div className="occupation-search-wrapper">
                  <svg
                    className="occupation-search-icon"
                    width="20"
                    height="20"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.8"
                    aria-hidden="true"
                  >
                    <circle cx="11" cy="11" r="7" />
                    <path d="m16 16 5 5" />
                  </svg>

                  <input
                    id="occupation-search"
                    type="text"
                    className="occupation-search"
                    placeholder="Search occupations, e.g. engineer, teacher, analyst"
                    value={searchValue}
                    autoComplete="off"
                    onChange={(event) => handleOccupationSearch(event.target.value)}
                  />

                  {searchValue && (
                    <button
                      type="button"
                      className="clear-search"
                      aria-label="Clear occupation search"
                      onClick={clearOccupation}
                    >
                      ×
                    </button>
                  )}
                </div>

                {/* EMPTY SEARCH STATE */}

                {!searchTerm && (
                  <p className="occupation-hint">
                    Start typing to find your occupation, or continue to skip.
                  </p>
                )}

                {/* MATCHING OCCUPATIONS */}

                {searchTerm && !currentOccupation && filteredOccupations.length > 0 && (
                  <div className="occupation-suggestions">
                    <div className="suggestions-heading">Matching occupations</div>

                    <div className="occupation-list">
                      {filteredOccupations.map((occupation) => (
                        <button
                          key={occupation.code}
                          type="button"
                          className="occupation-option"
                          onClick={() => selectOccupation(occupation)}
                        >
                          <span>{occupation.label}</span>

                          <span className="suggestion-arrow" aria-hidden="true">
                            ↗
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {/* OCCUPATION SELECTED */}

                {currentOccupation && (
                  <div className="occupation-match" role="status">
                    <span className="match-icon">✓</span>

                    <div>
                      <strong>Occupation selected</strong>

                      <p>{currentOccupation.label}</p>

                      {!currentOccupation.has_work_values && (
                        <p>
                          O*NET doesn't publish Work Values for this occupation,
                          so we can't score it. Your other matches aren't
                          affected.
                        </p>
                      )}
                    </div>
                  </div>
                )}

                {/* NO MATCH */}

                {searchTerm && !currentOccupation && filteredOccupations.length === 0 && (
                  <div className="occupation-unavailable" role="status">
                    <span className="information-icon">i</span>

                    <div>
                      <h3>No matching occupation</h3>

                      <p>
                        Try a broader word, like "engineer", "teacher" or
                        "analyst", or clear the search to skip this step.
                      </p>
                    </div>
                  </div>
                )}

                <div className="occupation-data-note">
                  <strong>About these occupations</strong>

                  <p>
                    They follow the categories of the National Survey of
                    College Graduates, so they're broader than job titles.
                    Pick the closest one.
                  </p>
                </div>
              </div>
            </>
          )}

          {/* ========================================
              STEP 4: REVIEW
              ======================================== */}

          {form && currentStep === 3 && (
            <>
              <div className="assessment-section-heading">
                <span className="section-number">04</span>

                <div>
                  <h2>Review your answers</h2>

                  <p>Check your answers, then see your matches.</p>
                </div>
              </div>

              <div className="review-grid">

                {/* EDUCATION SUMMARY */}

                <div className="review-card">
                  <div className="review-card-header">
                    <span className="review-label">EDUCATION</span>

                    <button
                      type="button"
                      className="edit-response"
                      onClick={() => editStep(0)}
                    >
                      Edit
                    </button>
                  </div>

                  <h3>{degreeLabel}</h3>
                </div>

                {/* CURRENT JOB SUMMARY */}

                <div className="review-card">
                  <div className="review-card-header">
                    <span className="review-label">CURRENT JOB</span>

                    <button
                      type="button"
                      className="edit-response"
                      onClick={() => editStep(2)}
                    >
                      Edit
                    </button>
                  </div>

                  {currentOccupation ? (
                    <h3>{currentOccupation.label}</h3>
                  ) : (
                    <p className="optional-review-note">Skipped</p>
                  )}
                </div>

                {/* WORK VALUES SUMMARY */}

                <div className="review-card review-values-card">
                  <div className="review-card-header">
                    <span className="review-label">WHAT MATTERS TO YOU</span>

                    <button
                      type="button"
                      className="edit-response"
                      onClick={() => editStep(1)}
                    >
                      Edit
                    </button>
                  </div>

                  <div className="review-values-grid">
                    {ratingFields.map((field) => {
                      const key = ratingKey(field);
                      const rating = ratings[key];
                      const option = field.options?.find((o) => o.value === rating);
                      return (
                        <div className="review-value-item" key={key}>
                          <span>{ratingName(field)}</span>

                          <div className="review-rating">
                            <div className="review-rating-bars" aria-hidden="true">
                              {ratingOptions.map((step) => (
                                <span
                                  key={step.value}
                                  className={Number(step.value) <= rating ? 'filled' : ''}
                                />
                              ))}
                            </div>

                            <strong title={option?.label}>
                              {rating}/{ratingOptions.length}
                            </strong>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            </>
          )}

          {/* VALIDATION MESSAGE */}

          {validationMessage && (
            <div className="assessment-validation" role="alert">
              {validationMessage}
            </div>
          )}
        </div>

        {/* ========================================
            ASSESSMENT NAVIGATION
            ======================================== */}

        <div className="assessment-actions">
          <p>Matches are based on survey patterns, not guarantees.</p>

          <div className="assessment-buttons">
            {currentStep > 0 && (
              <button
                type="button"
                className="assessment-back"
                onClick={previousStep}
                disabled={submitting}
              >
                Back
              </button>
            )}

            {currentStep < steps.length - 1 && (
              <button
                type="button"
                className="assessment-next"
                onClick={nextStep}
                disabled={!form}
              >
                {currentStep === 2 && !currentOccupation && !searchTerm
                  ? 'Skip →'
                  : 'Continue →'}
              </button>
            )}

            {currentStep === steps.length - 1 && (
              <button
                type="button"
                className="assessment-next"
                onClick={submitAssessment}
                disabled={submitting || !form}
              >
                {submitting ? 'Finding your matches…' : 'See My Matches →'}
              </button>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
