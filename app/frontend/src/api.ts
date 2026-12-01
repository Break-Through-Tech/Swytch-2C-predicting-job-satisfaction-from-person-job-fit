// Client for the FastAPI backend (app/backend). Types mirror app/backend/contracts.py.

export const API_URL: string = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000';

export interface Option {
  value: string | number;
  label: string;
}

export interface SchemaField {
  name: string; // nested request fields use a dot, e.g. "importance.salary"
  label: string;
  short_label: string | null; // e.g. "Salary" for the question "How important is: Salary?"
  type: 'occupation' | 'number' | 'select' | 'boolean';
  group: string;
  required: boolean;
  options: Option[] | null;
  help: string | null;
}

export interface OccupationSummary {
  code: string;
  label: string;
  occ_group: string;
  has_work_values: boolean;
}

export type Ratings = Record<string, number>; // importance rating name -> 1-4, 4 = very important

export interface RecommendRequest {
  importance: Ratings;
  highest_degree: string;
  current_occupation_code: string | null;
}

export interface OccupationValue {
  work_value: string; // O*NET Work Value, e.g. "Independence"
  related_ratings: string[]; // the person's ratings paired with it, e.g. ["independence", "responsibility"]
  level_vs_typical_job: number; // standard deviations above (+) or below (-) the typical job; 0 = typical
}

export type Tier = 'within' | 'above' | 'below';
export type Band = 'strong' | 'moderate' | 'weak';

export interface RecommendedOccupation {
  code: string;
  label: string;
  job_zone: number;
  tier: Tier;
  band: Band;
  score: number; // only meaningful relative to the person's other occupations; show the band instead
  typical_job: Record<string, number | null>; // typical_salary, typical_hours, share_health_insurance, ...
  n_respondents: number;
  values: OccupationValue[];
}

export interface NotScored {
  code: string;
  label: string;
  reason: string;
}

export interface RecommendResponse {
  degree_job_zone: number;
  occupations: RecommendedOccupation[]; // highest score first
  current: RecommendedOccupation | null;
  not_scored: NotScored[];
  notes: string[];
}

/** A failed request. `fields` maps a request field (e.g. "importance.salary") to the backend's 422 message. */
export class ApiError extends Error {
  fields: Record<string, string>;

  constructor(message: string, fields: Record<string, string> = {}) {
    super(message);
    this.name = 'ApiError';
    this.fields = fields;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new ApiError("Couldn't reach the server. Check that the backend is running and try again.");
  }
  if (!response.ok) {
    const fields: Record<string, string> = {};
    try {
      const body = await response.json();
      if (Array.isArray(body.detail)) {
        for (const item of body.detail) fields[item.field] = item.message;
      }
    } catch {
      // not a JSON error body; fall through with no field messages
    }
    throw new ApiError(`The server returned an error (${response.status}).`, fields);
  }
  return response.json() as Promise<T>;
}

export async function getSchema(): Promise<SchemaField[]> {
  const body = await request<{ fields: SchemaField[] }>('/schema');
  return body.fields;
}

export function getOccupations(): Promise<OccupationSummary[]> {
  return request<OccupationSummary[]>('/occupations');
}

export function recommend(body: RecommendRequest): Promise<RecommendResponse> {
  return request<RecommendResponse>('/recommend', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

// ----------------------------------------------------------------------------- last result
// The Results page reads the latest result from here, so a refresh or a trip back to the form keeps it.

export interface StoredResult {
  request: RecommendRequest;
  response: RecommendResponse;
  ratingNames: Record<string, string>; // "salary" -> "Salary", for showing the person's top values
}

const RESULT_KEY = 'swytch.lastRecommendation';

export function saveResult(result: StoredResult): void {
  try {
    sessionStorage.setItem(RESULT_KEY, JSON.stringify(result));
  } catch {
    // storage can be unavailable (private mode, blocked); the Results page still gets the result via navigation
  }
}

export function loadResult(): StoredResult | null {
  try {
    const raw = sessionStorage.getItem(RESULT_KEY);
    return raw ? (JSON.parse(raw) as StoredResult) : null;
  } catch {
    return null;
  }
}
