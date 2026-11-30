import axios from "axios";

// The Python service is internal infrastructure: only this backend talks to it.
// Configure with ML_SERVICE_URL (defaults to the local development port, since
// Express already occupies 8000).
const ML_SERVICE_URL = (process.env.ML_SERVICE_URL || "http://127.0.0.1:8001").replace(
  /\/+$/,
  "",
);

const ML_SERVICE_TIMEOUT = Number(process.env.ML_SERVICE_TIMEOUT_MS) || 20000;

const mlClient = axios.create({
  baseURL: ML_SERVICE_URL,
  timeout: ML_SERVICE_TIMEOUT,
  headers: { "Content-Type": "application/json" },
});

export class MlServiceError extends Error {
  constructor(message, statusCode = 502) {
    super(message);
    this.name = "MlServiceError";
    this.statusCode = statusCode;
  }
}

export const getMlServiceUrl = () => ML_SERVICE_URL;

/**
 * Ask the Python service to compare a resume against a job description.
 * Returns the analysis payload (`data` of the ML response envelope).
 */
export const matchResumeWithJobDescription = async ({ resumeText, jobDescription }) => {
  try {
    const response = await mlClient.post("/api/ml/resume-match", {
      resumeText,
      jobDescription,
    });

    const payload = response?.data;

    if (!payload?.success || !payload?.data) {
      throw new MlServiceError("The ML service returned an unexpected response.");
    }

    return payload.data;
  } catch (error) {
    if (error instanceof MlServiceError) {
      throw error;
    }

    if (error.code === "ECONNABORTED" || error.code === "ETIMEDOUT") {
      throw new MlServiceError("The ML service timed out. Please try again.", 504);
    }

    if (error.response) {
      const detail = error.response.data?.error?.message;
      console.error("ML service error:", detail || error.response.status);

      if (error.response.status === 422) {
        throw new MlServiceError(detail || "The ML service rejected the request.", 400);
      }

      throw new MlServiceError(detail || "The ML service could not complete the analysis.", 502);
    }

    console.error("ML service unreachable:", error.message);
    throw new MlServiceError("The ML service is unavailable right now.", 503);
  }
};

/**
 * Translate an axios failure into an MlServiceError the controller can return.
 * Phase 3 endpoints use this; the Phase 2 helper keeps its original behaviour.
 */
const mapMlError = (error, fallbackMessage) => {
  if (error instanceof MlServiceError) {
    return error;
  }

  if (error.code === "ECONNABORTED" || error.code === "ETIMEDOUT") {
    return new MlServiceError("The ML service timed out. Please try again.", 504);
  }

  if (error.response) {
    const detail = error.response.data?.error?.message;
    console.error("ML service error:", detail || error.response.status);

    if (error.response.status === 422) {
      return new MlServiceError(detail || "The ML service rejected the request.", 400);
    }

    return new MlServiceError(detail || fallbackMessage, 502);
  }

  console.error("ML service unreachable:", error.message);
  return new MlServiceError("The ML service is unavailable right now.", 503);
};

/**
 * Ask the Python service to predict interview performance.
 * Pass either the trimmed per-question signals (`interview`) or a feature vector
 * (`features`). Returns the prediction payload (`data` of the ML response).
 */
export const predictInterviewPerformance = async ({ interview, features }) => {
  try {
    const response = await mlClient.post("/api/ml/predict-performance", {
      ...(interview ? { interview } : {}),
      ...(features ? { features } : {}),
    });

    const payload = response?.data;

    if (!payload?.success || !payload?.data) {
      throw new MlServiceError("The ML service returned an unexpected response.");
    }

    return payload.data;
  } catch (error) {
    throw mapMlError(error, "The ML service could not produce a prediction.");
  }
};

/** Model card: version, dataset summary, metrics, global importance, limitations. */
export const fetchPerformanceModelInfo = async () => {
  try {
    const response = await mlClient.get("/api/ml/performance-model", { timeout: 5000 });

    if (!response?.data?.success || !response?.data?.data) {
      throw new MlServiceError("The ML service returned an unexpected response.");
    }

    return response.data.data;
  } catch (error) {
    throw mapMlError(error, "The model information is unavailable right now.");
  }
};

/** Lightweight readiness probe, used for diagnostics. */
export const checkMlServiceHealth = async () => {
  try {
    const response = await mlClient.get("/health", { timeout: 5000 });
    return response?.data?.status === "ok";
  } catch (error) {
    console.error("ML service health check failed:", error.message);
    return false;
  }
};
