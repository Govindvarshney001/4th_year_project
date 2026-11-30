import React, { useEffect, useMemo, useState } from "react";
import axios from "axios";
import { motion } from "motion/react";
import { useNavigate } from "react-router-dom";
import {
  FaArrowLeft,
  FaBrain,
  FaChartBar,
  FaCheckCircle,
  FaExclamationCircle,
  FaHistory,
  FaInfoCircle,
  FaLightbulb,
  FaSpinner,
} from "react-icons/fa";
import { ServerUrl } from "../App";

// Human labels and display ranges for the eight documented model features.
// `max` is the width of the bar, not a model parameter.
const FEATURE_META = {
  average_score: { label: "Average score", max: 10, unit: "/10" },
  correctness_score: {
    label: "Correctness score",
    max: 10,
    unit: "/10",
    caption: "Accuracy, relevance and completeness (technical proxy)",
  },
  communication_score: { label: "Communication score", max: 10, unit: "/10" },
  confidence_score: { label: "Confidence score", max: 10, unit: "/10" },
  consistency_score: {
    label: "Consistency",
    max: 100,
    unit: "%",
    caption: "How evenly the candidate scored across questions",
  },
  difficulty_weighted_score: {
    label: "Difficulty-weighted score",
    max: 10,
    unit: "/10",
    caption: "Score weighted by how hard each question was",
  },
  completion_rate: { label: "Completion rate", max: 100, unit: "%" },
  questions_attempted: {
    label: "Questions attempted",
    max: 10,
    unit: "",
    caption: "Bar is relative to 10 questions",
  },
};

const CATEGORY_STYLES = {
  "Needs Improvement": {
    badge: "bg-red-100 text-red-700 border-red-200",
    bar: "bg-red-500",
    text: "text-red-600",
  },
  Average: {
    badge: "bg-amber-100 text-amber-700 border-amber-200",
    bar: "bg-amber-500",
    text: "text-amber-600",
  },
  Good: {
    badge: "bg-blue-100 text-blue-700 border-blue-200",
    bar: "bg-blue-500",
    text: "text-blue-600",
  },
  Excellent: {
    badge: "bg-emerald-100 text-emerald-700 border-emerald-200",
    bar: "bg-emerald-500",
    text: "text-emerald-600",
  },
};

const getErrorMessage = (error, fallback) =>
  error?.response?.data?.message || fallback;

const featurePercent = (name, value) => {
  if (value === null || value === undefined) return 0;
  const meta = FEATURE_META[name] || { max: 10 };
  return Math.max(0, Math.min(100, (Number(value) / meta.max) * 100));
};

const formatValue = (name, value) => {
  if (value === null || value === undefined) return "N/A";
  const meta = FEATURE_META[name] || { unit: "" };
  if (name === "questions_attempted") return String(value);
  return `${Number(value).toFixed(name === "completion_rate" ? 0 : 2)}${meta.unit}`;
};

function CategoryBadge({ category, size = "lg" }) {
  const style = CATEGORY_STYLES[category] || CATEGORY_STYLES.Average;
  const sizing = size === "lg" ? "text-lg px-4 py-2" : "text-xs px-2.5 py-1";
  return (
    <span className={`${style.badge} ${sizing} border rounded-full font-semibold`}>
      {category}
    </span>
  );
}

function ScoreBar({ label, value, width = "0%", caption, tone = "bg-blue-500" }) {
  return (
    <div>
      <div className="flex justify-between mb-1.5 text-sm">
        <span className="text-gray-600 font-medium">{label}</span>
        <span className="font-semibold text-gray-700">{value}</span>
      </div>
      <div className="bg-gray-200 h-2.5 rounded-full overflow-hidden">
        <div className={`h-full rounded-full ${tone}`} style={{ width }}></div>
      </div>
      {caption && <p className="text-[11px] text-gray-400 mt-1.5">{caption}</p>}
    </div>
  );
}

function PerformancePredictor() {
  const navigate = useNavigate();

  const [interviews, setInterviews] = useState([]);
  const [selectedId, setSelectedId] = useState("");
  const [loadingInterviews, setLoadingInterviews] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const [history, setHistory] = useState([]);
  const [loadingHistory, setLoadingHistory] = useState(true);
  const [modelInfo, setModelInfo] = useState(null);
  const [modelError, setModelError] = useState("");

  const loadInterviews = async () => {
    try {
      setLoadingInterviews(true);
      const response = await axios.get(
        ServerUrl + "/api/ml/completed-interviews",
        { withCredentials: true },
      );
      const list = Array.isArray(response.data) ? response.data : [];
      setInterviews(list);
      setSelectedId((current) => current || list[0]?._id || "");
    } catch (loadError) {
      console.log(loadError);
      setInterviews([]);
    } finally {
      setLoadingInterviews(false);
    }
  };

  const loadHistory = async () => {
    try {
      setLoadingHistory(true);
      const response = await axios.get(
        ServerUrl + "/api/ml/performance-predictions",
        { withCredentials: true },
      );
      setHistory(Array.isArray(response.data) ? response.data : []);
    } catch (historyError) {
      console.log(historyError);
      setHistory([]);
    } finally {
      setLoadingHistory(false);
    }
  };

  const loadModelInfo = async () => {
    try {
      const response = await axios.get(
        ServerUrl + "/api/ml/performance-model",
        { withCredentials: true },
      );
      setModelInfo(response.data?.data || null);
      setModelError("");
    } catch (infoError) {
      console.log(infoError);
      setModelInfo(null);
      setModelError(
        getErrorMessage(infoError, "The model information is unavailable."),
      );
    }
  };

  useEffect(() => {
    loadInterviews();
    loadHistory();
    loadModelInfo();
  }, []);

  const handlePredict = async () => {
    if (!selectedId || predicting) return;

    setPredicting(true);
    setError("");

    try {
      const response = await axios.post(
        ServerUrl + "/api/ml/predict-performance",
        { interviewId: selectedId },
        { withCredentials: true },
      );
      setResult(response.data?.data || null);
      loadHistory();
      loadInterviews();
    } catch (predictError) {
      console.log(predictError);
      setError(
        getErrorMessage(
          predictError,
          "Prediction failed. Make sure the ML service is running and the interview is completed.",
        ),
      );
    } finally {
      setPredicting(false);
    }
  };

  const openPrediction = async (id) => {
    try {
      setError("");
      const response = await axios.get(
        ServerUrl + "/api/ml/performance-predictions/" + id,
        { withCredentials: true },
      );
      const stored = response.data?.data;

      if (!stored) return;

      setResult({
        predictionId: stored.predictionId,
        interview: stored.interview,
        predictedCategory: stored.predictedCategory,
        classProbabilities: stored.classProbabilities,
        rubricIndex: stored.rubricIndex,
        modelVersion: stored.modelVersion,
        features: stored.features,
        featureContributions: stored.featureContributions,
        explanation: stored.explanation,
        improvementSuggestions: stored.improvementSuggestions,
        weakSignals: [],
        warnings: stored.warnings || [],
        createdAt: stored.createdAt,
      });
      setSelectedId(String(stored.interviewId || ""));
      // Instant scroll: smooth scrolling is a no-op in some Chromium builds, which
      // left the refreshed result card off screen after opening a past prediction.
      window.scrollTo(0, 0);
    } catch (detailError) {
      console.log(detailError);
      setError(getErrorMessage(detailError, "Could not load this prediction."));
    }
  };

  const probabilities = useMemo(() => {
    const map = result?.classProbabilities || {};
    return Object.entries(map)
      .map(([label, value]) => ({ label, value: Number(value) }))
      .sort((a, b) => b.value - a.value);
  }, [result]);

  const topContributions = useMemo(() => {
    const items = result?.featureContributions || [];
    return [...items]
      .filter((item) => item.direction !== "neutral")
      .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
      .slice(0, 4);
  }, [result]);

  const globalImportance = useMemo(() => {
    const raw = modelInfo?.global_importance || {};
    return Object.entries(raw)
      .map(([feature, entry]) => ({
        feature,
        label: FEATURE_META[feature]?.label || feature,
        importance: Number(entry?.mean || 0),
      }))
      .sort((a, b) => b.importance - a.importance);
  }, [modelInfo]);

  const maxImportance = globalImportance[0]?.importance || 1;
  const selectedInterview = interviews.find((item) => item._id === selectedId);
  const canPredict = Boolean(selectedId) && !predicting;

  return (
    <div className="min-h-screen bg-linear-to-br from-gray-50 to-indigo-50 py-10 px-4">
      <div className="w-[90vw] lg:w-[78vw] max-w-[95%] mx-auto">
        <div className="mb-8 flex items-start gap-4 flex-wrap">
          <button
            onClick={() => navigate("/")}
            className="mt-1 p-3 rounded-full bg-white shadow hover:shadow-md transition"
          >
            <FaArrowLeft className="text-gray-600" />
          </button>
          <div>
            <h1 className="text-3xl font-bold text-gray-800">
              Interview Performance Prediction
            </h1>
            <p className="text-gray-500 mt-2">
              A supervised model estimates your performance category from your
              completed interviews
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
          {/* PICKER */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="lg:col-span-2 bg-white rounded-3xl shadow-lg p-6 sm:p-8"
          >
            <h2 className="text-xl font-semibold text-gray-800 mb-5">
              Choose an interview
            </h2>

            {loadingInterviews ? (
              <p className="text-sm text-gray-500 flex items-center gap-2">
                <FaSpinner className="animate-spin" /> Loading your interviews...
              </p>
            ) : interviews.length === 0 ? (
              <div className="text-center text-gray-500 py-10">
                <FaHistory size={32} className="mx-auto mb-3 text-gray-300" />
                <p className="text-sm">
                  No completed interview yet. Finish a mock interview first, then
                  come back to see your predicted performance.
                </p>
                <button
                  onClick={() => navigate("/interview")}
                  className="mt-4 bg-black text-white px-5 py-2 rounded-full text-sm"
                >
                  Start an interview
                </button>
              </div>
            ) : (
              <div className="space-y-2 max-h-96 overflow-y-auto pr-1">
                {interviews.map((interview) => (
                  <button
                    key={interview._id}
                    onClick={() => {
                      setSelectedId(interview._id);
                      setError("");
                    }}
                    className={`w-full text-left p-3.5 rounded-xl border transition ${
                      selectedId === interview._id
                        ? "border-indigo-500 bg-indigo-50"
                        : "border-gray-200 hover:border-indigo-300"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div>
                        <p className="text-sm font-semibold text-gray-800">
                          {interview.role || "Interview"}
                        </p>
                        <p className="text-xs text-gray-400 mt-0.5">
                          {[interview.mode, interview.experience]
                            .filter(Boolean)
                            .join(" · ") || "Mock interview"}{" "}
                          · {new Date(interview.createdAt).toLocaleDateString()}
                        </p>
                      </div>
                      <p className="text-sm font-bold text-gray-700">
                        {Number(interview.finalScore || 0).toFixed(1)}
                        <span className="text-[10px] text-gray-400 font-normal">
                          /10
                        </span>
                      </p>
                    </div>

                    {interview.prediction && (
                      <div className="mt-2">
                        <CategoryBadge
                          category={interview.prediction.category}
                          size="sm"
                        />
                      </div>
                    )}
                  </button>
                ))}
              </div>
            )}

            {error && (
              <div className="mt-5 bg-red-50 border border-red-200 text-red-600 rounded-xl p-3 text-sm flex items-start gap-2">
                <FaExclamationCircle className="mt-0.5 shrink-0" />
                <span>{error}</span>
              </div>
            )}

            <motion.button
              whileHover={{ scale: canPredict ? 1.02 : 1 }}
              whileTap={{ scale: canPredict ? 0.97 : 1 }}
              onClick={handlePredict}
              disabled={!canPredict}
              className="mt-6 w-full bg-indigo-600 hover:bg-indigo-700 disabled:bg-gray-400 text-white py-3 rounded-full text-lg font-semibold transition shadow-md flex items-center justify-center gap-2"
            >
              {predicting ? (
                <>
                  <FaSpinner className="animate-spin" /> Predicting...
                </>
              ) : (
                "Predict performance"
              )}
            </motion.button>

            <p className="text-[11px] text-gray-400 mt-3 leading-relaxed">
              The prediction describes your interview practice level. It is not a
              hiring decision, a selection probability or a job-readiness
              guarantee.
            </p>
          </motion.div>

          {/* RESULT */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.1 }}
            className="lg:col-span-3 bg-white rounded-3xl shadow-lg p-6 sm:p-8"
          >
            <h2 className="text-xl font-semibold text-gray-800 mb-5">
              Prediction result
            </h2>

            {!result ? (
              <div className="min-h-64 flex flex-col items-center justify-center text-center text-gray-400">
                <FaBrain size={36} className="mb-4 text-gray-300" />
                <p className="text-sm max-w-sm">
                  Pick a completed interview and run the model to see the
                  predicted category, the probabilities of every category and the
                  factors behind the result.
                </p>
              </div>
            ) : (
              <div className="space-y-7">
                <div className="flex items-start justify-between gap-4 flex-wrap">
                  <div>
                    <p className="text-xs uppercase tracking-wide text-gray-400">
                      Predicted category
                    </p>
                    <div className="mt-2">
                      <CategoryBadge category={result.predictedCategory} />
                    </div>
                    <p className="text-xs text-gray-400 mt-2">
                      {result.interview?.role || selectedInterview?.role || "Interview"}
                      {result.modelVersion ? ` · model v${result.modelVersion}` : ""}
                    </p>
                  </div>

                  <div className="text-right">
                    <p className="text-xs uppercase tracking-wide text-gray-400">
                      Rubric index
                    </p>
                    <p
                      className={`text-3xl font-bold ${
                        (CATEGORY_STYLES[result.predictedCategory] || {}).text ||
                        "text-gray-800"
                      }`}
                    >
                      {result.rubricIndex === null ||
                      result.rubricIndex === undefined
                        ? "N/A"
                        : `${Number(result.rubricIndex).toFixed(1)}`}
                    </p>
                    <p className="text-[11px] text-gray-400">
                      Documented 0–100 rubric behind the labels
                    </p>
                  </div>
                </div>

                {/* probabilities */}
                <div>
                  <div className="flex items-center gap-2 mb-3">
                    <FaChartBar className="text-indigo-500" />
                    <h3 className="font-semibold text-gray-800">
                      Model-estimated class probabilities
                    </h3>
                  </div>
                  <div className="space-y-2.5">
                    {probabilities.map((item) => (
                      <ScoreBar
                        key={item.label}
                        label={item.label}
                        value={`${(item.value * 100).toFixed(1)}%`}
                        width={`${(item.value * 100).toFixed(1)}%`}
                        tone={(CATEGORY_STYLES[item.label] || {}).bar || "bg-gray-400"}
                      />
                    ))}
                  </div>
                  <p className="text-[11px] text-gray-400 mt-2">
                    These are the model's estimated probabilities for each
                    performance category — not your chance of being hired.
                  </p>
                </div>

                {/* features */}
                <div>
                  <h3 className="font-semibold text-gray-800 mb-3">
                    Your interview signals
                  </h3>
                  <div className="grid sm:grid-cols-2 gap-x-6 gap-y-4">
                    {Object.keys(FEATURE_META).map((name) => (
                      <ScoreBar
                        key={name}
                        label={FEATURE_META[name].label}
                        value={formatValue(name, result.features?.[name])}
                        width={`${featurePercent(name, result.features?.[name])}%`}
                        caption={FEATURE_META[name].caption}
                        tone="bg-indigo-500"
                      />
                    ))}
                  </div>
                  {Array.isArray(result.imputedFeatures) &&
                    result.imputedFeatures.length > 0 && (
                      <p className="text-[11px] text-amber-600 mt-3">
                        Missing values were imputed from the training data:{" "}
                        {result.imputedFeatures.join(", ")}
                      </p>
                    )}
                </div>

                {/* explanation */}
                <div>
                  <div className="flex items-center gap-2 mb-3">
                    <FaInfoCircle className="text-indigo-500" />
                    <h3 className="font-semibold text-gray-800">
                      Why this prediction
                    </h3>
                  </div>
                  <ul className="space-y-1.5 text-sm text-gray-600">
                    {(result.explanation || []).map((line, index) => (
                      <li key={index} className="flex gap-2">
                        <span className="text-indigo-400">•</span>
                        <span>{line}</span>
                      </li>
                    ))}
                  </ul>

                  {topContributions.length > 0 && (
                    <div className="mt-4 space-y-2">
                      <p className="text-xs uppercase tracking-wide text-gray-400">
                        Feature effects for this interview
                      </p>
                      {topContributions.map((item) => {
                        const positive = item.direction === "supports";
                        return (
                          <div
                            key={item.feature}
                            className="flex items-center justify-between gap-3 bg-gray-50 rounded-lg px-3 py-2"
                          >
                            <span className="text-sm text-gray-700">
                              {item.label || FEATURE_META[item.feature]?.label || item.feature}
                            </span>
                            <span
                              className={`text-xs font-semibold ${
                                positive ? "text-emerald-600" : "text-red-500"
                              }`}
                            >
                              {positive ? "↑ supports" : "↓ argues against"}{" "}
                              {Math.abs(Number(item.contribution) * 100).toFixed(1)}%
                            </span>
                          </div>
                        );
                      })}
                      <p className="text-[11px] text-gray-400">
                        Each value is the change in the predicted category's
                        probability when that single feature is set to a typical
                        training value. It describes the model, not a cause of
                        interview success.
                      </p>
                    </div>
                  )}
                </div>

                {/* suggestions */}
                {Array.isArray(result.improvementSuggestions) &&
                  result.improvementSuggestions.length > 0 && (
                    <div>
                      <div className="flex items-center gap-2 mb-3">
                        <FaLightbulb className="text-amber-500" />
                        <h3 className="font-semibold text-gray-800">
                          How to improve
                        </h3>
                      </div>
                      <ul className="space-y-1.5 text-sm text-gray-600">
                        {result.improvementSuggestions.map((line, index) => (
                          <li key={index} className="flex gap-2">
                            <FaCheckCircle className="text-amber-400 mt-1 shrink-0 text-xs" />
                            <span>{line}</span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                {Array.isArray(result.warnings) && result.warnings.length > 0 && (
                  <div className="bg-yellow-50 border border-yellow-200 rounded-xl p-3 text-xs text-yellow-700 space-y-1">
                    {result.warnings.map((warning, index) => (
                      <p key={index}>• {warning}</p>
                    ))}
                  </div>
                )}
              </div>
            )}
          </motion.div>
        </div>

        {/* MODEL CARD */}
        <div className="mt-10 bg-white rounded-3xl shadow-lg p-6 sm:p-8">
          <div className="flex items-center gap-2 mb-5">
            <FaBrain className="text-indigo-500" />
            <h2 className="text-xl font-semibold text-gray-800">
              About the model
            </h2>
          </div>

          {modelError ? (
            <div className="bg-red-50 border border-red-200 text-red-600 rounded-xl p-3 text-sm">
              {modelError}
            </div>
          ) : !modelInfo ? (
            <p className="text-sm text-gray-500 flex items-center gap-2">
              <FaSpinner className="animate-spin" /> Loading model information...
            </p>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
              <div>
                <div className="grid grid-cols-2 gap-3">
                  <div className="bg-indigo-50 rounded-xl p-4">
                    <p className="text-lg font-bold text-indigo-700">
                      {modelInfo.model_name}
                    </p>
                    <p className="text-xs text-gray-500 mt-1">
                      Model · v{modelInfo.model_version}
                    </p>
                  </div>
                  <div className="bg-gray-50 rounded-xl p-4">
                    <p className="text-lg font-bold text-gray-800">
                      {modelInfo.metrics?.accuracy !== undefined
                        ? `${(modelInfo.metrics.accuracy * 100).toFixed(1)}%`
                        : "N/A"}
                    </p>
                    <p className="text-xs text-gray-500 mt-1">
                      Holdout accuracy (synthetic demo data)
                    </p>
                  </div>
                  <div className="bg-gray-50 rounded-xl p-4">
                    <p className="text-lg font-bold text-gray-800">
                      {modelInfo.metrics?.macro_f1 !== undefined
                        ? Number(modelInfo.metrics.macro_f1).toFixed(3)
                        : "N/A"}
                    </p>
                    <p className="text-xs text-gray-500 mt-1">
                      Holdout macro F1
                    </p>
                  </div>
                  <div className="bg-gray-50 rounded-xl p-4">
                    <p className="text-lg font-bold text-gray-800">
                      {modelInfo.dataset?.rows_total ?? "—"}
                    </p>
                    <p className="text-xs text-gray-500 mt-1">
                      Training rows ·{" "}
                      {modelInfo.dataset?.is_synthetic
                        ? "synthetic demo data"
                        : "collected data"}
                    </p>
                  </div>
                </div>

                <p className="text-xs text-gray-500 mt-4 leading-relaxed">
                  {modelInfo.rubric?.description}
                </p>

                <div className="mt-4">
                  <p className="text-xs uppercase tracking-wide text-gray-400 mb-2">
                    Global feature importance (permutation)
                  </p>
                  <div className="space-y-2">
                    {globalImportance.map((item) => (
                      <div key={item.feature}>
                        <div className="flex justify-between text-xs text-gray-600 mb-1">
                          <span>{item.label}</span>
                          <span className="font-semibold">
                            {(item.importance * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="bg-gray-200 h-2 rounded-full overflow-hidden">
                          <div
                            className="h-full rounded-full bg-indigo-500"
                            style={{
                              width: `${Math.max(
                                2,
                                (item.importance / maxImportance) * 100,
                              )}%`,
                            }}
                          ></div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              <div>
                <p className="text-xs uppercase tracking-wide text-gray-400 mb-2">
                  Label definitions
                </p>
                <div className="space-y-2">
                  {Object.entries(modelInfo.label_definitions || {}).map(
                    ([label, description]) => (
                      <div key={label} className="border border-gray-100 rounded-xl p-3">
                        <CategoryBadge category={label} size="sm" />
                        <p className="text-xs text-gray-500 mt-2 leading-relaxed">
                          {description}
                        </p>
                      </div>
                    ),
                  )}
                </div>

                <p className="text-xs uppercase tracking-wide text-gray-400 mt-5 mb-2">
                  Limitations
                </p>
                <ul className="space-y-1.5 text-xs text-gray-500">
                  {(modelInfo.limitations || []).map((limitation, index) => (
                    <li key={index} className="flex gap-2">
                      <FaExclamationCircle className="text-amber-400 mt-0.5 shrink-0" />
                      <span>{limitation}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          )}
        </div>

        {/* HISTORY */}
        <div className="mt-10">
          <div className="flex items-center gap-3 mb-5">
            <FaHistory className="text-gray-500" />
            <h2 className="text-xl font-semibold text-gray-800">
              Prediction history
            </h2>
          </div>

          {loadingHistory ? (
            <div className="bg-white p-6 rounded-2xl shadow text-center text-gray-500 flex items-center justify-center gap-2">
              <FaSpinner className="animate-spin" /> Loading history...
            </div>
          ) : history.length === 0 ? (
            <div className="bg-white p-8 rounded-2xl shadow text-center">
              <p className="text-gray-500">
                No predictions yet. Your results will appear here so you can
                compare interviews.
              </p>
            </div>
          ) : (
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {history.map((item) => (
                <button
                  key={item._id}
                  onClick={() => openPrediction(item._id)}
                  className="bg-white p-5 rounded-2xl shadow-md hover:shadow-xl transition-all duration-300 text-left border border-gray-100"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <h3 className="font-semibold text-gray-800 line-clamp-1">
                        {item.interview?.role || "Interview"}
                      </h3>
                      <p className="text-xs text-gray-400 mt-1">
                        {new Date(item.createdAt).toLocaleDateString()}
                      </p>
                    </div>
                    <CategoryBadge category={item.predictedCategory} size="sm" />
                  </div>

                  <div className="flex items-center gap-5 mt-4">
                    <div>
                      <p className="text-lg font-bold text-gray-800">
                        {item.rubricIndex === null ||
                        item.rubricIndex === undefined
                          ? "N/A"
                          : Number(item.rubricIndex).toFixed(1)}
                      </p>
                      <p className="text-[11px] text-gray-400">Rubric index</p>
                    </div>
                    <div>
                      <p className="text-lg font-bold text-gray-700">
                        {Number(item.interview?.finalScore || 0).toFixed(1)}
                      </p>
                      <p className="text-[11px] text-gray-400">Final score</p>
                    </div>
                    <div>
                      <p className="text-lg font-bold text-gray-500">
                        v{item.modelVersion}
                      </p>
                      <p className="text-[11px] text-gray-400">Model</p>
                    </div>
                  </div>

                  <p className="text-xs text-indigo-600 mt-4 font-medium">
                    View details
                  </p>
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default PerformancePredictor;
