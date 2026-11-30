import React, { useEffect, useState } from "react";
import axios from "axios";
import { motion } from "motion/react";
import { useNavigate } from "react-router-dom";
import {
  FaArrowLeft,
  FaBriefcase,
  FaCheckCircle,
  FaExclamationCircle,
  FaFileUpload,
  FaHistory,
  FaPlusCircle,
  FaSpinner,
} from "react-icons/fa";
import { ServerUrl } from "../App";

const MAX_FILE_SIZE_MB = 5;

const scoreColour = (value) => {
  if (value >= 70) return "bg-emerald-500";
  if (value >= 40) return "bg-yellow-500";
  return "bg-red-400";
};

const scoreText = (value) => {
  if (value >= 70) return "text-emerald-600";
  if (value >= 40) return "text-yellow-600";
  return "text-red-500";
};

const getErrorMessage = (error, fallback) =>
  error?.response?.data?.message || fallback;

function ScoreBar({ label, value, suffix = "%", caption }) {
  return (
    <div>
      <div className="flex justify-between mb-2 text-sm">
        <span className="text-gray-600 font-medium">{label}</span>
        <span className={`font-semibold ${value === null ? "text-gray-400" : scoreText(value)}`}>
          {value === null ? "N/A" : `${value}${suffix}`}
        </span>
      </div>
      <div className="bg-gray-200 h-3 rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full transition-all duration-700 ${
            value === null ? "bg-gray-300" : scoreColour(value)
          }`}
          style={{ width: `${value === null ? 0 : Math.min(100, value)}%` }}
        ></div>
      </div>
      {caption && <p className="text-xs text-gray-400 mt-2">{caption}</p>}
    </div>
  );
}

function SkillGroup({ title, skills, tone }) {
  const tones = {
    match: "bg-emerald-100 text-emerald-700",
    missing: "bg-red-100 text-red-600",
    extra: "bg-blue-100 text-blue-700",
  };

  return (
    <div>
      <p className="font-medium text-gray-700 mb-2 text-sm">
        {title} <span className="text-gray-400">({skills.length})</span>
      </p>
      {skills.length === 0 ? (
        <p className="text-sm text-gray-400">None</p>
      ) : (
        <div className="flex flex-wrap gap-2">
          {skills.map((skill) => (
            <span key={skill} className={`${tones[tone]} px-3 py-1 rounded-full text-sm`}>
              {skill}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

function ResumeAnalyzer() {
  const navigate = useNavigate();

  const [jobTitle, setJobTitle] = useState("");
  const [jobDescription, setJobDescription] = useState("");
  const [resumeMode, setResumeMode] = useState("upload");
  const [resumeFile, setResumeFile] = useState(null);
  const [resumeText, setResumeText] = useState("");
  const [resumeLabel, setResumeLabel] = useState("");
  const [resumeSource, setResumeSource] = useState("upload");
  const [savedResumes, setSavedResumes] = useState([]);
  const [loadingResumes, setLoadingResumes] = useState(false);
  const [extracting, setExtracting] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);
  const [loadingHistory, setLoadingHistory] = useState(true);

  const loadHistory = async () => {
    try {
      setLoadingHistory(true);
      const response = await axios.get(ServerUrl + "/api/ml/resume-analyses", {
        withCredentials: true,
      });
      setHistory(Array.isArray(response.data) ? response.data : []);
    } catch (historyError) {
      console.log(historyError);
      setHistory([]);
    } finally {
      setLoadingHistory(false);
    }
  };

  useEffect(() => {
    loadHistory();
  }, []);

  useEffect(() => {
    if (resumeMode !== "saved" || savedResumes.length > 0) return;

    const loadSavedResumes = async () => {
      try {
        setLoadingResumes(true);
        const response = await axios.get(ServerUrl + "/api/ml/resumes", {
          withCredentials: true,
        });
        setSavedResumes(Array.isArray(response.data) ? response.data : []);
      } catch (resumeError) {
        console.log(resumeError);
        setSavedResumes([]);
      } finally {
        setLoadingResumes(false);
      }
    };

    loadSavedResumes();
  }, [resumeMode, savedResumes.length]);

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    setError("");

    if (!file) return;

    if (file.type !== "application/pdf") {
      setError("Only PDF resumes are supported.");
      setResumeFile(null);
      return;
    }

    if (file.size > MAX_FILE_SIZE_MB * 1024 * 1024) {
      setError(`Resume is too large. Maximum size is ${MAX_FILE_SIZE_MB} MB.`);
      setResumeFile(null);
      return;
    }

    setResumeFile(file);
    setResumeText("");
    setResumeLabel(file.name);
    setResumeSource("upload");
  };

  const handleExtract = async () => {
    if (!resumeFile || extracting) return;

    setExtracting(true);
    setError("");

    const formData = new FormData();
    formData.append("resume", resumeFile);

    try {
      // Reuses the existing PDF extraction endpoint.
      const response = await axios.post(ServerUrl + "/api/interview/resume", formData, {
        withCredentials: true,
      });

      const text = (response.data?.resumeText || "").trim();

      if (!text) {
        setError("No readable text found in this PDF. Try a different file.");
        setResumeText("");
        return;
      }

      setResumeText(text);
      setResumeLabel(resumeFile.name);
      setResumeSource("upload");
    } catch (extractError) {
      console.log(extractError);
      setError(getErrorMessage(extractError, "Could not read this PDF. Please try another file."));
    } finally {
      setExtracting(false);
    }
  };

  const handleAnalyze = async () => {
    if (analyzing) return;

    setError("");

    if (!resumeText.trim()) {
      setError(
        resumeMode === "upload"
          ? "Upload a PDF and extract its text first."
          : "Select a saved resume first.",
      );
      return;
    }

    if (!jobDescription.trim()) {
      setError("Please paste the job description.");
      return;
    }

    setAnalyzing(true);

    try {
      const response = await axios.post(
        ServerUrl + "/api/ml/resume-match",
        { resumeText, jobDescription, jobTitle, resumeSource },
        { withCredentials: true },
      );

      setResult(response.data?.data || null);
      loadHistory();
    } catch (analyzeError) {
      console.log(analyzeError);
      setError(
        getErrorMessage(
          analyzeError,
          "Analysis failed. Please check that the ML service is running and try again.",
        ),
      );
    } finally {
      setAnalyzing(false);
    }
  };

  const openAnalysis = async (id) => {
    try {
      setError("");
      const response = await axios.get(ServerUrl + "/api/ml/resume-analyses/" + id, {
        withCredentials: true,
      });
      const analysis = response.data?.data;

      if (!analysis) return;

      setResult(analysis);
      setJobTitle(analysis.jobTitle || "");
      setJobDescription(analysis.jobDescription || "");
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (detailError) {
      console.log(detailError);
      setError(getErrorMessage(detailError, "Could not load this analysis."));
    }
  };

  const canAnalyze = Boolean(resumeText.trim() && jobDescription.trim()) && !analyzing;

  return (
    <div className="min-h-screen bg-linear-to-br from-gray-50 to-emerald-50 py-10 px-4">
      <div className="w-[90vw] lg:w-[75vw] max-w-[95%] mx-auto">
        <div className="mb-8 flex items-start gap-4 flex-wrap">
          <button
            onClick={() => navigate("/")}
            className="mt-1 p-3 rounded-full bg-white shadow hover:shadow-md transition"
          >
            <FaArrowLeft className="text-gray-600" />
          </button>

          <div>
            <h1 className="text-3xl font-bold text-gray-800">Resume Analyzer</h1>
            <p className="text-gray-500 mt-2">
              Compare your resume with a job description using NLP
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* INPUT */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="bg-white rounded-3xl shadow-lg p-6 sm:p-8"
          >
            <h2 className="text-xl font-semibold text-gray-800 mb-6">Your Inputs</h2>

            <div className="space-y-5">
              <div className="relative">
                <FaBriefcase className="absolute top-4 left-4 text-gray-400" />
                <input
                  type="text"
                  placeholder="Job title (optional, e.g. Backend Developer)"
                  value={jobTitle}
                  onChange={(event) => setJobTitle(event.target.value)}
                  className="w-full pl-12 pr-4 py-3 border border-gray-200 rounded-xl focus:ring-2 focus:ring-emerald-500 outline-none transition"
                />
              </div>

              <div className="flex gap-2 bg-gray-100 p-1 rounded-xl">
                {[
                  { key: "upload", label: "Upload PDF" },
                  { key: "saved", label: "Saved resume" },
                ].map((tab) => (
                  <button
                    key={tab.key}
                    onClick={() => {
                      setResumeMode(tab.key);
                      setError("");
                    }}
                    className={`flex-1 py-2 rounded-lg text-sm font-medium transition ${
                      resumeMode === tab.key
                        ? "bg-white text-gray-900 shadow-sm"
                        : "text-gray-500 hover:text-gray-700"
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              {resumeMode === "upload" ? (
                <div className="border-2 border-dashed border-gray-300 rounded-xl p-6 text-center">
                  <FaFileUpload className="text-4xl mx-auto text-emerald-600 mb-3" />

                  <input
                    type="file"
                    accept="application/pdf"
                    id="analyzerResumeUpload"
                    className="hidden"
                    onChange={handleFileChange}
                  />

                  <label
                    htmlFor="analyzerResumeUpload"
                    className="cursor-pointer text-gray-600 font-medium hover:text-emerald-600 transition"
                  >
                    {resumeFile ? resumeFile.name : "Click to choose a PDF resume (max 5 MB)"}
                  </label>

                  {resumeFile && (
                    <button
                      onClick={handleExtract}
                      disabled={extracting}
                      className="mt-4 w-full bg-gray-900 disabled:bg-gray-500 text-white px-5 py-2.5 rounded-lg hover:bg-gray-800 transition flex items-center justify-center gap-2"
                    >
                      {extracting ? (
                        <>
                          <FaSpinner className="animate-spin" /> Extracting text...
                        </>
                      ) : (
                        "Extract resume text"
                      )}
                    </button>
                  )}

                  {resumeText && (
                    <p className="mt-3 text-sm text-emerald-600 flex items-center justify-center gap-2">
                      <FaCheckCircle /> Text extracted ({resumeText.length.toLocaleString()} characters)
                    </p>
                  )}
                </div>
              ) : (
                <div className="border border-gray-200 rounded-xl p-4 max-h-64 overflow-y-auto">
                  {loadingResumes ? (
                    <p className="text-sm text-gray-500 flex items-center gap-2">
                      <FaSpinner className="animate-spin" /> Loading saved resumes...
                    </p>
                  ) : savedResumes.length === 0 ? (
                    <p className="text-sm text-gray-500">
                      No saved resume found. Run an interview with a resume upload first, or use the
                      Upload PDF option.
                    </p>
                  ) : (
                    <div className="space-y-2">
                      {savedResumes.map((saved) => (
                        <button
                          key={saved.id}
                          onClick={() => {
                            setResumeText(saved.resumeText);
                            setResumeLabel(saved.role || "Saved resume");
                            setResumeSource("saved");
                            setError("");
                          }}
                          className={`w-full text-left p-3 rounded-lg border transition ${
                            resumeLabel === (saved.role || "Saved resume") &&
                            resumeText === saved.resumeText
                              ? "border-emerald-500 bg-emerald-50"
                              : "border-gray-200 hover:border-emerald-300"
                          }`}
                        >
                          <p className="text-sm font-medium text-gray-800">{saved.role || "Resume"}</p>
                          <p className="text-xs text-gray-400 mt-1 line-clamp-2">{saved.preview}</p>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}

              <div>
                <textarea
                  rows={8}
                  placeholder="Paste the full job description here..."
                  value={jobDescription}
                  onChange={(event) => setJobDescription(event.target.value)}
                  className="w-full px-4 py-3 border border-gray-200 rounded-xl focus:ring-2 focus:ring-emerald-500 outline-none transition resize-none"
                />
                <p className="text-xs text-gray-400 mt-1">
                  {jobDescription.length.toLocaleString()} / 50,000 characters
                </p>
              </div>

              {error && (
                <div className="bg-red-50 border border-red-200 text-red-600 rounded-xl p-3 text-sm flex items-start gap-2">
                  <FaExclamationCircle className="mt-0.5 shrink-0" />
                  <span>{error}</span>
                </div>
              )}

              <motion.button
                whileHover={{ scale: canAnalyze ? 1.02 : 1 }}
                whileTap={{ scale: canAnalyze ? 0.97 : 1 }}
                onClick={handleAnalyze}
                disabled={!canAnalyze}
                className="w-full bg-emerald-600 hover:bg-emerald-700 disabled:bg-gray-400 text-white py-3 rounded-full text-lg font-semibold transition shadow-md flex items-center justify-center gap-2"
              >
                {analyzing ? (
                  <>
                    <FaSpinner className="animate-spin" /> Analyzing...
                  </>
                ) : (
                  "Analyze Resume"
                )}
              </motion.button>
            </div>
          </motion.div>

          {/* RESULTS */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.1 }}
            className="bg-white rounded-3xl shadow-lg p-6 sm:p-8"
          >
            <h2 className="text-xl font-semibold text-gray-800 mb-6">Analysis Result</h2>

            {!result ? (
              <div className="h-full min-h-64 flex flex-col items-center justify-center text-center text-gray-400">
                <FaHistory size={36} className="mb-4 text-gray-300" />
                <p className="text-sm">
                  Upload your resume and paste a job description to see the match score, skill
                  coverage and skill gaps.
                </p>
              </div>
            ) : (
              <div className="space-y-6">
                {result.jobTitle && (
                  <p className="text-sm text-gray-500">
                    Role: <span className="font-medium text-gray-800">{result.jobTitle}</span>
                  </p>
                )}

                <ScoreBar
                  label="Resume Similarity Score"
                  value={Number(result.similarityScore || 0)}
                  caption="Textual overlap between your resume and the job description — not a hiring probability."
                />

                <ScoreBar
                  label="Skill Coverage"
                  value={result.skillCoverage === null ? null : Number(result.skillCoverage)}
                  caption={
                    result.skillCoverage === null
                      ? "No recognised technical skills were found in the job description."
                      : `${result.matchedRequiredSkills} of ${result.totalRequiredSkills} required skills found in your resume.`
                  }
                />

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                  <div className="bg-emerald-50 rounded-xl p-4">
                    <p className="text-2xl font-bold text-emerald-600">
                      {result.matchingSkills?.length || 0}
                    </p>
                    <p className="text-xs text-gray-500 mt-1">Matching skills</p>
                  </div>
                  <div className="bg-red-50 rounded-xl p-4">
                    <p className="text-2xl font-bold text-red-500">
                      {result.missingSkills?.length || 0}
                    </p>
                    <p className="text-xs text-gray-500 mt-1">Missing skills</p>
                  </div>
                  <div className="bg-blue-50 rounded-xl p-4">
                    <p className="text-2xl font-bold text-blue-600">
                      {result.additionalSkills?.length || 0}
                    </p>
                    <p className="text-xs text-gray-500 mt-1">Additional skills</p>
                  </div>
                </div>

                <div className="space-y-5">
                  <SkillGroup
                    title="Matching Skills"
                    skills={result.matchingSkills || []}
                    tone="match"
                  />
                  <SkillGroup
                    title="Missing Skills"
                    skills={result.missingSkills || []}
                    tone="missing"
                  />
                  <SkillGroup
                    title="Additional Resume Skills"
                    skills={result.additionalSkills || []}
                    tone="extra"
                  />
                </div>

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

        {/* HISTORY */}
        <div className="mt-10">
          <div className="flex items-center gap-3 mb-5">
            <FaHistory className="text-gray-500" />
            <h2 className="text-xl font-semibold text-gray-800">Previous Analyses</h2>
          </div>

          {loadingHistory ? (
            <div className="bg-white p-6 rounded-2xl shadow text-center text-gray-500 flex items-center justify-center gap-2">
              <FaSpinner className="animate-spin" /> Loading history...
            </div>
          ) : history.length === 0 ? (
            <div className="bg-white p-8 rounded-2xl shadow text-center">
              <p className="text-gray-500">No analyses yet. Your first result will appear here.</p>
            </div>
          ) : (
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {history.map((item) => (
                <button
                  key={item._id}
                  onClick={() => openAnalysis(item._id)}
                  className="bg-white p-5 rounded-2xl shadow-md hover:shadow-xl transition-all duration-300 text-left border border-gray-100"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <h3 className="font-semibold text-gray-800 line-clamp-1">
                        {item.jobTitle || "Untitled role"}
                      </h3>
                      <p className="text-xs text-gray-400 mt-1">
                        {new Date(item.createdAt).toLocaleDateString()}
                      </p>
                    </div>
                    <FaPlusCircle className="text-emerald-500 shrink-0" />
                  </div>

                  <p className="text-xs text-gray-500 mt-3 line-clamp-2">
                    {item.jobDescriptionPreview}
                  </p>

                  <div className="flex items-center gap-4 mt-4">
                    <div>
                      <p className={`text-lg font-bold ${scoreText(item.similarityScore || 0)}`}>
                        {Number(item.similarityScore || 0).toFixed(1)}%
                      </p>
                      <p className="text-[11px] text-gray-400">Similarity</p>
                    </div>
                    <div>
                      <p className="text-lg font-bold text-gray-700">
                        {item.skillCoverage === null ? "N/A" : `${item.skillCoverage}%`}
                      </p>
                      <p className="text-[11px] text-gray-400">Coverage</p>
                    </div>
                    <div>
                      <p className="text-lg font-bold text-red-500">{item.missingSkillsCount}</p>
                      <p className="text-[11px] text-gray-400">Missing</p>
                    </div>
                  </div>

                  <p className="text-xs text-emerald-600 mt-4 font-medium">View details</p>
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default ResumeAnalyzer;
