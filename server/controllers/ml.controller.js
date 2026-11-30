import mongoose from "mongoose";
import ResumeAnalysis from "../models/resumeAnalysis.model.js";
import PerformancePrediction from "../models/performancePrediction.model.js";
import Interview from "../models/interview.model.js";
import {
  MlServiceError,
  fetchPerformanceModelInfo,
  matchResumeWithJobDescription,
  predictInterviewPerformance as requestPerformancePrediction,
} from "../services/mlService.js";

const MAX_TEXT_LENGTH = 50000;

const preview = (text, length = 160) => (text || "").slice(0, length);

// POST /api/ml/resume-match
export const analyzeResumeMatch = async (req, res) => {
  try {
    const { resumeText, jobDescription, jobTitle, resumeSource } = req.body || {};

    if (typeof resumeText !== "string" || !resumeText.trim()) {
      return res.status(400).json({
        message: "Resume text is required. Upload a PDF with extractable text or select a saved resume.",
      });
    }

    if (typeof jobDescription !== "string" || !jobDescription.trim()) {
      return res.status(400).json({ message: "Job description is required." });
    }

    if (resumeText.length > MAX_TEXT_LENGTH) {
      return res
        .status(400)
        .json({ message: `Resume text is too long (max ${MAX_TEXT_LENGTH} characters).` });
    }

    if (jobDescription.length > MAX_TEXT_LENGTH) {
      return res
        .status(400)
        .json({ message: `Job description is too long (max ${MAX_TEXT_LENGTH} characters).` });
    }

    let analysis;

    try {
      analysis = await matchResumeWithJobDescription({
        resumeText: resumeText.trim(),
        jobDescription: jobDescription.trim(),
      });
    } catch (error) {
      if (error instanceof MlServiceError) {
        return res.status(error.statusCode).json({
          message: error.message,
          mlServiceUnavailable: error.statusCode >= 500,
        });
      }
      throw error;
    }

    const saved = await ResumeAnalysis.create({
      userId: req.userId,
      resumeSource: resumeSource === "saved" ? "saved" : "upload",
      resumePreview: preview(resumeText.trim(), 300),
      jobTitle: (jobTitle || "").trim().slice(0, 120),
      jobDescription: jobDescription.trim(),
      similarityScore: analysis.similarityScore,
      skillCoverage: analysis.skillCoverage,
      matchingSkills: analysis.matchingSkills || [],
      missingSkills: analysis.missingSkills || [],
      additionalSkills: analysis.additionalSkills || [],
      requiredSkills: analysis.requiredSkills || [],
      resumeSkills: analysis.resumeSkills || [],
      totalRequiredSkills: analysis.totalRequiredSkills || 0,
      matchedRequiredSkills: analysis.matchedRequiredSkills || 0,
    });

    return res.status(200).json({
      success: true,
      data: {
        ...analysis,
        analysisId: saved._id,
        jobTitle: saved.jobTitle,
        createdAt: saved.createdAt,
      },
    });
  } catch (error) {
    console.error("analyzeResumeMatch error:", error);
    return res.status(500).json({ message: "Failed to analyze the resume. Please try again." });
  }
};

// GET /api/ml/resume-analyses
export const getResumeAnalyses = async (req, res) => {
  try {
    const analyses = await ResumeAnalysis.find({ userId: req.userId })
      .sort({ createdAt: -1 })
      .limit(20)
      .select(
        "jobTitle jobDescription similarityScore skillCoverage matchingSkills missingSkills additionalSkills totalRequiredSkills matchedRequiredSkills createdAt",
      );

    return res.status(200).json(
      analyses.map((item) => ({
        _id: item._id,
        jobTitle: item.jobTitle || "",
        jobDescriptionPreview: preview(item.jobDescription),
        similarityScore: item.similarityScore,
        skillCoverage: item.skillCoverage,
        matchingSkillsCount: item.matchingSkills.length,
        missingSkillsCount: item.missingSkills.length,
        totalRequiredSkills: item.totalRequiredSkills,
        matchedRequiredSkills: item.matchedRequiredSkills,
        createdAt: item.createdAt,
      })),
    );
  } catch (error) {
    console.error("getResumeAnalyses error:", error);
    return res.status(500).json({ message: "Failed to load resume analyses." });
  }
};

// GET /api/ml/resume-analyses/:id
export const getResumeAnalysisById = async (req, res) => {
  try {
    const { id } = req.params;

    if (!mongoose.isValidObjectId(id)) {
      return res.status(400).json({ message: "Invalid analysis id." });
    }

    // Scoped by userId so users can only read their own analyses.
    const analysis = await ResumeAnalysis.findOne({ _id: id, userId: req.userId });

    if (!analysis) {
      return res.status(404).json({ message: "Resume analysis not found." });
    }

    return res.status(200).json({ success: true, data: analysis });
  } catch (error) {
    console.error("getResumeAnalysisById error:", error);
    return res.status(500).json({ message: "Failed to load the resume analysis." });
  }
};

// GET /api/ml/resumes — resumes already extracted during past interviews
export const getSavedResumes = async (req, res) => {
  try {
    const interviews = await Interview.find({
      userId: req.userId,
      resumeText: { $exists: true, $nin: ["", null] },
    })
      .sort({ createdAt: -1 })
      .limit(20)
      .select("role resumeText createdAt");

    const seen = new Set();
    const resumes = [];

    for (const interview of interviews) {
      const text = (interview.resumeText || "").trim();

      if (!text || text === "None" || seen.has(text)) continue;

      seen.add(text);
      resumes.push({
        id: String(interview._id),
        role: interview.role || "",
        resumeText: text,
        preview: preview(text),
        createdAt: interview.createdAt,
      });

      if (resumes.length >= 5) break;
    }

    return res.status(200).json(resumes);
  } catch (error) {
    console.error("getSavedResumes error:", error);
    return res.status(500).json({ message: "Failed to load saved resumes." });
  }
};

// ---------------------------------------------------------------------------
// Phase 3 — interview performance prediction
// ---------------------------------------------------------------------------

// Only the numeric per-question signals and whether an answer was submitted
// leave this backend. The answer text itself never reaches the Python service.
const buildInterviewSignals = (interview) => ({
  interviewId: String(interview._id),
  questions: (interview.questions || []).map((question) => ({
    score: Number.isFinite(question.score) ? question.score : 0,
    confidence: Number.isFinite(question.confidence) ? question.confidence : 0,
    communication: Number.isFinite(question.communication) ? question.communication : 0,
    correctness: Number.isFinite(question.correctness) ? question.correctness : 0,
    difficulty: question.difficulty || "medium",
    hasAnswer: Boolean(question.answer && String(question.answer).trim()),
  })),
});

const serializeStoredPrediction = (record) => ({
  predictionId: record._id,
  interviewId: record.interviewId,
  interview: record.interviewSnapshot || {},
  predictedCategory: record.predictedCategory,
  classProbabilities: record.classProbabilities || {},
  rubricIndex: record.rubricIndex,
  modelVersion: record.modelVersion,
  features: record.features || {},
  featureContributions: record.featureContributions || [],
  explanation: record.explanation || [],
  improvementSuggestions: record.improvementSuggestions || [],
  warnings: record.warnings || [],
  createdAt: record.createdAt,
  updatedAt: record.updatedAt,
});

// POST /api/ml/predict-performance
// Body: { interviewId } — the interview must be completed and owned by the caller.
export const predictPerformance = async (req, res) => {
  try {
    const { interviewId } = req.body || {};

    if (!mongoose.isValidObjectId(interviewId)) {
      return res.status(400).json({ message: "A valid interview id is required." });
    }

    // Scoped by userId: a user can only score their own interviews.
    const interview = await Interview.findOne({ _id: interviewId, userId: req.userId });

    if (!interview) {
      return res.status(404).json({ message: "Interview not found." });
    }

    if (interview.status !== "completed") {
      return res.status(400).json({
        message: "Finish this interview before requesting a performance prediction.",
      });
    }

    let prediction;

    try {
      prediction = await requestPerformancePrediction({
        interview: buildInterviewSignals(interview),
      });
    } catch (error) {
      if (error instanceof MlServiceError) {
        return res.status(error.statusCode).json({
          message: error.message,
          mlServiceUnavailable: error.statusCode >= 500,
        });
      }
      throw error;
    }

    const saved = await PerformancePrediction.findOneAndUpdate(
      {
        userId: req.userId,
        interviewId: interview._id,
        modelVersion: prediction.model_version,
      },
      {
        $set: {
          interviewSnapshot: {
            role: interview.role || "",
            mode: interview.mode || "",
            finalScore: interview.finalScore || 0,
          },
          features: prediction.features,
          predictedCategory: prediction.predicted_category,
          classProbabilities: prediction.class_probabilities,
          rubricIndex: prediction.rubric_index,
          featureContributions: prediction.feature_contributions,
          explanation: prediction.explanation,
          improvementSuggestions: prediction.improvement_suggestions,
          warnings: prediction.warnings,
        },
        $setOnInsert: {
          userId: req.userId,
          interviewId: interview._id,
          modelVersion: prediction.model_version,
        },
      },
      { new: true, upsert: true, setDefaultsOnInsert: true },
    );

    return res.status(200).json({
      success: true,
      data: {
        predictionId: saved._id,
        interview: {
          _id: interview._id,
          role: interview.role,
          experience: interview.experience,
          mode: interview.mode,
          finalScore: interview.finalScore,
          createdAt: interview.createdAt,
        },
        predictedCategory: prediction.predicted_category,
        classProbabilities: prediction.class_probabilities,
        rubricIndex: prediction.rubric_index,
        modelVersion: prediction.model_version,
        features: prediction.features,
        imputedFeatures: prediction.imputed_features || [],
        featureContributions: prediction.feature_contributions || [],
        explanation: prediction.explanation || [],
        improvementSuggestions: prediction.improvement_suggestions || [],
        weakSignals: prediction.weak_signals || [],
        warnings: prediction.warnings || [],
        createdAt: saved.createdAt,
      },
    });
  } catch (error) {
    console.error("predictPerformance error:", error);
    return res.status(500).json({ message: "Failed to predict interview performance." });
  }
};

// GET /api/ml/performance-predictions
export const getPerformancePredictions = async (req, res) => {
  try {
    const predictions = await PerformancePrediction.find({ userId: req.userId })
      .sort({ createdAt: -1 })
      .limit(20)
      .lean();

    return res.status(200).json(
      predictions.map((record) => ({
        _id: record._id,
        interviewId: record.interviewId,
        interview: record.interviewSnapshot || {},
        predictedCategory: record.predictedCategory,
        rubricIndex: record.rubricIndex,
        modelVersion: record.modelVersion,
        features: record.features || {},
        createdAt: record.createdAt,
      })),
    );
  } catch (error) {
    console.error("getPerformancePredictions error:", error);
    return res.status(500).json({ message: "Failed to load prediction history." });
  }
};

// GET /api/ml/performance-predictions/:id
export const getPerformancePredictionById = async (req, res) => {
  try {
    const { id } = req.params;

    if (!mongoose.isValidObjectId(id)) {
      return res.status(400).json({ message: "Invalid prediction id." });
    }

    // Scoped by userId so users can never read another user's prediction.
    const prediction = await PerformancePrediction.findOne({
      _id: id,
      userId: req.userId,
    }).lean();

    if (!prediction) {
      return res.status(404).json({ message: "Performance prediction not found." });
    }

    return res.status(200).json({
      success: true,
      data: serializeStoredPrediction(prediction),
    });
  } catch (error) {
    console.error("getPerformancePredictionById error:", error);
    return res.status(500).json({ message: "Failed to load the prediction." });
  }
};

// GET /api/ml/performance-model — model card proxied from the FastAPI service
export const getPerformanceModelInfo = async (req, res) => {
  try {
    const info = await fetchPerformanceModelInfo();
    return res.status(200).json({ success: true, data: info });
  } catch (error) {
    if (error instanceof MlServiceError) {
      return res.status(error.statusCode).json({
        message: error.message,
        mlServiceUnavailable: error.statusCode >= 500,
      });
    }

    console.error("getPerformanceModelInfo error:", error);
    return res.status(500).json({ message: "Failed to load the model information." });
  }
};

// GET /api/ml/completed-interviews — interviews the user can request a prediction for
export const getCompletedInterviews = async (req, res) => {
  try {
    const interviews = await Interview.find({
      userId: req.userId,
      status: "completed",
    })
      .sort({ createdAt: -1 })
      .limit(20)
      .select("role experience mode finalScore status createdAt")
      .lean();

    const predictions = await PerformancePrediction.find({ userId: req.userId })
      .select("interviewId predictedCategory rubricIndex")
      .lean();

    const byInterview = new Map(
      predictions.map((record) => [String(record.interviewId), record]),
    );

    return res.status(200).json(
      interviews.map((interview) => {
        const existing = byInterview.get(String(interview._id));

        return {
          _id: interview._id,
          role: interview.role || "",
          experience: interview.experience || "",
          mode: interview.mode || "",
          finalScore: interview.finalScore || 0,
          createdAt: interview.createdAt,
          prediction: existing
            ? {
                category: existing.predictedCategory,
                rubricIndex: existing.rubricIndex,
              }
            : null,
        };
      }),
    );
  } catch (error) {
    console.error("getCompletedInterviews error:", error);
    return res.status(500).json({ message: "Failed to load completed interviews." });
  }
};
