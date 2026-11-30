import mongoose from "mongoose";
import ResumeAnalysis from "../models/resumeAnalysis.model.js";
import Interview from "../models/interview.model.js";
import {
  MlServiceError,
  matchResumeWithJobDescription,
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
