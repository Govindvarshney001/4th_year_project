import mongoose from "mongoose";

// One stored resume ↔ job-description analysis.
// The full resume text is NOT duplicated: only a short preview is kept, while
// the job description is stored because it is the input being analysed.
const resumeAnalysisSchema = new mongoose.Schema(
  {
    userId: {
      type: mongoose.Schema.Types.ObjectId,
      ref: "User",
      required: true,
      index: true,
    },
    resumeSource: {
      type: String,
      enum: ["upload", "saved"],
      default: "upload",
    },
    resumePreview: {
      type: String,
      default: "",
    },
    jobTitle: {
      type: String,
      trim: true,
      default: "",
    },
    jobDescription: {
      type: String,
      required: true,
    },
    similarityScore: {
      type: Number,
      required: true,
    },
    skillCoverage: {
      type: Number,
      default: null,
    },
    matchingSkills: {
      type: [String],
      default: [],
    },
    missingSkills: {
      type: [String],
      default: [],
    },
    additionalSkills: {
      type: [String],
      default: [],
    },
    requiredSkills: {
      type: [String],
      default: [],
    },
    resumeSkills: {
      type: [String],
      default: [],
    },
    totalRequiredSkills: {
      type: Number,
      default: 0,
    },
    matchedRequiredSkills: {
      type: Number,
      default: 0,
    },
  },
  { timestamps: true },
);

const ResumeAnalysis = mongoose.model("ResumeAnalysis", resumeAnalysisSchema);

export default ResumeAnalysis;
