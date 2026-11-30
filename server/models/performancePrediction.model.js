import mongoose from "mongoose";

// One stored performance prediction for one completed interview.
// The feature vector and the model version are kept so a prediction can be
// audited later and so records from different model versions stay distinct.
// No answer text, resume text, name or email is stored here.
const featureSchema = new mongoose.Schema(
  {
    average_score: { type: Number, default: null },
    confidence_score: { type: Number, default: null },
    communication_score: { type: Number, default: null },
    correctness_score: { type: Number, default: null },
    completion_rate: { type: Number, default: null },
    questions_attempted: { type: Number, default: null },
    consistency_score: { type: Number, default: null },
    difficulty_weighted_score: { type: Number, default: null },
  },
  { _id: false },
);

const contributionSchema = new mongoose.Schema(
  {
    feature: String,
    label: String,
    value: Number,
    typical_value: Number,
    contribution: Number,
    direction: String,
  },
  { _id: false },
);

const performancePredictionSchema = new mongoose.Schema(
  {
    userId: {
      type: mongoose.Schema.Types.ObjectId,
      ref: "User",
      required: true,
      index: true,
    },
    interviewId: {
      type: mongoose.Schema.Types.ObjectId,
      ref: "Interview",
      required: true,
    },
    // Small snapshot for the history list; no personal data.
    interviewSnapshot: {
      role: { type: String, default: "" },
      mode: { type: String, default: "" },
      finalScore: { type: Number, default: 0 },
    },
    features: { type: featureSchema, required: true },
    predictedCategory: {
      type: String,
      enum: ["Needs Improvement", "Average", "Good", "Excellent"],
      required: true,
    },
    classProbabilities: { type: mongoose.Schema.Types.Mixed, default: {} },
    rubricIndex: { type: Number, default: null },
    featureContributions: { type: [contributionSchema], default: [] },
    explanation: { type: [String], default: [] },
    improvementSuggestions: { type: [String], default: [] },
    warnings: { type: [String], default: [] },
    modelVersion: { type: String, required: true },
  },
  { timestamps: true },
);

// One current prediction per interview per model version: re-running the
// prediction refreshes the record instead of filling the history with duplicates.
performancePredictionSchema.index(
  { userId: 1, interviewId: 1, modelVersion: 1 },
  { unique: true },
);

const PerformancePrediction = mongoose.model(
  "PerformancePrediction",
  performancePredictionSchema,
);

export default PerformancePrediction;
