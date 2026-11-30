import express from "express";
import isAuth from "../middlewares/isAuth.js";
import {
  analyzeResumeMatch,
  getCompletedInterviews,
  getPerformanceModelInfo,
  getPerformancePredictionById,
  getPerformancePredictions,
  getResumeAnalyses,
  getResumeAnalysisById,
  getSavedResumes,
  predictPerformance,
} from "../controllers/ml.controller.js";

const mlRouter = express.Router();

// Phase 2 — resume <-> job description matching
mlRouter.post("/resume-match", isAuth, analyzeResumeMatch);
mlRouter.get("/resume-analyses", isAuth, getResumeAnalyses);
mlRouter.get("/resume-analyses/:id", isAuth, getResumeAnalysisById);
mlRouter.get("/resumes", isAuth, getSavedResumes);

// Phase 3 — interview performance prediction
mlRouter.post("/predict-performance", isAuth, predictPerformance);
mlRouter.get("/completed-interviews", isAuth, getCompletedInterviews);
mlRouter.get("/performance-predictions", isAuth, getPerformancePredictions);
mlRouter.get("/performance-predictions/:id", isAuth, getPerformancePredictionById);
mlRouter.get("/performance-model", isAuth, getPerformanceModelInfo);

export default mlRouter;
