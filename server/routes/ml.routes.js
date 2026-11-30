import express from "express";
import isAuth from "../middlewares/isAuth.js";
import {
  analyzeResumeMatch,
  getResumeAnalyses,
  getResumeAnalysisById,
  getSavedResumes,
} from "../controllers/ml.controller.js";

const mlRouter = express.Router();

mlRouter.post("/resume-match", isAuth, analyzeResumeMatch);
mlRouter.get("/resume-analyses", isAuth, getResumeAnalyses);
mlRouter.get("/resume-analyses/:id", isAuth, getResumeAnalysisById);
mlRouter.get("/resumes", isAuth, getSavedResumes);

export default mlRouter;
