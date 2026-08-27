import logging
from typing import Optional

from shared.schemas import AnalysisReport, AnalysisStatus, ModelPrediction, MultiLabelPrediction
from model_service.inference.orchestrator import get_orchestrator
from model_service.preprocessing.pipeline import get_pipeline
from backend.blp.engine import get_blp_engine
from backend.report_generation.builder import ReportBuilder
from backend.database.repository import StorageRepository

logger = logging.getLogger(__name__)


class AnalysisService:
    def __init__(self, repository: StorageRepository):
        self.repository = repository

    async def analyze_image(self, image_bytes: bytes, user_id: Optional[str] = None) -> AnalysisReport:
        pipeline = get_pipeline()
        preprocess_result, image_tensor = pipeline.process(image_bytes)

        if not preprocess_result.success:
            if preprocess_result.message.startswith("No face"):
                logger.info(f"Face detection failed: {preprocess_result.message}")
                report = ReportBuilder.build_no_face_report(preprocess_result.message)
            else:
                logger.error(f"Preprocessing failed: {preprocess_result.message}")
                report = ReportBuilder.build_error_report(preprocess_result.message)
            await self.repository.save_report(report, user_id=user_id)
            return report

        orchestrator = get_orchestrator()
        try:
            predictions = orchestrator.predict_all(image_tensor)
        except RuntimeError as e:
            logger.error(f"Model inference failed: {e}")
            report = ReportBuilder.build_error_report(str(e))
            await self.repository.save_report(report, user_id=user_id)
            return report

        if not predictions:
            report = ReportBuilder.build_error_report("No models are loaded. Please check model checkpoints.")
            await self.repository.save_report(report, user_id=user_id)
            return report

        blp_engine = get_blp_engine()

        def _prediction_is_confident(pred) -> bool:
            if isinstance(pred, MultiLabelPrediction):
                return len(pred.findings) > 0
            if isinstance(pred, ModelPrediction):
                return pred.confidence >= blp_engine.confidence_threshold
            return False

        any_confident = any(_prediction_is_confident(p) for p in predictions.values())

        if not any_confident:
            report = ReportBuilder.build_low_confidence_report(
                predictions, blp_engine.low_confidence_message
            )
            await self.repository.save_report(report, user_id=user_id)
            return report

        blp_result = blp_engine.process(predictions)

        report = ReportBuilder.build_success_report(predictions, blp_result)

        await self.repository.save_report(report, user_id=user_id)

        return report

    async def get_report(self, report_id: str, user_id: Optional[str] = None):
        return await self.repository.get_report(report_id, user_id=user_id)

    async def list_reports(self, limit: int = 50, user_id: Optional[str] = None):
        return await self.repository.list_reports(limit=limit, user_id=user_id)
