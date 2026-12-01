"""Register course functionality here so it appears in the sidebar."""

from .contrast.contrast_stretching import ContrastStretchingTool
from .convolution import ConvolutionTool
from .canny.canny_edge_visualization import CannyEdgeVisualizationTool
from .grayscale import GrayscaleTool
from .image_info import ImageInfoTool
from .masking import MaskingTool
from .registry import ToolRegistry
from .channel_split import ChannelSplitTool
from .histogram_visualization import HistogramTool
from .channel_swap import ChannelSwapTool
from .canny.canny_edge_detection import CannyEdgeDetectionTool
from .filters.gaussian_blur import GaussianBlurTool
from .filters.median_filter import MedianFilterTool
from .image_sharpening import ImageSharpeningTool
from .filters.sobel_filter import SobelFilterTool
from .contrast.histogram_equalization import HistogramEqualizationTool
from .contrast.clahe import CLAHETool
from .contrast.histogram_matching import HistogramMatchingTool
from .hog.hog_extraction_visualization import HOGExtractionVisualizationTool
from .hog.hog_detection import HOGDetectionTool
from .norm_cross_corr import NormCrossCorrelationTool
from .template_matching import TemplateMatchingTool
from .corner_detection import CornerDetectionTool
from .descriptor_extraction import DescriptorExtractionTool
from .matching import FeatureMatchingTool
from .folder_matching import FolderMatchingTool
from .face_detection import FaceDetectionTool
from .eigenfaces import EigenfacesTool
from .face_recognition import FaceRecognitionTool
from .codebook_construction import CodebookConstructionTool
from .word_histogram import WordHistogramTool
from .bovw_classification import BoVWClassificationTool
from .model_classification import ModelClassificationTool
from .ultralytics_detection import UltralyticsDetectionTool
from .blood_cell_detection import BloodCellDetectionTool
from .food_segmentation import FoodSegmentationTool
from .feature_projection import FeatureProjectionTool
from .clip_zero_shot import CLIPZeroShotTool

def build_tool_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ImageInfoTool(),
            GrayscaleTool(),
            ChannelSplitTool(),
            ChannelSwapTool(),
            MaskingTool(),
            HistogramTool(),
            ContrastStretchingTool(),
            HistogramEqualizationTool(),
            CLAHETool(),
            HistogramMatchingTool(),
            CannyEdgeDetectionTool(),
            CannyEdgeVisualizationTool(),
            GaussianBlurTool(),
            MedianFilterTool(),
            SobelFilterTool(),
            ImageSharpeningTool(),
            ConvolutionTool(),
            HOGExtractionVisualizationTool(),
            HOGDetectionTool(),
            NormCrossCorrelationTool(),
            TemplateMatchingTool(),
            CornerDetectionTool(),
            DescriptorExtractionTool(),
            FeatureMatchingTool(),
            FolderMatchingTool(),
            FaceDetectionTool(),
            EigenfacesTool(),
            FaceRecognitionTool(),
            CodebookConstructionTool(),
            WordHistogramTool(),
            BoVWClassificationTool(),
            ModelClassificationTool(),
            UltralyticsDetectionTool(),
            BloodCellDetectionTool(),
            FoodSegmentationTool(),
            FeatureProjectionTool(),
            CLIPZeroShotTool(),
        ]
    )


__all__ = ["ToolRegistry", "build_tool_registry"]
