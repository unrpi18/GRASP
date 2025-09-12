from monai.inferers import sliding_window_inference
import GRASP.utils.registry as registry

@registry.VALIDATION_APPROACH.register('sw')
def sw(cfg, model, model_in):
    """
    This method uses sliding window for inference in validation/inference.
    :param cfg: global configuration
    :param model: the trained model
    :param model_in: input image to be processed
    :return:
    """
    val_outputs = sliding_window_inference(
        inputs=model_in,
        roi_size=cfg.VALIDATION.SW.PATCH_SIZE,
        sw_batch_size=cfg.VALIDATION.SW.BATCH_SIZE,
        predictor=model,
        overlap=cfg.VALIDATION.SW.OVERLAP,
        device=None if cfg.VALIDATION.SW.INFERENCE_ONLY else "cpu"
    )

    return val_outputs

