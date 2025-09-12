from data.patchLoader import PatchDataModule
from data.loader import AutoPETDataModule
from engine.build_trainer import make_trainer
from omegaconf import DictConfig
import hydra
from loguru import logger

def do_inference(cfg):
    """
    This function runs inference on the validation set for each fold specified in the configuration.
    If you need to compute additional metrics, it is recommended to first perform inference using this function.
    Alternatively, you could add the metric calculation to the trainer class, but that approach is less flexible and more time-consuming.
    """
    for split in cfg.MISC.TRAIN.SPLITS:
        datamodule = PatchDataModule(cfg, split)
        datamodule.setup()
        logger.info("="*50)
        logger.info(f"Begins Fold {split}".center(50))
        logger.info("="*50 + "\n")
        T, engine = make_trainer(cfg, fold=split)
        needs_checkpoint = cfg.TRAINER.FUSED
        T.validate(
            engine, 
            dataloaders=datamodule.val_dataloader(),
            **({"ckpt_path": cfg.TRAINER.PREDICTION.CHECKPOINT_PATH[split]} if needs_checkpoint else {})
        )

@hydra.main(config_path="../_config", config_name="default.yaml", version_base=None)   
def main(cfg: DictConfig):
    print(cfg)
    do_inference(cfg)

if __name__ == '__main__':
    main()