from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import DictConfig, OmegaConf
from loguru import logger
import os
class Checkpointer:
    def __init__(self):
        pass
    def __call__(self,cfg:DictConfig, fold:int):
        log_dir = cfg.MISC.LOGGER.LOG_DIR
        log_name = cfg.MISC.LOGGER.LOG_NAME
        os.makedirs(log_dir, exist_ok=True)
        executed_model_name = cfg.TRAINER.MODEL_PARSER
        save_dir = f"{log_dir}/{executed_model_name}/fold_{fold}"
        
        if cfg.MISC.LOGGER.WANDB.ENABLED:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_name = f"{cfg.MISC.LOGGER.WANDB.NAME}_{timestamp}"
            selected_config = {
                "MODEL": OmegaConf.to_container(cfg.MODEL, resolve=True),
                "DATALOADER": {
                    "BATCH_SIZE": cfg.DATALOADER.BATCH_SIZE,
                },
                "TRAINER": {
                    "VALIDATION_METRICS": cfg.TRAINER.METRIC_FACTORY.VALIDATION_METRICS,
                    "LEARNING_RATE": cfg.TRAINER.LEARNING_RATE,
                    "LIGHTNING_SETTINGS": OmegaConf.to_container(cfg.TRAINER.LIGHTNING_SETTINGS, resolve=True)
                },
            }
            logger_tb = WandbLogger(
                project=cfg.MISC.LOGGER.WANDB.PROJECT,
                name=run_name,
                save_dir=save_dir,
                log_model=True,
                config=selected_config
            )
        else:
            logger_tb = TensorBoardLogger(save_dir=save_dir, name=log_name)
        
        split_ckpt = cfg.MISC.CHECKPOINT.CKPT_DIR
        os.makedirs(split_ckpt, exist_ok=True)
        
        dirpath = f"{split_ckpt}/{executed_model_name}/fold_{fold}"
        filename = f'fold={fold}-{{epoch}}-{{step}}-{{Dice:.4f}}'
        
        checkpoint_callback = ModelCheckpoint(
            filename=filename,
            dirpath=dirpath,
            verbose=True,
            monitor=cfg.MISC.CHECKPOINT.MONITOR,
            mode=cfg.MISC.CHECKPOINT.MODE,
            save_top_k=cfg.MISC.CHECKPOINT.TOP_K,
        )
        lr_monitor = LearningRateMonitor(logging_interval='step')
        logger.info(f"the save_dir is {save_dir}")
        logger.info(f"the dirpath for checkpointer is {dirpath}")
        
        return logger_tb, checkpoint_callback, lr_monitor