import sys
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, project_root)

from GRASP.data.patchLoader import PatchDataModule
from GRASP.engine.build_trainer import make_trainer
from omegaconf import DictConfig
import hydra
from loguru import logger

def do_train(cfg):
    for split in cfg.MISC.TRAIN.SPLITS:
        datamodule = PatchDataModule(cfg, split)
        logger.info("="*50)
        logger.info(f"Begins Fold {split}".center(50))
        logger.info("="*50 + "\n")
        T, engine = make_trainer(cfg, fold=split)
        if cfg.TRAINER.WARMSTART:
            # load the warmup checkpoint; not specifying the CKPT PATH in Configuration! USING COMMAND LINE ARGUMENTS
            # e.g., +TRAINER.WARMSTART_CKPT="path/to/checkpoint.ckpt"
            T.fit(engine, datamodule=datamodule, ckpt_path=cfg.TRAINER.WARMSTART_CKPT)
        else:
            T.fit(engine, datamodule=datamodule)
        
@hydra.main(config_path="../_config", config_name="default.yaml", version_base=None)   
def main(cfg: DictConfig):
    do_train(cfg)

if __name__ == '__main__':
    main()