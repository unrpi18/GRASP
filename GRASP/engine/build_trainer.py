import lightning as L
import torch
from GRASP.utils.registry import MODEL
from GRASP.engine.checkpointer import Checkpointer
from GRASP.engine.trainer import Trainer
from GRASP.engine.fusedDDPTrainer import FusionDDPTrainer
__ALL__ =['make_trainer']

        
def make_trainer(cfg,fold=None):
    executed_model = MODEL[cfg.TRAINER.MODEL_PARSER](cfg)
    if cfg.MISC.SAVE_PRED_SEG:
        if cfg.TRAINER.FUSED:
                pass
        else:
            executed_model.load_state_dict(
                {k.replace("model.model.","model."):v for k,v in torch.load(cfg.TRAINER.PREDICTION.CHECKPOINT_PATH[fold])["state_dict"].items() if k.startswith("model")}
            )
        
    logger, checkpoint_callback, lr_monitor = Checkpointer()(cfg, fold=fold)
    if cfg.TRAINER.FUSED:
        engine = FusionDDPTrainer(cfg, executed_model, fold=fold)
    else:
        engine = Trainer(cfg, executed_model,fold=fold)
    lightning_trainer_config = {k.lower(): v for k, v in cfg.TRAINER.LIGHTNING_SETTINGS.items()}
    T = L.Trainer(callbacks=[
                checkpoint_callback,
                lr_monitor,
        ],
                logger=logger,
                reload_dataloaders_every_n_epochs=1,
                num_sanity_val_steps=0 if cfg.VALIDATION.SW.INFERENCE_ONLY else 2,
                **lightning_trainer_config
                
        )
    T.devices = torch.cuda.device_count()
    return T, engine
    