from GRASP.engine.trainer import Trainer
import torch
from monai.transforms import AsDiscrete
from loguru import logger
import nibabel as nib
import os
from pathlib import Path

class FusionDDPTrainer(Trainer):
    def __init__(self, cfg, model, fold=None):
        super().__init__(cfg, model, fold)
        self.register_buffer('_fusion_state', torch.tensor(False))
                
    def training_step(self, batch, batch_idx):
        model_in, gt = self._process_batch(batch)
        y_predict = self.model(model_in)
        loss = self.training_loss(y_predict, gt)
        self.log("Dice_Loss", loss, sync_dist=True)
        for channel in self.model.feature_fused_channels:  # [512, 1024]
            if hasattr(self.model, f'original_similarity_{channel}'):
                    self.log(f'original_similarity_{channel}_global', 
                            getattr(self.model, f'original_similarity_{channel}'), 
                            sync_dist=True,
                            prog_bar=True)
                
            if hasattr(self.model, f'fusion_similarity_{channel}'):
                self.log(f'fusion_similarity_{channel}_global', 
                        getattr(self.model, f'fusion_similarity_{channel}'), 
                        sync_dist=True,
                        prog_bar=True)
            
            if hasattr(self.model, f'anatomy_similarity_{channel}'):
                self.log(f'anatomy_similarity_{channel}_global', 
                        getattr(self.model, f'anatomy_similarity_{channel}'), 
                        sync_dist=True,
                        prog_bar=True)
        
        return loss
    
    def _load_pretrained_anatomy(self):
        anatomy_ckpt_path = self.cfg.MODEL.PRE_TRAINED_ANATOMY_CKPT
        if not anatomy_ckpt_path:
            raise ValueError("Pretrained anatomy model path not specified in config")
            
        logger.info(f"Loading pretrained anatomy model from {anatomy_ckpt_path}")
        ckpt = torch.load(anatomy_ckpt_path, map_location='cpu')
        
        if 'state_dict' in ckpt:
            if self.cfg.MODEL.NAME == "mirrormednext":
                anatomy_state_dict = {k.replace('model.', ''): v for k, v in ckpt['state_dict'].items()}
            else:
                anatomy_state_dict = {k.replace('model.model.', 'model.'): v for k, v in ckpt['state_dict'].items()}
        else:
            anatomy_state_dict = ckpt
            
        missing_keys, unexpected_keys = self.model.anatomy_model.load_state_dict(
            anatomy_state_dict, strict=False
        )
        
        logger.info("Loaded pretrained anatomy model")
        if missing_keys:
            logger.warning(f"Missing keys: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"Unexpected keys: {unexpected_keys}")
        
        for param in self.model.anatomy_model.parameters():
            param.requires_grad = False
        
        logger.info("Anatomy model parameters frozen")
    
    def on_train_start(self):
        super().on_train_start()
        self._load_pretrained_anatomy()
    
    def on_train_epoch_start(self):
        fuse_begin_epoch = self.cfg.TRAINER.FUSED_AFTER_EPOCHS
        if self.current_epoch >= fuse_begin_epoch:
            logger.info(f"Rank {self.trainer.local_rank} - Epoch {self.current_epoch}: Enabling feature fusion...")
            self.model.enable_fusion.fill_(True)
    
    def on_validation_start(self):
        if not hasattr(self, '_fusion_state'):
            self.register_buffer('_fusion_state', self.model.enable_fusion.clone()) 
        else:
            self._fusion_state.copy_(self.model.enable_fusion)
        self.model.enable_fusion.fill_(False)
        logger.info(f"Rank {self.trainer.local_rank} - Validation: Disabling feature fusion")
        
    def on_validation_end(self):
        if hasattr(self, '_fusion_state'):
            self.model.enable_fusion.copy_(self._fusion_state)
        logger.info(f"Rank {self.trainer.local_rank} - Validation: Restoring feature fusion")
    
    def validation_step(self, batch, batch_idx):
        model_in, gt = self._process_batch(batch)
        if not self.cfg.VALIDATION.SW.INFERENCE_ONLY:
            gt = gt.cpu()
        
        logger.info(f"model in: {model_in.shape}")
        logger.info(f"gt: {gt.shape}")
        

        val_outputs = self.validation_approach(self.cfg, self.model.pathology_model, model_in)
        
        y_predict = AsDiscrete(argmax=True, to_onehot=self.out_channels, dim=1)(val_outputs)
        if self.cfg.MISC.SAVE_PRED_SEG:
            save_dir = Path(self.cfg.TRAINER.PREDICTION.CHECKPOINT_PATH[self.fold]).parent
            batch_size = gt.shape[0]
            for i in range(batch_size):
                
                ct = model_in[i, 0:1,...]
                pred_dir = os.path.join(save_dir, "PRED")
                seg_dir = os.path.join(save_dir, "SEG")
                os.makedirs(pred_dir, exist_ok=True)
                os.makedirs(seg_dir, exist_ok=True)
                rank = self.trainer.global_rank
                base_name = f"rank_{rank:02d}_sample_{i:03d}_batch_{batch_idx:02d}"
                pred_filename = f"PRED_{base_name}.nii.gz"
                seg_filename = f"SEG_{base_name}.nii.gz"
                #Save prediction
                output_pred = os.path.join(pred_dir, pred_filename)
                nib.save(
                    nib.Nifti1Image(
                        y_predict[i].cpu().argmax(0).type(torch.uint8).numpy(), affine=ct.cpu().affine.numpy()
                    ),
                    output_pred
                )
                #Save labels for convenience
                output_gt = os.path.join(seg_dir, seg_filename)
                nib.save(
                    nib.Nifti1Image(
                        gt[i].squeeze().cpu().type(torch.uint8).numpy(), affine=ct.cpu().affine.numpy()
                    ),
                    output_gt
                )
                
                logger.info(f"Saved prediction and segmentation to {output_pred} and {output_gt}")
    
            return
        
        onehot_gt = AsDiscrete(to_onehot=self.out_channels, dim=1)(gt)
        
        del val_outputs, gt, model_in
        torch.cuda.empty_cache()
        
        for metric in self.eval_metrics.values():
            metric(y=onehot_gt, y_pred=y_predict)
        return
    
    def configure_optimizers(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.cfg.TRAINER.LEARNING_RATE)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=self.cfg.TRAINER.LIGHTNING_SETTINGS.MAX_EPOCHS,
        )
        return [optimizer], [scheduler]