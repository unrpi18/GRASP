import gc
import lightning as L
import torch
from monai.transforms import AsDiscrete
from GRASP.metrics.metricFactory import MetricsFactory
from loguru import logger
import nibabel as nib
import os
from pathlib import Path
class Trainer(L.LightningModule):
    """
    Customer lighting trainer only needs to define training step & validation step and optimizers and feed it into the L.Trainer()

    :param cfg:
    :param model: model comes from the registry MODEL
    :param validation_approach: approach comes from the registry VALIDATION_APPROACH
    :param optimizer: AdamW
    :param scheduler: CosineAnnealingLR
    """

    def __init__(self,
                 cfg,
                 model,
                 fold=None
                 ):
        super().__init__()
        self.cfg = cfg
        self.model = model
        self.fold = fold
        self.out_channels = model.out_channels
        self.training_loss, self.eval_metrics, self.validation_approach =  MetricsFactory()(
            loss_name=self.cfg.TRAINER.METRIC_FACTORY.TRAINING_LOSS,
            metric_names=self.cfg.TRAINER.METRIC_FACTORY.VALIDATION_METRICS,
            validation_approach_name=self.cfg.TRAINER.METRIC_FACTORY.VALIDATION_APPROACH
        )

        
    def _process_batch(self, batch):
        """
        Extracts the model inputs and ground truth labels from the batch.
        """
        model_in = batch[self.cfg.TRANSFORM.CONCAT_NAME]
        gt = batch[self.cfg.TRANSFORM.LABEL_KEYS]
        return model_in, gt

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.cfg.TRAINER.LEARNING_RATE)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=self.cfg.TRAINER.LIGHTNING_SETTINGS.MAX_EPOCHS,
        )
        return [optimizer], [scheduler]
        

    def training_step(self, batch, batch_idx):
        model_in, gt = self._process_batch(batch)
        y_predict = self.model(model_in)
        
        loss = self.training_loss(y_predict, gt)
        self.log("Dice_Loss", loss, sync_dist=True)
            
        return loss

    def validation_step(self, batch, batch_idx):
        model_in, gt = self._process_batch(batch)
        if not self.cfg.VALIDATION.SW.INFERENCE_ONLY:
            gt = gt.cpu() 
        logger.info(f"model in:{model_in.shape}")
        logger.info(f"gt:{gt.shape}")
        val_outputs = self.validation_approach(self.cfg, self.model, model_in) #cpu
      
        y_predict = AsDiscrete(argmax=True, to_onehot=self.out_channels, dim=1)(val_outputs)
        
        # only save prediction and segmentation if the flag is set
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
        gc.collect()
        
        for metric in self.eval_metrics.values():
            metric(y=onehot_gt, y_pred=y_predict)
        return

    def on_validation_epoch_end(self) -> None:
        if not self.cfg.VALIDATION.SW.INFERENCE_ONLY:
            for metric_name, metric in self.eval_metrics.items():
                mean_metric = metric.aggregate()
                class_wise_metric = metric.aggregate(reduction="mean_batch")
                self.log(metric_name, mean_metric)
                for idx, elem in enumerate(class_wise_metric):
                    self.log(f"{metric_name}_Class_{idx}:", elem)  # all Related indicators of class_idx, e.g. average loss
                metric.reset()
            
            gc.collect()
            torch.cuda.empty_cache()
            return
        else:
            return
            

    def on_train_batch_end(self, outputs, batch, batch_idx) -> None:
        if batch_idx % 5 == 0:         
            # Clear feature buffers if model has fusion channels
            if hasattr(self.model, 'feature_fused_channels'):
                with torch.no_grad():
                    for channel in self.model.feature_fused_channels:
                        for buffer_name in [
                            f'anatomy_features_{channel}',
                            f'pathology_features_{channel}',
                            f'original_similarity_{channel}',
                            f'fusion_similarity_{channel}',
                            f'anatomy_similarity_{channel}'
                        ]:
                            if hasattr(self.model, buffer_name):
                                setattr(self.model, buffer_name, 
                                    torch.zeros(1, device=self.device))
                        if hasattr(self.model, f'features_valid_{channel}'):
                            getattr(self.model, f'features_valid_{channel}').zero_()
        
        # Clear memory
        gc.collect()
        torch.cuda.empty_cache()
        return
    
        
