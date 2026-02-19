import numpy as np
from light_training.dataloading.dataset import get_train_val_test_loader_from_train
import torch
import torch.nn as nn
from monai.inferers import SlidingWindowInferer
from light_training.evaluation.metric import dice
from light_training.trainer import Trainer
from monai.utils import set_determinism
from light_training.utils.files_helper import save_new_model_and_delete_last
set_determinism(123)
import os

data_dir = "./data/fullres/train"
logdir = "./logs/verse"
model_save_path = os.path.join(logdir, "model")

# 恢复增强
augmentation = True

env = "pytorch"
# 设置足够大的训练轮次，避免 poly lr 过早降为 0
max_epoch = 500
batch_size = 2
val_every = 2
num_gpus = 1
device = "cuda:0"
# 恢复默认 ROI 尺寸（若显存不足可改回 [96,96,96]）
roi_size = [128, 128, 128]

class VerseTrainer(Trainer):
    def __init__(self, env_type, max_epochs, batch_size, device="cpu", val_every=1, num_gpus=1, logdir="./logs/", master_ip='localhost', master_port=17750, training_script="train.py"):
        # 不再强制 train_process=0，使用框架默认的多进程数据加载
        super().__init__(env_type, max_epochs, batch_size, device, val_every, num_gpus, logdir, master_ip, master_port, training_script)
        self.window_infer = SlidingWindowInferer(roi_size=roi_size, sw_batch_size=1, overlap=0.5)
        self.augmentation = augmentation
        from model.lgsmambanet import LGSMambaNet

        # VerSe: 单通道 CT，背景0 + 椎体1..25 => 26 类
        self.num_classes = 26
        self.model = LGSMambaNet(
            in_chans=1,
            out_chans=self.num_classes,
            depths=[2, 2, 2, 2],
            feat_size=[48, 96, 192, 384],
            
        )

        self.patch_size = roi_size
        self.best_mean_dice = 0.0
        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=1e-2, weight_decay=3e-5, momentum=0.99, nesterov=True
        )
        self.scheduler_type = "poly"
        self.cross = nn.CrossEntropyLoss()

    def training_step(self, batch):
        image, label = self.get_input(batch)
        pred = self.model(image)
        loss = self.cross(pred, label)
        self.log("training_loss", loss, step=self.global_step)
        return loss

    # VerSe 为多分类，直通标签
    def convert_labels(self, labels):
        return labels

    def get_input(self, batch):
        image = batch["data"]        # [B, 1, D, H, W]
        label = batch["seg"][:, 0].long()   # [B, D, H, W]
        return image, label

    def cal_metric(self, gt, pred):
        # gt, pred: numpy float arrays in {0,1}
        if gt.sum() > 0 and pred.sum() > 0:
            d = dice(pred, gt)
            return float(d), True   # valid
        elif gt.sum() == 0:
            return 0.0, False       # 忽略GT缺失的类别
        else:
            return 0.0, True        # GT有而Pred全空 => 0分，计入

    @torch.no_grad()
    def validation_step(self, batch):
        image, label = self.get_input(batch)
        output = self.model(image).argmax(dim=1)   # [B, D, H, W]
        output = output.cpu().numpy()
        target = label.cpu().numpy()

        per_batch_mean = []
        for b in range(output.shape[0]):
            dices = []
            for c in range(1, self.num_classes):  # 忽略背景0
                pred_c = (output[b] == c).astype(np.float32)
                gt_c   = (target[b] == c).astype(np.float32)
                d, valid = self.cal_metric(gt_c, pred_c)
                if valid:
                    dices.append(d)
            per_batch_mean.append(float(np.mean(dices)) if len(dices) > 0 else 0.0)

        return float(np.mean(per_batch_mean))

    def validation_end(self, val_outputs):
        if isinstance(val_outputs, torch.Tensor):
            valid = ~torch.isnan(val_outputs)
            mean_dice = val_outputs[valid].mean().item() if valid.any() else 0.0
        else:
            try:
                arr = np.asarray(val_outputs, dtype=np.float32)
                arr = arr[~np.isnan(arr)]
                mean_dice = float(arr.mean()) if arr.size > 0 else 0.0
            except Exception:
                mean_dice = 0.0

        self.log("mean_dice", mean_dice, step=self.epoch)
        print(f"Val mean Dice (valid classes only, ignore background): {mean_dice:.4f}")

        os.makedirs(model_save_path, exist_ok=True)
        if mean_dice > self.best_mean_dice:
            self.best_mean_dice = mean_dice
            save_new_model_and_delete_last(self.model, os.path.join(model_save_path, f"best_model_{mean_dice:.4f}.pt"), delete_symbol="best_model")
        save_new_model_and_delete_last(self.model, os.path.join(model_save_path, f"final_model_{mean_dice:.4f}.pt"), delete_symbol="final_model")

        if (self.epoch + 1) % 100 == 0:
            torch.save(self.model.state_dict(), os.path.join(model_save_path, f"tmp_model_ep{self.epoch}_{mean_dice:.4f}.pt"))
        print(f"mean_dice is {mean_dice}")

if __name__ == "__main__":
    trainer = VerseTrainer(
        env_type=env,
        max_epochs=max_epoch,
        batch_size=batch_size,
        device=device,
        logdir=logdir,
        val_every=val_every,
        num_gpus=num_gpus,
        master_port=17759,
        training_script=__file__,
    )
    train_ds, val_ds, test_ds = get_train_val_test_loader_from_train(data_dir)
    trainer.train(train_dataset=train_ds, val_dataset=val_ds)