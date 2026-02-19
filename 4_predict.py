import os, glob, torch, argparse
from collections import OrderedDict
from light_training.dataloading.dataset import get_train_val_test_loader_from_train
from light_training.trainer import Trainer
from monai.utils import set_determinism
from monai.inferers import SlidingWindowInferer
from light_training.prediction import Predictor
set_determinism(123)

data_dir = "./data/fullres/train"
env = "pytorch"
max_epoch = 1
batch_size = 1
val_every = 1
num_gpus = 1
device = "cuda:0"
patch_size = [64, 160, 224]

def _load_ckpt_to_model(model: torch.nn.Module, ckpt_path: str):
    sd = torch.load(ckpt_path, map_location="cpu")
    # 兼容完整断点或纯权重
    if isinstance(sd, dict) and ("model_state_dict" in sd or "state_dict" in sd):
        sd = sd.get("model_state_dict", sd.get("state_dict"))
    # 清理前缀：仅当以 "module." 开头时才去掉
    clean = OrderedDict()
    for k, v in sd.items():
        if k.startswith("module."):
            clean[k[7:]] = v
        else:
            clean[k] = v
    # 先宽松加载，打印差异，便于定位是否为“错模型”
    r = model.load_state_dict(clean, strict=False)
    if r.missing_keys or r.unexpected_keys:
        print(f"load_state_dict note: missing={len(r.missing_keys)}, unexpected={len(r.unexpected_keys)}")
        if len(r.unexpected_keys) > 0:
            print("unexpected (first 10):", r.unexpected_keys[:10])
        if len(r.missing_keys) > 0:
            print("missing (first 10):", r.missing_keys[:10])
    return r

class VersePredictor(Trainer):
    def __init__(self, env_type, max_epochs, batch_size, device="cpu", val_every=1, num_gpus=1, logdir="", master_ip='localhost', master_port=17751, training_script="predict.py"):
        super().__init__(env_type, max_epochs, batch_size, device, val_every, num_gpus, logdir, master_ip, master_port, training_script)
        self.patch_size = patch_size
        self.augmentation = False

        from model.lgsmambanet import LGSMambaNet
        self.model = LGSMambaNet(in_chans=1,
                              out_chans=16,
                              depths=[2,2,2,2],
                              feat_size=[48, 96, 192, 384])
        self.model.eval()

        window_infer = SlidingWindowInferer(
            roi_size=self.patch_size, sw_batch_size=2, overlap=0.5, mode="gaussian"
        )
        self.predictor = Predictor(window_infer=window_infer, mirror_axes=[0,1,2])

        # 自动选择当前任务目录下的权重
        ckpts = sorted(glob.glob("./logs/verse/model/tmp_model_ep399_0.7340.pt"))
        if not ckpts:
            # assert False
            ckpts = sorted(glob.glob("./logs/verse/model/best_model_*.pt"))
        assert ckpts, "No checkpoint found in ./logs/verse/model"
        ckpt = ckpts[-1]
        print(f"loading checkpoint: {ckpt}")
        _load_ckpt_to_model(self.model, ckpt)

        # 保存目录
        self.save_path = "./prediction_results/verse"
        os.makedirs(self.save_path, exist_ok=True)

    def get_input(self, batch):
        image = batch["data"]
        properties = batch["properties"]
        return image, properties

    @torch.no_grad()
    def validation_step(self, batch):
        image, properties = self.get_input(batch)
        
        # 打印当前推理的数据名称
        case_name = properties["name"][0] if isinstance(properties["name"], list) else properties["name"]
        print(f"Processing case: {case_name}")
        
        try:
            # 在推理前清理 GPU 缓存,减少碎片
            torch.cuda.empty_cache()
            
            print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            print(f"GPU memory reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
            logits = self.predictor.maybe_mirror_and_predict(image, self.model, device=device)
            # 立即移到 CPU，避免 GPU 显存累积
            logits = logits.cpu()
            torch.cuda.empty_cache()
            
            probs = self.predictor.predict_raw_probability(logits, properties=properties)
            
            # 删除 logits,释放显存
            del logits
            
            pred = probs.argmax(dim=0)
            
            # 删除 probs,仅保留 pred
            del probs
            
            pred_full = self.predictor.predict_noncrop_probability(pred, properties)
            
            # 删除 pred,仅保留 pred_full
            del pred
            
            raw_spacing = properties.get("raw_spacing", properties.get("spacing_before_resample", [1,1,1]))
            self.predictor.save_to_nii(pred_full, raw_spacing=raw_spacing, case_name=case_name, save_dir=self.save_path)
            
            print(f"Finished case: {case_name}")
            
            # 删除 pred_full 和 image,释放所有中间变量
            del pred_full, image
            
        except torch.cuda.OutOfMemoryError as e:
            print(f"WARNING: OOM when processing {case_name}, skipping. Error: {e}")
            # 清理所有可能占用的变量
            del image
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            return 0
        except Exception as e:
            print(f"ERROR: Unexpected error when processing {case_name}, skipping. Error: {e}")
            del image
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            return 0
        
        torch.cuda.empty_cache()
         
        return 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=data_dir, help="preprocessed dataset dir (fullres)")
    args = parser.parse_args()

    runner = VersePredictor(env_type=env,
                            max_epochs=max_epoch,
                            batch_size=batch_size,
                            device=device,
                            logdir="",
                            val_every=val_every,
                            num_gpus=num_gpus,
                            master_port=17751,
                            training_script=__file__)
    train_dl, val_dl, test_dl = get_train_val_test_loader_from_train(args.data_dir, train_rate=0.7, val_rate=0.1, test_rate=0.2)
    # for split_name, dl in [("train", train_dl), ("val", val_dl), ("test", test_dl)]:
    for split_name, dl in [("test", test_dl)]:
        try:
            print(f"Running inference on split: {split_name}, num_batches={len(dl)}")
        except Exception:
            print(f"Running inference on split: {split_name}")
        runner.validation_single_gpu(dl)


