import os, torch, argparse
from collections import OrderedDict
from light_training.dataloading.dataset import MedicalDataset
import verse
from light_training.trainer import Trainer
from monai.utils import set_determinism
from monai.inferers import SlidingWindowInferer
from light_training.prediction import Predictor
set_determinism(123)

env = "pytorch"
max_epoch = 1
batch_size = 1
val_every = 1
num_gpus = 1
device = "cuda:0"
patch_size = verse.INFERENCE_PATCH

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
    return model.load_state_dict(clean, strict=True)


class VersePredictor(Trainer):
    def __init__(self, env_type, max_epochs, batch_size, device="cpu", val_every=1, num_gpus=1, logdir="", master_ip='localhost', master_port=17751, training_script="predict.py", archived_vertebra=False):
        super().__init__(env_type, max_epochs, batch_size, device, val_every, num_gpus, logdir, master_ip, master_port, training_script)
        self.patch_size = [128, 128, 128] if archived_vertebra else patch_size
        self.augmentation = False

        self.model = verse.build_model(archived_vertebra=archived_vertebra)
        self.model.eval()

        window_infer = SlidingWindowInferer(
            roi_size=self.patch_size, sw_batch_size=2, overlap=0.5, mode="gaussian"
        )
        self.predictor = Predictor(window_infer=window_infer, mirror_axes=[0,1,2])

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
    parser.add_argument("--data_dir", type=str, default=verse.DATA_DIR, help="preprocessed dataset dir (fullres)")
    parser.add_argument("--split", default=verse.SPLIT_FILE)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--archived-vertebra", action="store_true",
                        help="Use the 26-class release settings (K=4, 128 cubed ROI)")
    args = parser.parse_args()
    cases = verse.read_split(args.data_dir, args.split)

    runner = VersePredictor(env_type=env,
                            max_epochs=max_epoch,
                            batch_size=batch_size,
                            device=device,
                            logdir="",
                            val_every=val_every,
                            num_gpus=num_gpus,
                            master_port=17751,
                            training_script=__file__,
                            archived_vertebra=args.archived_vertebra)
    _load_ckpt_to_model(runner.model, args.checkpoint)
    runner.validation_single_gpu(MedicalDataset(cases["test"]))
