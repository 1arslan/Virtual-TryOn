

import torch
from torch.utils.data import Dataset, DataLoader
from diffusers import StableDiffusionInpaintPipeline
from peft import LoraConfig, get_peft_model
from accelerate import Accelerator
from PIL import Image
import torchvision.transforms as transforms
import os

# Custom Dataset
class CatVTONDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.person_images = sorted([os.path.join(data_dir, 'image', img) for img in os.listdir(os.path.join(data_dir, 'image'))])
        self.garment_images = sorted([os.path.join(data_dir, 'cloth', img) for img in os.listdir(os.path.join(data_dir, 'cloth'))])
        self.masks = sorted([os.path.join(data_dir, 'agnostic-mask', img) for img in os.listdir(os.path.join(data_dir, 'agnostic-mask'))])
        assert len(self.person_images) == len(self.garment_images) == len(self.masks), "Mismatched dataset sizes"

    def __len__(self):
        return len(self.person_images)

    def __getitem__(self, idx):
        person_img = Image.open(self.person_images[idx]).convert("RGB")
        garment_img = Image.open(self.garment_images[idx]).convert("RGB")
        mask_img = Image.open(self.masks[idx]).convert("L")

        if self.transform:
            person_img = self.transform(person_img)
            garment_img = self.transform(garment_img)
            mask_img = transforms.ToTensor()(mask_img)

        concatenated = torch.cat([person_img, garment_img], dim=-1)
        return {"concatenated": concatenated, "person": person_img, "mask": mask_img}

# Fine-Tuning
def main():
    accelerator = Accelerator()

    # Load model
    model_id = "C:\Users\INTEL\Downloads\CatVTON-weights\CatVTON"
    pipeline = StableDiffusionInpaintPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(accelerator.device)

    # Apply LoRA
    lora_config = LoraConfig(r=16, lora_alpha=32, target_modules=["attn1", "attn2"], lora_dropout=0.1)
    unet = pipeline.unet
    unet = get_peft_model(unet, lora_config)

    # Load dataset
    data_dir = "C:\Users\INTEL\Downloads\zalando-hd-resized\train"
    transform = transforms.Compose([transforms.Resize((768, 1024)), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
    dataset = CatVTONDataset(data_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=2)

    # Optimizer and Scheduler
    optimizer = torch.optim.AdamW(unet.parameters(), lr=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    # Training Loop
    num_epochs = 10
    unet.train()
    for epoch in range(num_epochs):
        for batch in dataloader:
            concatenated = batch["concatenated"].to(accelerator.device)
            person = batch["person"].to(accelerator.device)
            mask = batch["mask"].to(accelerator.device)

            loss = pipeline(
                image=concatenated,
                mask_image=mask,
                num_inference_steps=30,
                guidance_scale=2.5,
                output_type="pt"
            ).loss

            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad()

        scheduler.step()
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")

    # Save fine-tuned model
    pipeline.save_pretrained("C:\Users\INTEL\Downloads\finetuned_catvton")

if __name__ == "__main__":
    main()

