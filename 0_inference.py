import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.datasets import CIFAR10
from transformers import BertModel, BertTokenizer
import timm
import numpy as np

class ViT(nn.Module):
    def __init__(self, model_name='vit_small_patch16_224', output_dim=10):
        super(ViT, self).__init__()
        self.vit = timm.create_model(model_name, pretrained=True, num_classes=output_dim)

    def forward(self, x):
        return self.vit(x)
    
class TextEncoder(nn.Module):
    def __init__(self, model_name='bert-base-uncased', output_dim=10):
        super(TextEncoder, self).__init__()

        BERT_LOCAL_PATH = './local_bert_model/'

        self.model = BertModel.from_pretrained(BERT_LOCAL_PATH)
        self.tokenizer = BertTokenizer.from_pretrained(BERT_LOCAL_PATH)

    def forward(self, texts):
        encoded_input = self.tokenizer(texts, return_tensors='pt', padding=True, truncation=True)
        output = self.model(**encoded_input)
        return output.last_hidden_state[:, 0, :]  # [CLS] token representation
    
def load_cifar10_data(batch_size=32):
    transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((224, 224)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    train_dataset = CIFAR10(root='./cifar10', train=True, download=True, transform=transform)
    # test_dataset = CIFAR10(root='./cifar10', train=False, download=True, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    # test_loader = Dataloader(test_dataset, batch_size=batch_size, shuffle=False)

    classes = train_dataset.classes
    
    return train_loader, classes

class CLIP(nn.Module):
    def __init__(self, image_output_dim, text_output_dim):
        super(CLIP, self).__init__()
        self.image_encoder = ViT(output_dim=image_output_dim)
        self.text_encoder = TextEncoder()

        self.W_i = nn.Parameter(torch.randn(image_output_dim, text_output_dim))
        self.W_t = nn.Parameter(torch.randn(768, image_output_dim))

    def forward(self, images, texts):
        image_features = self.image_encoder(images) #(B, 3, 244, 244)->(B, 512)
        text_features = self.text_encoder(texts)    #(B, ) -> (B, 768)
        
        image_embeddings = torch.matmul(image_features, self.W_i)  #(B, 512) 
        text_embeddings = torch.matmul(text_features, self.W_t)      #(B, 512) 

        logits = torch.matmul(image_embeddings, text_embeddings.t())  #(B, B)

        return logits
    
def main():
    batch_size = 4
    image_output_dim = 512
    text_output_dim = 512

    model = CLIP(image_output_dim, text_output_dim)

    train_loader, classes = load_cifar10_data(batch_size=batch_size)

    for images, labels in train_loader:
        texts = [f"a photo of a {classes[label]}" for label in labels]
        logits = model(images, texts)

        labels = torch.arange(logits.shape[0])
        loss_img = nn.CrossEntropyLoss()(logits, labels)
        loss_txt = nn.CrossEntropyLoss()(logits.t(), labels)
        loss = (loss_img + loss_txt) / 2 

        print(f"Loss: {loss.item()}")

if __name__ == "__main__":
    main()