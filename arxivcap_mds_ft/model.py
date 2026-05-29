import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

class CLIPWrapper(nn.Module):
    """Wrapper around HuggingFace CLIP"""
    def __init__(self, model_name='openai/clip-vit-base-patch32'):
        super().__init__()
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        
    def forward(self, images, texts):
        if images is not None:
            image_features = self.model.get_image_features(pixel_values=images)
            image_features = F.normalize(image_features, dim=-1)
        else:
            image_features = None
        
        if texts is not None:
            if isinstance(texts, list):
                text_inputs = self.processor(text=texts, return_tensors='pt', 
                                            padding=True, truncation=True)
                text_features = self.model.get_text_features(**text_inputs.to(images.device if images is not None else 'cpu'))
            else:
                text_features = self.model.get_text_features(input_ids=texts)
            
            text_features = F.normalize(text_features, dim=-1)
        else:
            text_features = None
        
        logit_scale = self.model.logit_scale.exp()
        
        return image_features, text_features, logit_scale


