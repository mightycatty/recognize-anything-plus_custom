import unittest
import torch
import clip
from src.model import get_metrics
from src.utils import build_text_embed

class TestFunctions(unittest.TestCase):
    def test_get_metrics(self):
        metrics = get_metrics(num_classes=10)
        self.assertIn('ap', metrics)
        self.assertIn('acc', metrics)

    def test_build_text_embed(self):
        model_clip, _ = clip.load("ViT-B/16", device="cpu")
        caption = ["a photo of a cat", "a photo of a dog"]
        text_embeddings = build_text_embed(model_clip, caption)
        self.assertEqual(text_embeddings.shape, (2, 512))

if __name__ == '__main__':
    unittest.main()
