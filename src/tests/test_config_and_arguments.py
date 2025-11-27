import unittest
import hydra
from omegaconf import DictConfig
from src.arguments import TrainArgs, PredictArgs

class TestConfigAndArguments(unittest.TestCase):
    def test_load_config(self):
        with hydra.initialize(config_path="../conf"):
            cfg = hydra.compose(config_name="config")
            self.assertIsInstance(cfg, DictConfig)

    def test_train_args(self):
        with hydra.initialize(config_path="../conf"):
            cfg = hydra.compose(config_name="config", overrides=["mode=train"])
            args = TrainArgs()
            for key, value in cfg.train_args.items():
                if hasattr(args, key):
                    setattr(args, key, value)
            self.assertEqual(args.output_dir, 'output/Pretrain')

    def test_predict_args(self):
        with hydra.initialize(config_path="../conf"):
            cfg = hydra.compose(config_name="config", overrides=["mode=predict", "predict_args.image=dummy_image.jpg"])
            args = PredictArgs(image="dummy_image.jpg")
            for key, value in cfg.predict_args.items():
                if hasattr(args, key):
                    setattr(args, key, value)
            self.assertEqual(args.threshold, 0.1)
            self.assertEqual(args.image, "dummy_image.jpg")

if __name__ == '__main__':
    unittest.main()
