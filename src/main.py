import hydra
from omegaconf import DictConfig, OmegaConf
from src.train import train_entry
from src.predict import predict_entry
from src.arguments import TrainArgs, PredictArgs
from dataclasses import asdict

@hydra.main(config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    mode = cfg.mode
    if mode == 'train':
        args = TrainArgs()
        for key, value in cfg.train_args.items():
            if hasattr(args, key):
                setattr(args, key, value)
        train_entry(args, cfg.model_config)
    elif mode == 'predict':
        args = PredictArgs()
        for key, value in cfg.predict_args.items():
            if hasattr(args, key):
                setattr(args, key, value)
        predict_entry(args, cfg.model_config)
    else:
        print('undefined mode')
        exit(0)

if __name__ == '__main__':
    main()
