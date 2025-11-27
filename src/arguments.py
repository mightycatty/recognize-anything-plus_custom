from dataclasses import dataclass, field
from typing import Optional, List

@dataclass
class TrainArgs:
    output_dir: str = field(
        default='output/Pretrain',
        metadata={'help': 'output directory'}
    )
    checkpoint: Optional[str] = field(
        default=None,
        metadata={'help': 'checkpoint path'}
    )
    device: str = field(
        default='cuda',
        metadata={'help': 'device'}
    )
    seed: int = field(
        default=42,
        metadata={'help': 'random seed'}
    )
    world_size: int = field(
        default=1,
        metadata={'help': 'number of distributed processes'}
    )
    dist_url: str = field(
        default='env://',
        metadata={'help': 'url used to set up distributed training'}
    )
    distributed: bool = field(
        default=True,
        metadata={'help': 'distributed training'}
    )

@dataclass
class PredictArgs:
    image: str = field(
        metadata={'help': 'image or image folder to predict'}
    )
    checkpoint: Optional[str] = field(
        default=None,
        metadata={'help': 'checkpoint path'}
    )
    verbose: bool = field(
        default=False,
        metadata={'help': 'verbose'}
    )
    device: str = field(
        default='cuda',
        metadata={'help': 'device'}
    )
    save_json: Optional[str] = field(
        default=None,
        metadata={'help': 'save prediction result to json file, wont save if None'}
    )
    threshold: float = field(
        default=0.1,
        metadata={'help': 'prediction threshold'}
    )
